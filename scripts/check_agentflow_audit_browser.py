"""Read-only local Chromium acceptance of the10-case audit; never calls a model."""
import argparse
from functools import partial
from html.parser import HTMLParser
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
from urllib.parse import quote,unquote,urljoin,urlparse
import urllib.request

ROOT=Path(__file__).resolve().parents[1]


class Assets(HTMLParser):
    def __init__(self):super().__init__();self.urls=[]
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if tag=='img' and attrs.get('src'):self.urls.append(attrs['src'])
        if tag=='a' and attrs.get('href'):self.urls.append(attrs['href'])


def check(out,allow_pending=False):
    from playwright.sync_api import sync_playwright
    out=Path(out).resolve();ids=(out/'selected_test.csv').read_text().splitlines()
    if len(ids)!=10 or ids!=(out/'test.csv').read_text().splitlines()[:10]:raise ValueError('audit scope is not original first10')
    sealed=sum((out/'records'/(c+'.json')).exists() for c in ids)
    if not allow_pending and (sealed!=10 or not (out/'scoring/scoring_manifest.json').exists()):raise ValueError('full browser acceptance requires10 sealed and independently scored cases')
    pages=[out/'comparison.html']+[out/'audit/cases'/(c+'.html') for c in ids]
    if any(not p.is_file() for p in pages):raise ValueError('one or more required audit pages missing')
    allowed=set();assets=[]
    for file in pages:
        relative='/'+file.relative_to(ROOT).as_posix();allowed.add(relative)
        parser=Assets();parser.feed(file.read_text())
        for href in parser.urls:
            uri=urlparse(urljoin('http://local'+relative,href))
            if uri.netloc!='local':continue
            path=unquote(uri.path);allowed.add(path)
            if uri.fragment:continue
            assets.append(path)
    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            if unquote(urlparse(self.path).path) not in allowed:self.send_error(404);return
            try:super().do_GET()
            except (BrokenPipeError,ConnectionResetError):pass
        def log_message(self,*args):pass
        def end_headers(self):
            self.send_header('X-Content-Type-Options','nosniff')
            super().end_headers()
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(Handler,directory=str(ROOT)))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base='http://127.0.0.1:'+str(server.server_port)
    target=out/'audit';shots=target/'screenshots';shots.mkdir(parents=True,exist_ok=True)
    results=[];errors=[]
    try:
        with sync_playwright() as playwright:
            browser=playwright.chromium.launch(headless=True,args=['--disable-gpu','--disable-webgl','--disable-dev-shm-usage','--no-sandbox'])
            context=browser.new_context(viewport=dict(width=1480,height=1100))
            context.route('**/*',lambda route:route.continue_() if route.request.url.startswith(base+'/') else route.abort())
            page=context.new_page();page.on('pageerror',lambda e:errors.append(str(e)))
            index=base+'/'+quote((out/'comparison.html').relative_to(ROOT).as_posix(),safe='/')
            page.goto(index,wait_until='domcontentloaded')
            if page.locator('[data-case-row]').count()!=10:raise AssertionError('index must contain exactly10 selected cases')
            page.locator('#search').fill(ids[0]);visible=page.locator('[data-case-row]:visible').count()
            if visible!=1:raise AssertionError('case search did not filter correctly')
            page.locator('#search').fill('')
            page.screenshot(path=str(shots/'index.png'),full_page=True)
            for i,case in enumerate(ids,1):
                url=base+'/'+quote((out/'audit/cases'/(case+'.html')).relative_to(ROOT).as_posix(),safe='/')
                page.goto(url,wait_until='domcontentloaded')
                for section in ['overview','stage1','stage2','stage3','stage4','stage5','execution']:
                    if page.locator('#'+section).count()!=1:raise AssertionError('missing or duplicate section '+section)
                if page.locator('.observation-image-missing').count():raise AssertionError('a successfully described patch image is missing')
                unique=page.locator('[id]').evaluate_all('(nodes)=>nodes.length===new Set(nodes.map(n=>n.id)).size')
                if not unique:raise AssertionError('duplicate DOM IDs')
                page.locator('img').evaluate_all('(images)=>images.forEach(im=>im.loading="eager")')
                page.wait_for_function('Array.from(document.images).every(im=>im.complete && im.naturalWidth>0)',timeout=60000)
                tabs=page.locator('[data-task]');tab_count=tabs.count()
                for j in range(tab_count):
                    tabs.nth(j).click()
                    if tabs.nth(j).get_attribute('aria-selected')!='true':raise AssertionError('target tab did not activate')
                    if page.locator('.task-panel:visible').count()!=1:raise AssertionError('target panels do not isolate correctly')
                citation=page.locator('#stage5 a[href^="#fragment-"]')
                citation_tested=False
                if citation.count():
                    anchor=citation.first.get_attribute('href');citation.first.click()
                    page.wait_for_function('(id)=>{const e=document.querySelector(id);return e && e.getClientRects().length>0}',arg=anchor)
                    citation_tested=True
                filter_button=page.locator('[data-category-filter="failed"]')
                if filter_button.count():
                    filter_button.first.click()
                    group=filter_button.first.locator('xpath=ancestor::div[contains(@class,"ratio-group")]')
                    if group.locator('.composition:not([data-category="failed"]):visible').count():raise AssertionError('composition filter did not filter')
                    group.locator('[data-category-filter="all"]').click()
                if i==1:
                    page.locator('#stage4').screenshot(path=str(shots/'case01_stage4.png'))
                    page.locator('#stage5').screenshot(path=str(shots/'case01_stage5.png'))
                page.set_viewport_size(dict(width=390,height=844))
                page.goto(url,wait_until='domcontentloaded')
                overflow=page.evaluate('document.documentElement.scrollWidth>window.innerWidth+2')
                if overflow:raise AssertionError('mobile page overflows viewport')
                page.set_viewport_size(dict(width=1480,height=1100))
                results.append(dict(case_id=case,images=page.locator('img').count(),task_tabs=tab_count,citation_jump_tested=citation_tested,mobile_checked=True))
            # Check every persisted local link, including collapsed raw request/response assets.
            for path in sorted(set(assets)):
                with urllib.request.urlopen(base+quote(path,safe='/'),timeout=15) as response:
                    if response.status!=200:raise AssertionError('broken audit asset '+path)
            version=browser.version;context.close();browser.close()
        if errors:raise AssertionError('browser JavaScript errors: '+str(errors))
        report=dict(status='passed' if sealed==10 and not allow_pending else 'preview_passed_experiment_incomplete',sealed=sealed,requested=10,browser=version,
                    pages_checked=len(pages),local_asset_links_checked=len(set(assets)),cases=results,javascript_errors=errors,
                    actual_models_called=False,external_network_requests_allowed=False,read_only=True)
        file=target/('browser_preview.json' if allow_pending else 'browser_validation.json');file.write_text(json.dumps(report,ensure_ascii=False,indent=2))
        return report
    finally:server.shutdown();server.server_close()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path);parser.add_argument('--allow-pending',action='store_true');args=parser.parse_args()
    print(json.dumps(check(args.output,args.allow_pending),ensure_ascii=False))


if __name__=='__main__':main()
