"""Durable post-pilot execution, artifact rendering and sealed evaluation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from report_agentflow_balanced22 import read, write, render, evaluate, evidence_stats


def browser_check(out):
    sys.path.insert(0, '/data1/yuexin/tmp/proto_browserdeps')
    from playwright.sync_api import sync_playwright
    errors = []; images = 0
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path='/data1/yuexin/.cache/ms-playwright/chromium-1259/chrome-linux64/chrome',
                                   headless=True, args=['--no-sandbox','--disable-gpu','--disable-dev-shm-usage'])
        page = browser.new_page(viewport={'width':1440,'height':1000})
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto((out/'index.html').as_uri())
        assert page.locator('tbody tr').count() == 22
        page.locator('#q').fill('3b659328')
        assert page.locator('tbody tr:visible').count() == 1
        page.locator('#q').fill('')
        page.screenshot(path=str(out/'web/final_index.png'), full_page=True)
        for i, row in enumerate(read(out/'inference_inputs.json')):
            page.goto((out/'web/cases'/(row['case_id']+'.html')).as_uri())
            page.locator('img').evaluate_all('(xs)=>xs.forEach(x=>x.loading="eager")')
            page.wait_for_function('Array.from(document.images).every(im=>im.complete&&im.naturalWidth>0)', timeout=60000)
            images += page.locator('img').count()
            if i < 2:
                page.screenshot(path=str(out/'web'/('pilot%d.png'%(i+1))))
        browser.close()
    assert not errors
    return dict(status='passed', case_pages=22, images_loaded=images, js_errors=errors, index_filter='passed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args();out=args.output.resolve();inputs=read(out/'inference_inputs.json')
    def refresh():
        try:
            render(out,inputs)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            # Model files may be in the middle of a write; retry on the next refresh.
            write(out/'web/last_refresh_error.json',dict(error=str(exc),updated_at=time.time()))
    write(out/'supervisor_status.json',dict(status='waiting_for_pilot_review',updated_at=time.time()))
    # The primary agent writes this only after inspecting both real pilot traces.
    while not (out/'pilot_review.json').exists():
        refresh()
        time.sleep(30)
    review=read(out/'pilot_review.json')
    if review.get('status')!='passed':
        raise RuntimeError('Pilot review did not pass')
    command=[sys.executable,str(ROOT/'scripts/run_agentflow_balanced22.py'),str(out),'--limit','22']
    write(out/'supervisor_status.json',dict(status='running_remaining20',command=command,updated_at=time.time()))
    with (out/'remaining20.log').open('a') as log:
        process=subprocess.Popen(command,cwd=ROOT,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT)
        while process.poll() is None:
            refresh()
            time.sleep(30)
    render(out,inputs)
    if process.returncode:
        raise RuntimeError('Remaining batch exited %d; original artifacts retained'%process.returncode)
    truth=ROOT/'run/agentflow_balanced22_plan_20261224_v1/selected22.csv'
    metrics=evaluate(out,inputs,truth)
    write(out/'evaluation/evidence_metrics.json',{r['case_id']:evidence_stats(out/'cases'/r['case_id']) for r in inputs})
    history={}
    for suffix in ('v1','v2'):
        previous=out.parent/('agentflow_balanced22_20261224_'+suffix)
        if previous.exists():
            history[suffix]=dict(included_in_formal22=False,
                cases={p.name:dict(controller=read(p/'controller.json'),evidence=evidence_stats(p))
                       for p in (previous/'cases').iterdir() if (p/'controller.json').exists()})
    write(out/'evaluation/engineering_attempts_excluded.json',history)
    paired=read(out/'evaluation/paired_cases.json')
    write(out/'evaluation/special_review_cases.json',dict(
        all_changed=[r for r in paired if r['mil']!=r['agentflow']],
        introduced_errors=[r for r in paired if r['category']=='错误引入'],
        truth_outside_initial_top3=[r for r in paired if r['gt_outside_initial_top3']],
        ssl_hp=[r for r in paired if r['gt'] in ('SSL','SSLD','HP')],
        conventional_tsa=[r for r in paired if r['gt'] in ('TA','TAD','TVA','TVAD','TSA','TSAD')],
        interpretation='Review lists and persisted evidence only; no patch-level ground truth or automated claim of morphologic correctness'))
    render(out,inputs)
    browser=browser_check(out)
    write(out/'web/browser_validation.json',browser)
    write(out/'supervisor_status.json',dict(status='completed',updated_at=time.time(),metrics=metrics,browser=browser))
    document=ROOT/'projects/agentflow/README.md'
    marker='### 2026-12-24 Balanced22 '+out.name.rsplit('_',1)[-1]+' 最终自动封存对照'
    text=document.read_text()
    if marker not in text:
        text+='\n\n'+marker+'\n\n'
        text+='22 例推理产物已逐例封存，封存哈希复核后独立读取 GT。产物目录 `'+str(out.relative_to(ROOT))+'`，网页 `index.html`，逐例对照与指标 `evaluation/`。以下数值由已保存结果计算，不代表独立未见测试或临床性能。\n\n'
        text+='MIL 正确 14/22；AgentFlow 正确 %d/22；成功融合纠错 %d；错误引入 %d；净纠错 %d；MIL 回退 %d；技术失败 %d；无输出 %d。浏览器检查 22 例页面与 %d 张图像通过。形态学合理性仍需人工复核，特殊病例列表已保存。\n'%(metrics['agentflow_correct'],metrics['successful_fusion_corrections'],metrics['paired_categories'].get('错误引入',0),metrics['net_corrections'],metrics['mil_fallback'],metrics['technical_failures'],metrics['unavailable'],browser['images_loaded'])
        document.write_text(text)
    print(json.dumps(metrics,ensure_ascii=False),flush=True)


if __name__=='__main__':
    try:
        main()
    except BaseException as exc:
        if len(sys.argv)>1:
            write(Path(sys.argv[1])/'supervisor_failure.json',dict(error=str(exc),updated_at=time.time()))
        raise
