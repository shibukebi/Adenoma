"""Loopback-only, allowlisted viewer for the sealed real-smoke result page."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import unquote,urlparse


def serve(out,port):
    out=out.resolve();manifest=json.loads((out/'html_manifest.json').read_text())
    allowed={Path(p).resolve() for p in manifest['assets']}
    for name in ['comparison.html','experiment_summary.json','real_smoke_comparison.json','truth_comparison_20261212/results.json','truth_comparison_20261212/report.md']:
        allowed.add((out/name).resolve())
    for case in json.loads((out/'real_smoke_comparison.json').read_text())['cases']:
        for warning in case['validation_warnings']:
            for name in warning['artifact_paths']:allowed.add((out/name).resolve())
    class Handler(SimpleHTTPRequestHandler):
        def translate_path(self,path):
            value=unquote(urlparse(path).path)
            return str((out/('comparison.html' if value=='/' else value.lstrip('/'))).resolve())
        def send_head(self):
            path=Path(self.translate_path(self.path))
            if path not in allowed or not path.is_file():self.send_error(404);return None
            return super().send_head()
        def end_headers(self):
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            super().end_headers()
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    print(f'Results viewer: http://127.0.0.1:{port}/comparison.html',flush=True)
    server.serve_forever()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--port',type=int,default=5501);a=p.parse_args();serve(a.output,a.port)
