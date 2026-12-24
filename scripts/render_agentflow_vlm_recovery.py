"""Render supplemental VLM results without rewriting the original experiment."""
import argparse
import html
import json
import os
from pathlib import Path


def render(out):
    out = Path(out).resolve()
    boundary = json.loads((out / 'boundary.json').read_text())
    source = Path(boundary['source'])
    esc = lambda value: html.escape(str(value))
    link = lambda path: esc(os.path.relpath(path, out))
    rows = []
    for case in boundary['case_ids']:
        directory = out / 'cases' / case
        summary_file = directory / 'summary.json'
        summary = json.loads(summary_file.read_text()) if summary_file.exists() else {}
        old = json.loads((source / 'records' / (case + '.json')).read_text())
        bundles = sorted((directory / 'independent_observations').glob('*/*/descriptions.json'))
        samples = [sample for file in bundles for sample in json.loads(file.read_text())['samples']]
        described = sum(sample['status'] == 'described' for sample in samples)
        final = summary.get('final', {})
        rows.append('<section><h2>' + esc(case) + '</h2><p>补齐观察：' + str(described) + '/' + str(len(samples))
                    + '；原预测：' + esc(old['seven_label']) + '（MIL回退）。</p>'
                    + '<details><summary>补跑后评估</summary><pre>'
                    + esc(json.dumps(final, ensure_ascii=False, indent=2)) + '</pre></details>')
        for sample in samples:
            image = sample['image']
            description = sample.get('description', {})
            rows.append('<article><img loading="lazy" src="' + link(image['image_path']) + '"><div><b>'
                        + esc(image['patch_id']) + '</b><p>' + esc(image['magnification']) + '× · '
                        + esc(sample['status']) + (' · 复用同图观察' if sample.get('reused') else '')
                        + '</p><p>' + esc(description.get('formal_text', sample.get('error', '尚无描述'))) + '</p>'
                        + ('<a href="' + link(sample['raw_path']) + '">原始VLM输出</a>' if sample.get('raw_path') else '')
                        + '</div></article>')
        rows.append('</section>')
    document = '''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>前三例VLM补跑</title><style>body{max-width:1200px;margin:auto;padding:24px;font-family:system-ui;background:#f5f6f8;color:#172033}section{margin:24px 0}article{display:flex;gap:20px;background:white;padding:16px;margin:12px 0;border-radius:10px}img{width:220px;height:220px;object-fit:contain}b,pre{overflow-wrap:anywhere}pre{white-space:pre-wrap}p{line-height:1.6}@media(max-width:650px){article{display:block}img{width:100%}}</style>
<h1>前三例 VLM 补跑</h1><p>补充实验：原图块与提示词保持，原10例封存、真值评分及旧失败记录不改写。此页展示新观察与独立后续评估，不代表原10例指标已更新。</p>''' + ''.join(rows) + '</html>'
    (out / 'comparison.html').write_text(document)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output')
    render(parser.parse_args().output)
