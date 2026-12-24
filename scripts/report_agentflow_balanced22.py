"""Read persisted balanced22 artifacts; evaluate only after all cases are sealed."""
import argparse
from collections import Counter
import csv
import html
import json
import os
from pathlib import Path
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from adenoma_agent.agentflow.stages.stage0_preprocessing.pipeline import read, write, sha

ALIASES = {'Tubular adenoma': 'TA', 'Tubulovillous adenoma': 'TVA',
           'Unclassified serrated adenoma': 'USA', 'Inflammatory': 'IP'}
LABELS = ['SSL', 'SSLD', 'HP', 'TSA', 'TSAD', 'USA', 'TA', 'TAD', 'TVA', 'TVAD', 'IP']


def load(path, default=None):
    return read(path) if path.is_file() else default


def esc(value):
    return html.escape(str(value))


def pretty(value):
    return '<pre>' + esc(json.dumps(value, ensure_ascii=False, indent=2)) + '</pre>'


def details(title, value):
    return '<details><summary>' + esc(title) + '</summary>' + pretty(value) + '</details>'


def prediction(dest):
    result = load(dest / 'result.json', {})
    chief = result.get('chief_decision') or load(dest / 'chief/final_decision.json', {})
    pred = chief.get('research_prediction') or {}
    fusion = load(dest / 'stage5_probability_fusion/result.json', {})
    # Use only the committed final output; never substitute an intermediate proposal.
    dataset = pred.get('dataset_prediction') or {}
    label = dataset.get('label') or chief.get('final_label') or pred.get('final_label') or pred.get('diagnosis')
    probs = dataset.get('probabilities') or pred.get('probabilities')
    if probs is None:
        probs = pred.get('scores')
        if probs and any(k.startswith('H_') for k in probs):
            probs = None
    source = pred.get('source') or fusion.get('source') or chief.get('output_policy')
    available = pred.get('status') == 'available' and label is not None
    return dict(label=ALIASES.get(label, label) if available else None,
                probabilities=probs or {}, source=source, available=available,
                fallback=bool(source and ('mil_only' in source or 'fallback' in source)),
                fusion=bool(available and source and 'score_fusion' in source),
                research_prediction=pred)


def failure_events(dest):
    events = []
    controller = load(dest/'controller.json',{})
    if controller.get('status') == 'technical_failure':
        events.append(dict(stage='controller',error=controller.get('error')))
    final = load(dest/'stage5_probability_fusion/result.json',{})
    if final.get('status') == 'unavailable':
        events.append(dict(stage='final_chief',error=final.get('failure_reason')))
    for path in dest.glob('mcq_observations/*/*/mcq_results.json'):
        for sample in read(path).get('samples',[]):
            if sample.get('status') != 'mcq_answered':
                events.append(dict(stage='vlm',patch_id=sample['image']['patch_id'],error=sample.get('error')))
    for path in dest.glob('stage5/independent_assessments/*/*/consumption.json'):
        value = read(path)
        if value.get('status') != 'independent_target_assessed':
            events.append(dict(stage='target_chief',task_id=path.parents[1].name,error=value.get('error')))
    decisions = dest/'planning/plan_decisions.jsonl'
    if decisions.is_file():
        for line in decisions.read_text().splitlines():
            value=json.loads(line)
            failures=value.get('priority_trace',{}).get('retrieval_failures') or []
            if failures:
                events.append(dict(stage='retrieval',details=failures))
    return events


def evidence_stats(dest):
    fits = Counter()
    landmarks = Counter(); categories = Counter(); findings = Counter()
    calls = failed = 0
    for path in dest.glob('mcq_observations/*/*/mcq_results.json'):
        mapping = {s['image']['patch_id']:s for s in read(path.parent/'sample_mapping.json')}
        for sample in read(path).get('samples', []):
            calls += sample.get('generate_calls', 0)
            failed += sample.get('status') != 'mcq_answered'
            answer = (sample.get('mcq_observation') or {}).get('answer', {})
            fits[answer.get('fit_status', 'failed')] += 1
            landmarks[str(answer.get('landmarks_evaluable','unavailable'))] += 1
            if answer.get('visible_findings'):
                findings[answer['visible_findings']] += 1
            choice = mapping[sample['image']['patch_id']]['private_mapping'].get(answer.get('selected_choice_id'), {})
            categories[choice.get('category','no_selected_option')] += 1
    relations = Counter(); patch_relations = Counter()
    for path in dest.glob('stage5/independent_assessments/*/*/target_assessment/assessment.json'):
        for target in read(path).get('consumption', []):
            relations[target.get('relation','unavailable')] += 1
            patch_relations.update(p.get('relation','unavailable') for p in target.get('patch_results',[]))
    api = Counter(); tokens = Counter(); finishes = Counter(); api_seconds = 0.; responses = 0
    for path in dest.rglob('http_request.json'):
        phase = 'stage2' if 'planning' in path.parts else 'final_chief' if 'stage5_probability_fusion' in path.parts else 'target_chief'
        api[phase] += 1
        response = load(path.parent / 'response.body', {})
        responses += bool(response)
        for choice in response.get('choices') or []:
            finishes[phase+':'+str(choice.get('finish_reason'))] += 1
        for k,v in (response.get('usage') or {}).items():
            if isinstance(v, (int,float)):
                tokens[k] += v
        api_seconds += load(path.parent/'http_timing.json',{}).get('elapsed_seconds',0.)
    plans = [read(p) for p in sorted(dest.glob('planning/round_*/*/attempt_*/parsed_plan.json'))]
    clue_summary = [dict(clue_id=c.get('clue_id'), evaluation_scope=c.get('evaluation_scope'),
                         feature_name=c.get('feature_name'), option_count=len(c.get('visual_options') or []))
                    for plan in plans for c in plan.get('morphology_clues',[])]
    return dict(vlm_generate_calls=calls, vlm_failed_samples=failed, fit_status=dict(fits), target_relations=dict(relations),
                target_patch_relations=dict(patch_relations),
                landmarks_evaluable=dict(landmarks), selected_option_categories=dict(categories),
                repeated_identical_findings=sum(n-1 for n in findings.values() if n>1),
                api_attempts_by_phase=dict(api), api_responses=responses, token_usage_known=dict(tokens),
                model_finish_reasons=dict(finishes),
                api_elapsed_seconds=api_seconds, clue_summary=clue_summary)


def evaluate(out, inputs, truth):
    if not all((out / 'cases' / r['case_id'] / 'seal.json').is_file() for r in inputs):
        raise ValueError('All 22 cases must be sealed before opening ground truth')
    for row in inputs:
        dest = out / 'cases' / row['case_id']
        for name, digest in read(dest / 'seal.json')['files'].items():
            if sha(dest / name) != digest:
                raise ValueError('Sealed artifact changed: ' + str(dest / name))
    # This is the first ground-truth access in this program.
    with truth.open(newline='') as stream:
        gt_rows = {r['case_id']: r for r in csv.DictReader(stream)}
    paired = []
    matrix = Counter()
    for row in inputs:
        case = row['case_id']
        dest = out / 'cases' / case
        pred = prediction(dest)
        mil = row['dsmil_result']['dsmil_prediction']
        baseline = ALIASES.get(max(mil, key=mil.get), max(mil, key=mil.get))
        gt = gt_rows[case]['gt']
        before, after = baseline == gt, pred['label'] == gt
        category = (('正确保持' if after else '错误引入') if before else ('成功纠错' if after else '未能纠错')) if pred['available'] else '无输出'
        matrix[category] += 1
        paired.append(dict(order=row['order'], case_id=case, gt=gt, mil=baseline, agentflow=pred['label'],
                           category=category, source=pred['source'], mil_fallback=pred['fallback'],
                           successful_fusion=pred['fusion'], technical_failure=bool(failure_events(dest)),
                           controller_recovered=bool(read(dest/'controller.json').get('recovery')),
                           output_available=pred['available'], stratum=gt_rows[case]['stratum'],
                           gt_outside_initial_top3=gt not in [ALIASES.get(k,k) for k in sorted(mil,key=mil.get,reverse=True)[:3]]))
    assert sum(r['mil'] == r['gt'] for r in paired) == 14
    corrections = sum(r['category'] == '成功纠错' and r['successful_fusion'] and not r['mil_fallback'] for r in paired)
    introduced = matrix['错误引入']
    summary = dict(denominator=22, mil_correct=14, agentflow_correct=sum(r['agentflow'] == r['gt'] for r in paired),
                   paired_categories=dict(matrix), successful_fusion_corrections=corrections,
                   net_corrections=corrections-introduced, correction_rate=corrections/8,
                   correct_retention_rate=matrix['正确保持']/14,
                   mil_fallback=sum(r['mil_fallback'] for r in paired),
                   technical_failures=sum(r['technical_failure'] for r in paired),
                   recovered_controller_interruptions=sum(r['controller_recovered'] for r in paired),
                   unavailable=sum(not r['output_available'] for r in paired),
                   successful_fusion=sum(r['successful_fusion'] for r in paired),
                   per_class={k: dict(total=2, mil_correct=sum(r['gt']==k and r['mil']==k for r in paired),
                                      agentflow_correct=sum(r['gt']==k and r['agentflow']==k for r in paired)) for k in LABELS},
                   confusion_matrix={k: dict(Counter(r['agentflow'] or 'unavailable' for r in paired if r['gt']==k)) for k in LABELS},
                   exploratory=True)
    write(out / 'evaluation/paired_cases.json', paired)
    write(out / 'evaluation/metrics.json', summary)
    with (out / 'evaluation/paired_cases.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    return summary


CSS = '''body{font:15px/1.6 system-ui;margin:auto;padding:24px;max-width:1450px;background:#f4f6fa;color:#213047}section,article{background:white;padding:20px;border:1px solid #dce3ed;border-radius:10px;margin:16px 0}a{color:#225b9c}table{width:100%;border-collapse:collapse}td,th{border-bottom:1px solid #ddd;padding:9px;text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:650px;overflow:auto;background:#f6f8fb;padding:12px;font-size:12px}summary{cursor:pointer;color:#225b9c}img{max-width:100%;max-height:600px;object-fit:contain}.pair{display:grid;grid-template-columns:256px 256px 1fr;gap:18px}.pair img{width:256px}.thumb{position:relative;max-width:1000px}.thumb img{width:100%}.thumb svg{position:absolute;left:0;top:0;width:100%;height:100%}.bar{display:inline-block;height:6px;background:#417eb4}input,select{padding:10px;margin:8px}.muted{color:#65758b}@media(max-width:850px){.pair{grid-template-columns:1fr}table{font-size:12px}body{padding:12px}}'''


def page(path, title, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>'+esc(title)+'</title><style>'+CSS+'.thumb img{display:block;width:100%;max-height:none}</style><body><h1>'+esc(title)+'</h1>'+body+'</body></html>')


def render(out, inputs):
    assessed = {r['case_id']:r for r in load(out / 'evaluation/paired_cases.json', [])}
    thumbs = load(ROOT / 'artifacts/baselines/fixed_split_11class_fold0_v1/test_thumbnails.json', {})
    thumbs = {r['slide_id']:r for r in thumbs.get('items', [])}
    geometry_path = ROOT/'artifacts/baselines/vlm_thumbnail_11class_v1/full/20261124_run01/thumbnail_manifest.jsonl'
    geometries = {r['slide_id']:r for r in map(json.loads,geometry_path.read_text().splitlines())}
    summaries = []
    for row in inputs:
        case = row['case_id']; dest = out / 'cases' / case
        target = out / 'web/cases' / (case + '.html')
        def link(path, label):
            return '<a href="'+esc(quote(os.path.relpath(path,target.parent),safe='/._-'))+'">'+esc(label)+'</a>'
        def image(path):
            return '<img loading="lazy" src="'+esc(quote(os.path.relpath(path,target.parent),safe='/._-'))+'">' if path and Path(path).is_file() else '<p>图像尚未保存</p>'
        controller = load(dest / 'controller.json', {'status':'not_started'})
        pred = prediction(dest)
        stat = evidence_stats(dest)
        summaries.append(dict(case_id=case, order=row['order'], status=controller['status'], **{k:v for k,v in pred.items() if k!='research_prediction'}, evidence=stat))
        body = link(out / 'index.html', '← 22例总览') + '<p>执行状态：'+esc(controller['status'])+'；封存：'+str((dest/'seal.json').exists())+'</p>'
        if case in assessed:
            body += '<section><h2>封存后对照</h2>'+pretty(assessed[case])+'</section>'
        thumb = thumbs.get(case, {}).get('image_path')
        body += '<section><h2>WSI 与 ROI 空间定位</h2><div class="thumb">'+image(thumb)
        dedup = load(Path(row['stage0_cache']) / 'serial_section_dedup.json', {})
        dimensions = dedup.get('coordinate', {}).get('level0_window', [0,0,1,1])[2:]
        mappings = []
        for mapping in sorted(dest.glob('mcq_observations/*/*/sample_mapping.json')):
            mappings.extend(read(mapping))
        geometry = geometries.get(case)
        if thumb and mappings and geometry:
            # The exported thumbnail is a square letterbox, not a stretched WSI.
            ew,eh=geometry['export_dimensions'];cw,ch=geometry['content_dimensions']
            left,top,_,_=geometry['padding_ltrb'];sw,sh=geometry['source_dimensions']
            body += '<svg viewBox="0 0 '+str(ew)+' '+str(eh)+'" preserveAspectRatio="none">'
            for i,sample in enumerate(mappings):
                b = sample['image'].get('level0_bbox') or sample['image'].get('bbox')
                if b:
                    body += '<rect x="%s" y="%s" width="%s" height="%s" fill="none" stroke="%s" stroke-width="0.8"><title>%s</title></rect>'%(left+b[0]/sw*cw,top+b[1]/sh*ch,(b[2]-b[0])/sw*cw,(b[3]-b[1])/sh*ch,['#e84b4b','#19ac7c','#3766e8'][i//5%3],esc(sample['image'].get('patch_id')))
            body += '</svg>'
        body += '</div>'+details('Stage 0 去重状态与复用来源', dedup)+'</section>'
        mil = row['dsmil_result']['dsmil_prediction']
        body += '<section><h2>MIL 与最终十一类概率</h2><p>来源：'+esc(pred['source'])+'；最终标签：'+esc(pred['label'])+'</p><table><tr><th>类别</th><th>MIL</th><th>AgentFlow</th><th>变化</th></tr>'
        for k in sorted(mil, key=mil.get, reverse=True):
            final = pred['probabilities'].get(k)
            body += '<tr><td>'+esc(ALIASES.get(k,k))+'</td><td>%.5f</td><td>%s</td><td>%s</td></tr>'%(mil[k], '—' if final is None else '%.5f'%final, '—' if final is None else '%+.3f pp'%((final-mil[k])*100))
        body += '</table>'+details('原始 MIL Top-3 与模型身份', row['dsmil_result'])+'</section>'
        body += '<section><h2>Stage 2 线索、全部选项与原始输出</h2>'
        for p in sorted(dest.glob('planning/round_*/*/attempt_*/parsed_plan.json')):
            body += pretty(read(p))
        body += '</section><section><h2>Stage 3 · Partial CONCH Top-5 检索</h2>'
        decisions = dest/'planning/plan_decisions.jsonl'
        if decisions.is_file():
            for line in decisions.read_text().splitlines():
                decision = json.loads(line)
                for action,trace in decision.get('priority_trace',{}).get('conch_focal_retrieval',{}).items():
                    body += '<h3>'+esc(action)+'</h3>'+pretty({k:trace.get(k) for k in ('query','primary_magnification','candidate_count','actual_patch_count','patch_count_shortfall','selected_patches','overlaps','shared_source_action_ids')})
                    body += details('完整检索排名、排除与模型身份', trace)
        body += '</section><section><h2>Partial Top-5、ROI＋5× Context 与 VLM 回答</h2>'+details('观察统计',stat)
        for p in sorted(dest.glob('mcq_observations/*/*/mcq_results.json')):
            body += '<h3>'+esc(p.parents[1].name)+'</h3>'
            mapping = {s['image']['patch_id']:s for s in read(p.parent/'sample_mapping.json')}
            for sample in read(p).get('samples', []):
                source = mapping[sample['image']['patch_id']]
                body += '<article><h4>'+esc(sample['image']['patch_id'])+'</h4><div class="pair">'+image(sample['image'].get('image_path'))+image(sample['context'].get('image_path'))+pretty(sample.get('mcq_observation') or sample)+'</div>'+details('实际问题、选项顺序、原始选项映射与双图配准',source)+'</article>'
        body += '</section><section><h2>Global CONCH 成分测量</h2>'
        for p in sorted(dest.glob('retrieval/conch_ratio/*.json')):
            value = read(p)
            body += pretty({k:v for k,v in value.items() if k not in ('predictions','failures')})+details('全部 Global patch 结果与失败', value)
        body += '</section><section><h2>目标 Chief 关系与证据消费</h2>'
        for p in sorted(dest.glob('stage5/independent_assessments/*/*/target_assessment/assessment.json')):
            body += pretty(read(p))
        body += '</section><section><h2>最终 Chief 调分理由与融合输入</h2>'+pretty(load(dest/'stage5_probability_fusion/result.json',{}))+details('最终融合实际输入',load(dest/'stage5_probability_fusion/input.json',{}))+'</section>'
        body += '<section><h2>原始请求、失败及封存</h2>'+pretty(controller)+details('逐阶段技术失败',failure_events(dest))
        for p in sorted(dest.rglob('http_request.json')):
            body += '<p>'+link(p,str(p.relative_to(dest)))+'</p>'
        body += details('封存哈希',load(dest/'seal.json',{}))+'</section>'
        page(target, '%02d · %s'%(row['order'],case), body)
    write(out/'web/derived_status.json',summaries)
    body = '<p>固定22例探索性实验。推理不读取 GT；22例全部封存后独立评估。技术失败、MIL 回退与成功融合分别记录。</p>'
    metrics = load(out/'evaluation/metrics.json')
    body += pretty(metrics) if metrics else '<p>尚未完成统一封存，当前不计算 GT 指标。</p>'
    body += '<input id="q" placeholder="筛选病例、标签、状态" oninput="document.querySelectorAll(\'tbody tr\').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(this.value.toLowerCase()))"><table><thead><tr><th>#</th><th>病例</th><th>状态</th><th>最终</th><th>来源</th><th>封存后对照</th></tr></thead><tbody>'
    for item in summaries:
        case=item['case_id']; pair=assessed.get(case,{})
        body += '<tr><td>'+str(item['order'])+'</td><td><a href="web/cases/'+case+'.html">'+case+'</a></td><td>'+esc(item['status'])+'</td><td>'+esc(item['label'])+'</td><td>'+esc(item['source'])+'</td><td>'+esc(pair.get('category','待统一封存'))+'</td></tr>'
    page(out/'index.html','AgentFlow · Balanced22',body+'</tbody></table>')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--evaluate',action='store_true')
    parser.add_argument('--truth',type=Path,default=ROOT/'run/agentflow_balanced22_plan_20261224_v1/selected22.csv')
    args=parser.parse_args();out=args.output.resolve();inputs=read(out/'inference_inputs.json')
    if args.evaluate:
        print(json.dumps(evaluate(out,inputs,args.truth),ensure_ascii=False))
    render(out,inputs)


if __name__=='__main__':
    main()
