"""Render a complete, local first10 audit from persisted artifacts; no model/WSI calls."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import re
from urllib.parse import quote

NAMES={'H_SSL':'SSL','H_HP':'HP','H_TSA':'TSA','H_USA':'USA','H_TA':'TA','H_TVA':'TVA','H_INFLAMMATORY':'炎性息肉'}
CATEGORIES={'morphology_observation':'形态观察','quality_or_limitation':'质量／局限','diagnostic_interpretation':'诊断解释（隔离）','recommendation':'建议（隔离）','supplied_background':'背景（隔离）','unverifiable_or_ambiguous':'不可核实（隔离）'}
CSS='''*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:#213047;font:14px/1.7 system-ui,-apple-system,sans-serif}main{max-width:1480px;margin:auto;padding:24px}a{color:#245e9b}h1{font-size:27px}h2{font-size:22px}h3{font-size:17px}h1,h2,h3{line-height:1.4;overflow-wrap:anywhere}p,a,summary{overflow-wrap:anywhere}section,article.card{background:white;border:1px solid #dce4ee;border-radius:12px;padding:22px;margin:18px 0;scroll-margin-top:80px}nav{position:sticky;top:0;z-index:10;display:flex;flex-wrap:wrap;gap:8px;background:#f3f6faf2;padding:12px 0}nav a,button,.button{border:1px solid #d3deeb;padding:7px 12px;border-radius:7px;background:white;color:#245478;text-decoration:none;cursor:pointer}button[aria-selected=true]{background:#245478;color:white}.muted{color:#62748b}.note{padding:12px;background:#fff5df;border-left:3px solid #c69736}.good{color:#1e7150}.bad{color:#9d4038}.badge{display:inline-block;padding:3px 8px;border-radius:5px;background:#edf1f7;font-size:12px}.support{background:#e1f4e9;color:#22633e}.conflict,.failed{background:#f9e7e3;color:#963d31}.not_observed,.pending{background:#edf0f6;color:#53647c}table{border-collapse:collapse;width:100%;margin:12px 0}th,td{border-bottom:1px solid #e3e9f0;text-align:left;vertical-align:top;padding:10px}th{background:#f4f7fb;white-space:nowrap}.scroll{overflow:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.65 ui-monospace,monospace;max-height:580px;overflow:auto}details{margin:12px 0}summary{cursor:pointer;color:#245e9b;font-weight:600}.stats,.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}.stat{padding:15px;border:1px solid #dce4ee;background:white;border-radius:9px}.stat b{display:block;font-size:24px}.patch{display:grid;grid-template-columns:220px minmax(0,1fr) minmax(0,1fr);gap:18px;padding:20px 0;border-top:1px solid #dde5ef}.patch img,.composition img{display:block;width:100%;aspect-ratio:1;object-fit:contain;background:#fafafa}.image-meta{font-size:11px;word-break:break-word}.text-box{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fb;padding:14px;border-radius:7px;max-height:410px;overflow:auto}.formal{background:#edf7f1}.fragment{border-left:3px solid #8aba9c;padding:8px 12px;margin:9px 0;white-space:pre-wrap;overflow-wrap:anywhere}.fragment.isolated{border-color:#c9a788;background:#fbf4ef}.tabs{display:flex;gap:8px;flex-wrap:wrap;margin:15px 0}.composition{min-width:0;overflow-wrap:anywhere;border:1px solid #e0e6ee;border-top:4px solid #7895ad;padding:12px;border-radius:7px}.composition.serrated{border-top-color:#8057a5}.composition.tubular{border-top-color:#a36f46}.composition.villous{border-top-color:#3f6b92}.scorebar{height:5px;background:#7198bc;border-radius:3px;min-width:0}.target{border-left:4px solid #b2c5d8;padding:14px;margin:15px 0}.citations{background:#f6f8fb;padding:12px;border-radius:7px}.overview img{display:block;width:100%;max-height:460px;object-fit:contain;background:#fafafa}.status-line{display:flex;gap:10px;flex-wrap:wrap;align-items:center}input,select{padding:9px;border:1px solid #cfdae6;border-radius:6px}footer{color:#687b90;padding:20px 0}button:hover,a:hover{filter:brightness(.94)}[hidden]{display:none!important}@media(max-width:850px){main{padding:12px}.patch{grid-template-columns:1fr}.patch img{max-width:330px}section{padding:16px}}@media print{nav,button,input,select{display:none}.task-panel[hidden]{display:block!important}.text-box,pre{max-height:none;overflow:visible}.patch{break-inside:avoid}}'''
JS='''function showTask(id){document.querySelectorAll('.task-panel').forEach(p=>p.hidden=p.id!==id);document.querySelectorAll('[data-task]').forEach(b=>b.setAttribute('aria-selected',String(b.dataset.task===id)));}function filterCases(){const q=(document.getElementById('search')?.value||'').toLowerCase();const s=document.getElementById('status-filter')?.value||'';document.querySelectorAll('[data-case-row]').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(q)||(s&&r.dataset.status!==s));}function filterComposition(button,category){const section=button.closest('.ratio-group');section.querySelectorAll('.composition').forEach(c=>c.hidden=category!=='all'&&c.dataset.category!==category);section.querySelectorAll('[data-category-filter]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.categoryFilter===category)));}function revealCitation(){if(!location.hash)return;const t=document.getElementById(decodeURIComponent(location.hash.slice(1)));if(t){let p=t;while(p){if(p.classList?.contains('task-panel'))showTask(p.id);if(p.tagName==='DETAILS')p.open=true;p=p.parentElement;}t.scrollIntoView({block:'center'});}}window.addEventListener('hashchange',revealCitation);revealCitation();'''


def read(path,default=None):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return default


def esc(value):return html.escape(str(value))
def pretty(value):return '<pre>'+esc(json.dumps(value,ensure_ascii=False,indent=2,default=str))+'</pre>'
def detail(title,content):return '<details><summary>'+esc(title)+'</summary>'+content+'</details>'
def table(headers,rows):return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+v+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def badge(value):return '<span class="badge '+esc(value)+'">'+esc(value)+'</span>'
def pct(value):return '—' if value is None else '%0.4f%%'%(value*100)


class Page:
    def __init__(self,path):self.path=Path(path);self.images=[];self.links=[];self.fragments=0;self.missing_observed_images=[]
    def link(self,path,label):
        path=Path(path)
        if not path.exists():return '<span class="muted">'+esc(label)+'（未保存）</span>'
        self.links.append(str(path.resolve()));url=quote(os.path.relpath(path,self.path.parent),safe='/._-')
        return '<a href="'+esc(url)+'">'+esc(label)+'</a>'
    def display_asset(self,path):
        path=Path(path).resolve()
        root=Path(__file__).resolve().parents[1]
        if path.is_relative_to(root):return path
        asset_root=self.path.parent
        while asset_root.name!='audit' and asset_root!=asset_root.parent:asset_root=asset_root.parent
        asset=asset_root/'external_assets'/(hashlib.sha256(str(path).encode()).hexdigest()[:20]+path.suffix)
        asset.parent.mkdir(parents=True,exist_ok=True)
        if not asset.exists():asset.symlink_to(path)
        elif asset.resolve()!=path:raise ValueError('external display asset collision')
        return asset
    def image(self,path,label):
        if not path or not Path(path).is_file():return '<p class="muted">实际图像不可用；保留失败记录。</p>'
        path=self.display_asset(path);self.images.append(str(path.resolve()));url=quote(os.path.relpath(path,self.path.parent),safe='/._-')
        return '<a href="'+esc(url)+'"><img loading="lazy" src="'+esc(url)+'" alt="'+esc(label)+'"></a>'
    def raw(self,path,title):
        path=Path(path)
        if not path.exists():return ''
        if path.suffix=='.json' or path.name=='response.body':
            data=read(path)
            text=pretty(data) if data is not None else '<pre>'+esc(path.read_text(errors='replace'))+'</pre>'
        else:text='<pre>'+esc(path.read_text(errors='replace'))+'</pre>'
        return detail(title,self.link(path,'打开原始文件')+text)
    def finish(self,title,body):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        document='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+esc(title)+'</title><style>'+CSS+'</style></head><body><main>'+body+'<footer>页面仅读取已保存产物，不调用模型、不改写推理结果。研究分数未校准；最终输出可用不等于完整取证成功或医学准确性验证通过。</footer></main><script>'+JS+'</script></body></html>'
        self.path.write_text(document)
        return dict(page=str(self.path),images=len(self.images),unique_images=len(set(self.images)),local_links=len(self.links),displayed_fragments=self.fragments,missing_observed_images=self.missing_observed_images)


def probabilities(page,prior,prediction):
    seven=(prior or {}).get('morphology_probabilities',{})
    eleven=(prior or {}).get('dsmil_prediction',{})
    final7=(prediction or {}).get('probabilities') or {}
    final11=((prediction or {}).get('dataset_prediction') or {}).get('probabilities') or {}
    rows=[]
    for label in NAMES:
        value=final7.get(label);before=seven.get(label)
        delta='—' if before is None or value is None else '%+.4f pp'%((value-before)*100)
        rows.append([esc(label+' · '+NAMES[label]),pct(before),pct(value),delta,'<div class="scorebar" style="width:'+str(max(0,min(1,value or 0))*100)+'%"></div>'])
    body=table(['七类','MIL','最终采用','变化','最终分数'],rows)
    if eleven:
        body+=detail('独立十一类完整分布',table(['十一类','MIL','最终采用'],[[esc(k),pct(v),pct(final11.get(k))] for k,v in eleven.items()]))
    return body


def resource_summary(out):
    from datetime import datetime
    file=Path(out)/'resources.jsonl'
    if not file.exists():return dict(status='not_yet_sampled')
    rows=[];errors=0
    for line in file.read_text().splitlines():
        try:
            row=json.loads(line);fields=row['gpu']['stdout'].split(',')
            if row['gpu'].get('returncode')!=0 or len(fields)<6:raise ValueError('missing sample')
            rows.append(dict(time=datetime.fromisoformat(row['timestamp']).timestamp(),memory=float(fields[2]),free=float(fields[3]),util=float(fields[4])))
        except (ValueError,KeyError,TypeError):errors+=1
    if not rows:return dict(status='unavailable',failed_samples=errors)
    return dict(status='sampled',physical_gpu=2,samples=len(rows),failed_samples=errors,
        observed_device_peak_memory_mib=max(r['memory'] for r in rows),minimum_free_memory_mib=min(r['free'] for r in rows),
        mean_device_GPU_utilization_percent=sum(r['util'] for r in rows)/len(rows),
        sampled_span_hours=(max(r['time'] for r in rows)-min(r['time'] for r in rows))/3600,
        interval_seconds=15,limitation='15-second device snapshots, not continuous process peak; PID snapshots retained; external processes are not attributed to AgentFlow')


def derived_execution(records):
    phase_cases={};events={};preparation_seconds=0.;incomplete_preparation_times=0
    for case,record in records.items():
        if not record:continue
        case_events=[]
        for f in record.get('failures',[]):case_events.append(dict(stage=f['stage'],kind='controller',error=f['error']))
        availability=record.get('preprocessing_availability') or {}
        for a in availability.get('preparation_attempts',[]):
            meta=a['record']
            if 'elapsed_seconds' in meta:preparation_seconds+=meta['elapsed_seconds']
            else:incomplete_preparation_times+=1
            if meta.get('status')=='failed':case_events.append(dict(stage='stage0_preprocessing',kind='local_attempt',error=meta.get('error'),source=a['attempt_meta_path']))
        for directory in (Path(record['attempt_dir']).parent).glob('attempt_*'):
            planning=directory/'planning/plan_decisions.jsonl'
            if planning.exists():
                for line in planning.read_text().splitlines():
                    try:decision=json.loads(line)
                    except ValueError:continue
                    trace=decision.get('priority_trace',{})
                    for failure in trace.get('retrieval_failures',[]):
                        case_events.append(dict(stage='stage3_retrieval',kind='focal_failure',record=failure,source=str(planning)))
            for file in directory.glob('retrieval/conch_ratio/*.json'):
                ratio=read(file,{})
                if ratio.get('failures'):case_events.append(dict(stage='stage4_ratio',kind='measurement_failure',count=len(ratio['failures']),coverage=ratio.get('coverage'),source=str(file)))
            for file in directory.glob('independent_observations/*/*/descriptions.json'):
                bundle=read(file,{})
                for sample in bundle.get('samples',[]):
                    if sample.get('status')!='described':case_events.append(dict(stage='stage4_description_or_binding',kind='sample_failure',status=sample.get('status'),source=str(file)))
        for name,count in record.get('statistics',{}).get('intermediate_failures_by_phase',{}).items():
            if count:case_events.append(dict(stage=name,kind='model_attempt_failure',count=count))
        if record.get('fusion_failed'):case_events.append(dict(stage='stage5_fusion',kind='final_fusion_failed'))
        events[case]=case_events
        for stage in {e['stage'] for e in case_events}:phase_cases[stage]=phase_cases.get(stage,0)+1
    sealed=sum(r is not None for r in records.values())
    return dict(sealed_denominator=sealed,requested_denominator=10,
        cases_with_observed_failure_by_phase=phase_cases,
        rates_on_sealed_denominator={k:v/sealed for k,v in phase_cases.items()} if sealed else {},
        events=events,preprocessing_elapsed_seconds_known=preparation_seconds,
        preprocessing_attempts_with_unknown_interrupted_time=incomplete_preparation_times,
        definitions='read-only event audit includes recovered technical failures; support/conflict/not_observed are relations, not technical failures; skipped stages are not called successful',
        inference_predictions_modified=False)


def render_case(out,case,ordinal,record=None,reference_dir=None):
    out=Path(out)
    page=Page(out/'audit/cases'/(case+'.html'))
    source=Path(reference_dir) if reference_dir else Path(record['attempt_dir']) if record else None
    if source is None:
        staged=sorted((out/'cases'/case).glob('attempt_*'))
        source=staged[-1] if staged else None
    pending=record is None and reference_dir is None
    prior=read(source/'dsmil_saved_prior.json') if source else None
    if prior is None:
        base=read(out/'stage1_inputs.json',{});item=next((x for x in base.get('items',[]) if x['case_id']==case),None)
        if item:
            try:
                from run_agentflow_fixed_test import saved_prior
                prior=saved_prior(case,item,base).to_dict()
            except Exception:prior=None
    result=read(source/'result.json',{}) if source else {}
    decision=result.get('chief_decision') or (read(source/'chief/final_decision.json',{}) if source else {})
    prediction=((record or {}).get('research_prediction') or decision.get('research_prediction')) if not pending else None
    workflow=(record or {}).get('workflow') or result.get('neutral_workflow',{})
    exposure=read(out/'development_exposure.json',{})
    exposed=case in exposure.get('known_development_or_audit_exposed_ids',[])
    completion=(record or {}).get('completion_status','工程验证参考' if reference_dir else '阶段产物已保存（未封存）' if source else '尚未封存')
    body='<header><p>'+page.link(out/'comparison.html','← 前10例审计总览')+'</p><h1>'+esc(case)+'</h1><div class="status-line">'+badge(completion)+'<span>原 test 顺序第 '+str(ordinal)+' / 10 例</span><span>'+('已知开发／审计暴露' if exposed else '未列入已知清单；不宣称完全未暴露')+'</span></div></header>'
    if pending and source:body+='<p class="note">当前展示已保存的阶段产物，整例尚未封存，不计入完成数或评分。最终采用分布将在封存核验后填入。</p>'
    if reference_dir:body+='<p class="note">这是工程验证参考病例，不属于前10例的评估分母。</p>'
    body+='<nav>'+''.join('<a href="#'+key+'">'+title+'</a>' for key,title in [('overview','原始全片'),('stage1','1 · MIL输入'),('stage2','2 · 规划'),('stage3','3 · 检索与比例'),('stage4','4 · 图像与观察'),('stage5','5 · 证据与融合'),('execution','执行、失败与成本')])+'</nav>'
    thumbnail_index=read(Path(__file__).resolve().parents[1]/'artifacts/baselines/fixed_split_11class_fold0_v1/test_thumbnails.json',{})
    thumbnail=next((t for t in thumbnail_index.get('items',[]) if t.get('slide_id')==case),None)
    body+='<section id="overview" class="overview"><h2>原始全片缩略图 · 仅供审计展示</h2>'
    if thumbnail:body+=page.image(thumbnail.get('image_path'),'原始WSI全片缩略图 '+case)+detail('缩略图身份与来源',pretty(thumbnail))
    else:body+='<p class="muted">未找到对应的无标签全片缩略图，不以其他病例替代。</p>'
    body+='<p class="muted">不加诊断标注，不作为新的模型输入。</p></section>'
    body+='<section id="stage1"><h2>Stage 1 · 固定 fold-0 保存预测复用</h2><p class="muted">同一份11类真实保存概率用于 MIL 基线与 AgentFlow 初始输入；新 DSMIL 前向 0 次。真值未进入推理。</p>'+probabilities(page,prior,prediction)
    body+=detail('来源、checkpoint 与输入合同',pretty((prior or {}).get('provenance'))+pretty((prior or {}).get('checkpoint')))+'</section>'
    body+='<section id="stage2"><h2>Stage 2 · 鉴别规划与目标</h2>'
    clues={};plan_files=sorted(source.glob('planning/round_*/*/attempt_*/parsed_plan.json')) if source else []
    if plan_files:
        plan_file=plan_files[-1];plan=read(plan_file,{})
        valid=read(plan_file.parent/'validation.json',{}).get('valid')
        body+='<p>最后保存的计划提案：'+badge('validated' if valid else 'failed')+'；未通过的提案保留在执行原文中。</p>'
        clues={c['clue_id']:c for c in plan.get('morphology_clues',[])}
        body+=table(['目标','定义与检索描述','主倍率／范围'],[[esc(k+' · '+str(c.get('feature_name',''))),esc(c.get('morphological_definition',''))+'<p>'+esc(c.get('retrieval_description',''))+'</p>',pretty(c.get('observation_requirements'))] for k,c in clues.items()])
        body+=detail('完整鉴别组合与原始计划',pretty(plan.get('differential_pairs'))+page.raw(plan_file,'完整 Planner JSON'))
    else:body+='<p class="muted">尚无可用计划。若该阶段失败，最终合法 MIL 回退仍单独保留。</p>'
    body+='</section><section id="stage3"><h2>Stage 3 · 实际检索、数量与比例测量</h2>'
    for task in workflow.get('tasks',[]):
        body+='<p>'+esc(task.get('task_id',''))+'：实际 '+esc(task.get('selected_patch_count',0))+' 张；新观察 '+esc(task.get('image_observation_calls',0))+'，复用 '+esc(task.get('reused_observations',0))+'。</p>'
    planning_decisions=source/'planning/plan_decisions.jsonl' if source else None
    if planning_decisions and planning_decisions.exists():
        for line in planning_decisions.read_text().splitlines():
            try:saved_plan=json.loads(line)
            except ValueError:continue
            for action,audit in saved_plan.get('priority_trace',{}).get('conch_focal_retrieval',{}).items():
                body+='<h3>'+esc(action)+' · 实际 focal 检索</h3>'+pretty({k:audit.get(k) for k in ['primary_magnification','actual_patch_count','patch_count_shortfall','candidate_count','model_call_attempted','selection_method','reason','cache_reuse']})+detail('选中图块、cosine排名、排除与范围来源',pretty(audit))
                body+='<p class="muted">以下只展示实际检索图像，不代表已完成VLM观察或证据采用；cosine不是诊断概率。</p><div class="grid">'
                for picked in audit.get('selected_patches',[]):
                    body+='<article class="composition retrieval-card"><b>排名 '+esc(picked.get('retrieval_rank'))+' · '+esc(picked.get('magnification'))+'×</b>'+page.image(picked.get('image_path'),str(action)+' 检索图像')+'<p>cosine：'+esc(picked.get('conch_similarity'))+'</p>'+detail('实际位置与来源',pretty(picked))+'</article>'
                body+='</div>'
        body+='<p>'+page.link(planning_decisions,'完整计划决策与检索 trace')+'</p>'
    body+='<p class="muted">p_serrated是既有CONCH锯齿门控分数（0.85门槛），不是准确率或T/V概率；比例是局部patch计数，不是全片面积。</p>'
    ratios=sorted(source.glob('retrieval/conch_ratio/*.json')) if source else []
    seen=set()
    for rid,file in enumerate(ratios):
        ratio=read(file,{})
        key=ratio.get('provenance',{}).get('inference_key',str(file));reused=key in seen;seen.add(key)
        body+='<div class="ratio-group"><h3>'+esc(ratio.get('clue_id',file.stem))+' · Composition '+badge(ratio.get('measurement_status','unknown'))+'</h3><p class="muted">'+('同一结果复用，不重复计算新模型观察。' if reused else '真实保存的局部 patch 计数测量；不是整例面积比例。')+'</p>'+pretty(dict(counts=ratio.get('counts'),coverage=ratio.get('coverage'),fractions=ratio.get('proportions_all_classified'),within_conventional=ratio.get('conventional_internal_proportions'),diagnostic_scoring_status=ratio.get('diagnostic_scoring_status')))
        if not reused:
            body+='<div class="tabs">'+''.join('<button type="button" data-category-filter="'+cat+'" onclick="filterComposition(this,\''+cat+'\')">'+label+'</button>' for cat,label in [('all','全部'),('villous','绒毛'),('tubular','管状'),('serrated','锯齿'),('failed','失败')])+'</div><div class="grid">'
            for i,row in enumerate(ratio.get('predictions',[])+[dict(f.get('source',{}),architecture_label='failed',failure=f) for f in ratio.get('failures',[])]):
                category=row.get('architecture_label','unknown')
                body+='<article class="composition '+esc(category)+'" data-category="'+esc(category)+'"><b>CP'+str(i+1).zfill(2)+' · '+esc(category)+'</b>'+page.image(row.get('image_path'),'Composition '+str(i+1))+'<p>p_serrated：'+esc(row.get('p_serrated','不可用'))+'</p>'+detail('物理来源／局部分类／失败',pretty(row))+'</article>'
            body+='</div>'
        body+=page.raw(file,'完整测量与来源合同')+'</div>'
    if not ratios:body+='<p class="muted">本例没有保存比例任务结果，不补造组成分数。</p>'
    body+='</section><section id="stage4"><h2>Stage 4 · 每张图独立观察、完整原文与片段消费</h2><p class="note">VLM 仅接收当前单图、实际倍率与 colorectal 部位；具体目标进入后续 Chief。下方逐图保留实际输入，而不是从配置推测输入。</p>'
    bundles=sorted(source.glob('independent_observations/*/*/descriptions.json')) if source else []
    classifications={}
    assessments=[]
    if source:
        for file in source.glob('stage5/independent_assessments/*/*/classification/*/classification.json'):
            c=read(file,{});classifications[(file.parents[3].name,c.get('description_id'))]=(c,file)
        for file in source.glob('stage5/independent_assessments/*/*/target_assessment/assessment.json'):
            assessments.append((read(file,{}),file))
    anchors={};panels=[];buttons=[]
    for gi,file in enumerate(bundles):
        bundle=read(file,{});task=file.parents[1].name;cid=task.rsplit('_',1)[-1];panel='task-'+str(gi)
        buttons.append('<button type="button" data-task="'+panel+'" aria-selected="'+str(gi==0).lower()+'" onclick="showTask(\''+panel+'\')">'+esc(cid+' · '+str(clues.get(cid,{}).get('feature_name','观察组')))+'</button>')
        content='<div class="task-panel" id="'+panel+'" '+('hidden' if gi else '')+'><h3>'+esc(task)+'</h3>'+pretty(dict(counts=bundle.get('counts'),coverage=bundle.get('description_coverage')))
        for pi,sample in enumerate(bundle.get('samples',[])):
            image=sample.get('image',{});desc=sample.get('description') or {};pid=image.get('patch_id','unknown');did=desc.get('description_id');card='patch-'+str(gi)+'-'+str(pi)
            for value in (pid,did):
                if value and value not in anchors:anchors[value]=card
            classified=classifications.get((task,did))
            if classified is None:classified=next((v for (t,d),v in classifications.items() if d==did),None)
            fragments=(classified[0].get('fragments',[]) if classified else [])
            formal=desc.get('formal_text','');allowed=[];isolated=[]
            for fi,f in enumerate(fragments):
                fid='fragment-'+str(gi)+'-'+str(pi)+'-'+str(fi)
                if f.get('fragment_id') not in anchors:anchors[f.get('fragment_id')]=fid
                exact=isinstance(f.get('start'),int) and isinstance(f.get('end'),int) and formal[f['start']:f['end']]==f.get('quote')
                page.fragments+=1
                frag='<div class="fragment '+('' if f.get('consumption_eligible') else 'isolated')+'" id="'+fid+'"><small>'+esc(CATEGORIES.get(f.get('category'),f.get('category')))+' · '+'formal['+esc(f.get('start'))+':'+esc(f.get('end'))+']'+' · '+('引文匹配' if exact else '引文未匹配')+'</small><p>'+esc(f.get('quote',''))+'</p>'+detail('分类理由、原始引用与消费资格',pretty(f))+'</div>'
                (allowed if f.get('consumption_eligible') else isolated).append(frag)
            raw=desc.get('raw_text')
            if raw is None and sample.get('raw_path') and Path(sample['raw_path']).exists():raw=Path(sample['raw_path']).read_text(errors='replace')
            missing=sample.get('status')=='described' and (not image.get('image_path') or not Path(image['image_path']).is_file())
            if missing:page.missing_observed_images.append(dict(patch_id=pid,image_path=image.get('image_path')))
            content+='<article class="patch'+(' observation-image-missing' if missing else '')+'" id="'+card+'"><div>'+page.image(image.get('image_path'),pid)+'<p class="image-meta">'+esc(pid)+' · '+esc(image.get('magnification'))+'×<br>'+('精确复用；不是新观察' if sample.get('reused') else '本轮新观察')+'</p>'+detail('图像与物理来源',pretty(image))+'</div><div><h3>VLM 完整原文</h3><div class="text-box">'+esc(raw or '没有保存可用原文')+'</div>'+detail('绑定的正式描述','<div class="text-box formal">'+esc(formal)+'</div>')+detail('实际 system/user、模型身份、上下文',pretty(desc.get('provenance')))+detail('观察失败与状态',pretty({k:v for k,v in sample.items() if k not in ('image','description')}))+'</div><div><h3>允许进入 Chief 的原文片段</h3>'+(''.join(allowed) or '<p class="muted">没有可消费片段；不能据此宣称目标阴性。</p>')+detail('被隔离的原文片段',''.join(isolated) or '<p>无</p>')+(page.link(classified[1],'完整分类结果') if classified else '<p class="muted">分类不可用</p>')+'</div></article>'
        panels.append(content+page.raw(file,'完整独立观察 bundle')+'</div>')
    body+='<div class="tabs">'+''.join(buttons)+'</div>'+''.join(panels)
    if not bundles:body+='<p class="muted">无已保存独立观察；保留阶段失败与输入不可用原因。</p>'
    body+='</section><section id="stage5"><h2>Stage 5 · Chief 关系、精确来源与最终融合</h2>'
    for a,file in assessments:
        body+='<h3>'+esc(a.get('task',{}).get('task_id',file.parents[2].name))+'</h3><p>Assessment ID：'+esc(a.get('assessment_id'))+'；融合资格：'+esc(a.get('fusion_eligible'))+'</p>'
        consumption={c['target_id']:c for c in a.get('consumption',[])}
        for target in a.get('assessment',{}).get('targets',[]):
            c=consumption.get(target['target_id'],{})
            body+='<div class="target"><h3>'+esc(target['target_id'])+' '+badge(target.get('relation'))+'</h3><p>消费资格：'+esc(c.get('eligible'))+'；局限：'+esc(target.get('reason'))+'；跨图分歧：'+esc(target.get('cross_patch_disagreement'))+'</p>'+detail('支持／反对方面、缺失条件与限制',pretty(dict(matched=target.get('matched_aspects'),opposed=target.get('opposed_aspects'),missing=target.get('missing_conditions'),limitations=target.get('limitations'),consumption=c)))
            for patch in target.get('patch_results',[]):
                pid=patch.get('patch_id');link='<a href="#'+esc(anchors[pid])+'">'+esc(pid)+'</a>' if pid in anchors else esc(pid)
                body+='<div class="citations"><p>'+link+' '+badge(patch.get('relation'))+' · '+esc(patch.get('reason'))+'</p><p>'+esc(patch.get('explanation',''))+'</p>'
                for citation in patch.get('citations',[]):
                    refs=[v for k,v in citation.items() if k.endswith('_id') and isinstance(v,str)]
                    body+='<p>'+''.join('<a href="#'+esc(anchors[v])+'">'+esc(v)+'</a> ' if v in anchors else esc(v)+' ' for v in refs)+'</p>'+pretty(citation)
                body+=detail('完整逐图关系与来源',pretty(patch))+'</div>'
            body+='</div>'
        body+=page.raw(file,'完整 Chief assessment／消费校验')
    body+='<h3>完整分数对照与最终采用来源</h3>'+probabilities(page,prior,prediction)
    if prediction:
        body+='<p class="note">最终：'+esc(prediction.get('final_label'))+'；来源 '+esc(prediction.get('source'))+'。'+('DSMIL 直接输出，达到提前结束门槛，未执行鉴别诊断。' if prediction.get('source')=='stage1_mil_early_exit' else '合法 MIL 回退，不是新形态证据改善。' if prediction.get('source')=='mil_only_fallback' else '通过合同的研究输出；不等于医学正确性验证。')+'</p>'
        if prediction.get('source')=='stage1_mil_early_exit':
            body+=detail('Stage 1 提前输出门槛、原始十一类概率与模型来源',pretty(prediction))
        body+=detail('归一化合同与失败原因',pretty({k:prediction.get(k) for k in ['decision_policy','mapping_version','score_type','calibration_status','raw_class_scores','raw_score_sum','raw_score_sum_status','normalization_method','normalization_policy_version','scaled_denominator','fusion_failure']}))
    for file in sorted(source.glob('stage5_probability_fusion/attempt_*/parsed.json')) if source else []:
        body+=page.raw(file,'最终融合原始提案 · '+file.parent.name)+page.raw(file.parent/'validation.json','该提案的实际校验结果（失败提案未采用）')
    if source:body+=page.raw(source/'stage5_probability_fusion/result.json','实际融合或回退结果')
    body+='</section><section id="execution"><h2>执行、失败、真实请求、成本与版本</h2>'
    availability=(record or {}).get('preprocessing_availability') or read(out/'mucosa_preparation/availability'/(case+'.json'))
    if availability:
        body+='<h3>Mucosa 输入准备与所有尝试</h3>'+pretty({k:v for k,v in availability.items() if k!='preparation_attempts'})
        for attempt in availability.get('preparation_attempts',[]):
            body+=detail('预处理 attempt · '+str(attempt['record'].get('status')),pretty(attempt['record'])+page.raw(Path(attempt['log_path']),'该次完整预处理日志')+page.raw(Path(attempt['mucosa_manifest']),'该次 Mucosa manifest'))
    if record:
        body+=pretty({k:record.get(k) for k in ['completion_status','prediction_availability','prediction_source','fallback_reason','morphology_adopted','successful_score_fusion','mil_fallback','eligible_target_count','case_attempt_count','elapsed_seconds_known','elapsed_complete','elapsed_wall_seconds','cost_accounted','cost_accounting_complete','execution_version','stage1_source','failures','preprocessing_availability']})
        body+=detail('调用、重试、token 与实际观察审计',pretty(record.get('statistics')))
    else:body+='<p class="muted">尚无封存执行记录。准备状态不能解释为实验完成。</p>'
    attempts=sorted((out/'cases'/case).glob('attempt_*')) if not reference_dir else [source]
    for directory in attempts:
        body+='<h3>'+esc(directory.name)+' · 全部请求／失败原文</h3>'
        body+=page.raw(directory/'controller_attempt.json','控制器 attempt 状态')
        for request in sorted(directory.rglob('http_request.json')):
            body+='<article class="card"><h3>'+esc(str(request.relative_to(directory)))+'</h3>'+page.raw(request,'实际发出的文本请求（无 Authorization header）')+page.raw(request.parent/'model_output.txt','模型完整输出原文')+page.raw(request.parent/'response.body','完整 provider 响应／usage')+page.raw(request.parent/'validation.json','该次解析／校验')+page.raw(request.parent/'attempt_status.json','该次重试状态')+'</article>'
        for file in directory.rglob('multimodal_audit.json'):body+=page.raw(file,'实际单图 VLM 输入与模型审计 · '+str(file.parent.name))
        for file in directory.glob('independent_observations/*/*/sample_*/*.txt'):body+=page.raw(file,'该attempt保存的本地VLM原文 · '+str(file.parent.name))
        if directory!=source:
            for file in directory.glob('independent_observations/*/*/descriptions.json'):body+=page.raw(file,'旧／中断attempt观察（不代表最终采用）')
        for name in ('result.json','run_manifest.json','controller_attempt.json'):
            if (directory/name).exists():body+='<p>'+page.link(directory/name,'打开 '+directory.name+'/'+name)+'</p>'
    body+=detail('完整已知开发暴露证据',pretty(exposure.get('evidence',{}).get(case,[])))+'</section>'
    return page.finish('AgentFlow · '+case+' · 完整审计',body)


def render_run(out,only_case=None):
    out=Path(out).resolve();ids=(out/'selected_test.csv').read_text().splitlines();population=(out/'test.csv').read_text().splitlines()
    if len(ids)!=10 or ids!=population[:10]:raise ValueError('audit must use the original first10 identities')
    records={c:read(out/'records'/(c+'.json')) for c in ids};pages=[]
    for i,c in enumerate(ids,1):
        if only_case is None or c==only_case:pages.append(render_case(out,c,i,records[c]))
    page=Page(out/'comparison.html');done=[r for r in records.values() if r]
    body='<header><h1>AgentFlow · 固定 test 前10例完整审计</h1><p class="muted">原 test 总体 811 例；本次只执行原顺序前 10 例，之后停止。其余 801 例未执行，也不计作失败。</p></header>'
    body+='<div class="stats">'+''.join('<div class="stat">'+esc(k)+'<b>'+esc(v)+'</b></div>' for k,v in [('已封存',str(len(done))+' / 10'),('成功分数融合',sum(r.get('successful_score_fusion',False) for r in done)),('实际形态片段采用',sum(r.get('morphology_adopted',False) for r in done)),('MIL 回退',sum(r.get('mil_fallback',False) for r in done)),('完全无输出',sum(r.get('prediction_availability')=='unavailable' for r in done))])+'</div>'
    body+='<section><h2>逐例审计</h2><p>每例包含 Stage 1–5、所有观察图像与原文、分类隔离片段、Chief 引用／消费资格、完整分布与回退、所有请求／重试、token／耗时及版本。</p><input id="search" placeholder="搜索病例、状态或结果" oninput="filterCases()"><select id="status-filter" onchange="filterCases()"><option value="">所有状态</option>'+''.join('<option value="'+x+'">'+x+'</option>' for x in ['尚未封存','阶段产物已保存（未封存）','completed','partial_failure','final_failure'])+'</select><div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in ['顺序','病例','输入准备','执行完成状态','输出／来源','七类结果','API／token','保守费用 USD（非账单）','完整审计'])+'</tr></thead><tbody>'
    for i,c in enumerate(ids,1):
        r=records[c] or {};staged=bool(list((out/'cases'/c).glob('attempt_*/controller_attempt.json')));status=r.get('completion_status','阶段产物已保存（未封存）' if staged else '尚未封存');input_state=read(out/'mucosa_preparation/availability'/(c+'.json'),{}).get('status');stats=r.get('statistics',{});tokens=stats.get('tokens_known',{}).get('total_tokens')
        body+='<tr data-case-row data-status="'+esc(status)+'">'+''.join('<td>'+v+'</td>' for v in [str(i),esc(c),badge('候选可用' if input_state=='available' else '输入不可用' if input_state=='unavailable' else '准备中'),badge(status),esc(r.get('prediction_availability','准备中'))+'<br>'+esc(r.get('prediction_source','—')),esc(r.get('seven_label','—')),esc(stats.get('http_attempts','—'))+' / '+esc(tokens if tokens is not None else '—'),esc(r.get('cost_accounted','—')),page.link(out/'audit/cases'/(c+'.html'),'打开 Stage 1–5')])+'</tr>'
    body+='</tbody></table></div></section>'
    scoring=read(out/'scoring/paired_metrics.json')
    body+='<section><h2>独立评分</h2>'
    if scoring:
        body+='<p class="note">评分分母仅本次10例；不是811例完整评估。敏感性分母 '+esc(scoring['sensitivity_denominator'])+'；其余病例不能宣称完全未暴露。slide级配对区间无法评估未知患者聚类。</p>'
        for name,title in [('primary_seven','七类主结果'),('secondary_eleven','独立十一类次结果'),('sensitivity_seven','排除已知暴露 · 七类')]:
            score=scoring[name];body+='<h3>'+title+'</h3>'+table(['模型','分母','accuracy','macro-F1'],[[label,str(score[key]['denominator']),pct(score[key]['accuracy']),pct(score[key]['macro_f1'])] for key,label in [('mil','MIL-only'),('agentflow','AgentFlow')]])+detail('逐类指标、混淆矩阵、配对变化与区间',pretty(score))
        body+=page.link(out/'scoring/paired_metrics.json','完整评分 JSON')+' · '+page.link(out/'scoring/paired_cases.csv','逐例配对评分（仅评分阶段产生）')
    else:body+='<p class="muted">所有10例封存后才独立读取真值并评分；当前没有提前计算正确性。</p>'
    derived=derived_execution(records);resources=resource_summary(out)
    (out/'audit/derived_execution_audit.json').write_text(json.dumps(derived,ensure_ascii=False,indent=2))
    (out/'audit/resource_summary.json').write_text(json.dumps(resources,ensure_ascii=False,indent=2))
    body+='</section><section><h2>逐阶段失败、准备成本与资源</h2><p class="muted">下面是对原始事件的只读补充审计，包含检索与比例测量事件；不改动冻结预测或分类评分。计时区分模型执行与先前输入准备，缺失的中断时间不填0。</p>'+detail('完整阶段失败事件与计数',pretty(derived))+detail('GPU2真实抽样占用',pretty(resources))+'</section><section><h2>配置、授权范围与运行证据</h2>'+detail('本次明确范围',pretty(read(out/'scope_request.json')))+detail('当前执行进度',pretty(read(out/'progress.json')))+detail('冻结策略与版本',pretty(read(out/'execution_freeze.json')))+detail('准备与服务状态',pretty(read(out/'status.json')))+detail('最近只读运行观察（非医学判断）',pretty(read(out/'runtime_observations.json')))
    for name in ['selected_test.csv','test.csv','runtime.frozen.yaml','predictions_without_truth.csv','development_exposure.json','protocol.json','batch_authorization.json','execution_summary.json','cost_ledger.json','resources.jsonl']:
        body+='<p>'+page.link(out/name,name)+'</p>'
    body+='</section>'
    pages.append(page.finish('AgentFlow 前10例 · 完整审计',body))
    manifest=dict(scope='original test prefix10 only',sealed=len(done),pages=pages,raw_inference_modified=False,truth_read_by_renderer=False,viewer_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    target=out/'audit/audit_manifest.json';target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--case');a=p.parse_args()
    result=render_run(a.output,a.case);print(json.dumps(dict(sealed=result['sealed'],pages=len(result['pages'])),ensure_ascii=False))


if __name__=='__main__':main()
