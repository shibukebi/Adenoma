#!/usr/bin/env python3
"""Paired text-target ablation on four fixed real ROI images. No production changes."""
import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import shutil
import time
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image
from scripts.retest_agentflow_narrative import restore_requests
from adenoma_agent.agentflow.runtime.factory import read_runtime_config,REPO_ROOT
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import PathoReasonerR1ReviewerBackend,default_reviewer_registry
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.narrative import (
    observer_prompt,build_structurer,validate_observation,DIAGNOSIS)
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.validation import ReviewerJsonSchemaValidator

VERSION='dual_narrative_text_target_ablation_v1'
COMMON_SYSTEM='''You are a pathology morphology observer. Describe visible tissue structures, cellular morphology, image quality, and observation limitations in the single supplied image. Use natural language and direct observations. Limit statements to the actual supplied field; do not infer other fields or the whole slide. Do not give a final diagnosis, classify a polyp, rank candidates, or recommend further actions. Uncertainty, inability to evaluate, and lack of clear features are acceptable; do not invent findings. Do not provide numerical confidence, hidden reasoning, or speculation.'''
CATEGORIES={
 'both_present':'两路均明确描述目标存在',
 'neutral_not_covered_guided_present':'中性未提及，目标引导描述存在',
 'explicit_conflict':'两路存在明确冲突',
 'both_uncovered_or_indeterminate':'两路均未覆盖或无法判断',
 'not_comparable_failure':'因调用或校验失败无法比较',
 'neutral_present_guided_not_covered':'中性描述存在，目标引导未覆盖',
 'other_status_difference':'其他覆盖或状态差异'}


def hash_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def prompts(request):
    # Only this allowlisted payload enters neutral VLM text. Never pass the
    # original task projection to it; that projection is used later for extraction.
    neutral='IMAGE INFORMATION:\n'+json.dumps(dict(primary_magnification=request.primary_roi.scale))+ '\nDescribe what is visible in natural language, including any limits of this local view.'
    return {'neutral':dict(system=COMMON_SYSTEM,user=neutral),
            'guided':dict(system=COMMON_SYSTEM,user=observer_prompt(request))}


def classify_pair(neutral,guided):
    if any(x.get('status')!='validated' for x in (neutral,guided)):return 'not_comparable_failure'
    a=neutral['targets'][0];b=guided['targets'][0]
    sa=a.get('status') if a['coverage']=='covered' else 'not_covered'
    sb=b.get('status') if b['coverage']=='covered' else 'not_covered'
    if sa==sb=='present':return 'both_present'
    if sa=='not_covered' and sb=='present':return 'neutral_not_covered_guided_present'
    if {sa,sb}=={'present','absent'}:return 'explicit_conflict'
    if sa in ('not_covered','uncertain','not_evaluable') and sb in ('not_covered','uncertain','not_evaluable'):return 'both_uncovered_or_indeterminate'
    if sa=='present' and sb=='not_covered':return 'neutral_present_guided_not_covered'
    return 'other_status_difference'


def text_flags(raw):
    import re
    return dict(diagnostic_or_action_text=[dict(text=m.group(),start=m.start(),end=m.end()) for m in DIAGNOSIS.finditer(raw)],
                possible_scope_expansion=[dict(text=m.group(),start=m.start(),end=m.end()) for m in re.finditer(r'whole[ -]slide|whole lesion|other (?:fields|regions)|across multiple fields|全片',raw,re.I)],
                unsourced_image_judgment_validation='unavailable',meaning='lexical flags require text review; not image truth verification')


def validated_state(directory,request):
    p=directory/'text_structuring'
    status=json.loads((p/'validation.json').read_text()) if (p/'validation.json').exists() else {'status':'not_run'}
    result=dict(status=status['status'],validation=status)
    if status['status']=='validated':
        value=json.loads((p/'extraction.json').read_text());obs=json.loads((p/'observation.json').read_text())
        result.update(targets=value['targets'],citations=obs['source_description']['citations'],observation=obs)
    else:
        result['last_parsed_extraction']=None
        parsed=sorted(p.glob('attempt_*/parsed.json'))
        if parsed:result['last_parsed_extraction']=json.loads(parsed[-1].read_text())
    result['model_calls']=len(list(p.glob('attempt_*/request.json')))
    result['retries']=max(0,result['model_calls']-1)
    return result


def render(directory,summary):
    esc=lambda x:html.escape(x if isinstance(x,str) else json.dumps(x,ensure_ascii=False,indent=2))
    sections=[]
    for pair in summary['pairs']:
        cols=[]
        for branch in ('neutral','guided'):
            r=pair['branches'][branch];d=directory/r['directory']
            raw=(d/'model_output.txt').read_text() if (d/'model_output.txt').exists() else 'unavailable'
            prompt=json.loads((d/'effective_prompt.json').read_text())
            cols.append('<article><h3>'+('A 无目标文本提示' if branch=='neutral' else 'B 目标引导')+'</h3><details><summary>实际 system/user prompt</summary><pre>'+esc(prompt)+'</pre></details><h4>完整 VLM 原文</h4><pre>'+esc(raw)+'</pre><h4>结构化及校验</h4><pre>'+esc(r['structure'])+'</pre><h4>自动标记/调用计数/耗时</h4><pre>'+esc({k:r[k] for k in ('text_flags','vlm_calls','vlm_retries','vlm_wall_seconds','structuring_wall_seconds')})+'</pre></article>')
        sections.append('<section><h2>'+pair['clue_id']+' · '+esc(pair['target_features'])+'</h2><img src="images/'+pair['clue_id']+'.png"><pre>'+esc(pair['image'])+'</pre><p>自动比较：'+esc(pair['automatic_comparison']['label'])+'</p><div class="columns">'+''.join(cols)+'</div></section>')
    body='<!doctype html><meta charset="utf-8"><title>Stage 4 paired observation</title><style>body{font:16px system-ui;margin:24px;color:#20242a}section{border-top:2px solid #888;margin-top:32px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f6f7;padding:12px}img{max-width:512px;image-rendering:auto}.columns{display:grid;grid-template-columns:1fr 1fr;gap:24px}article{min-width:0}details{border:1px solid #ccc;padding:8px}@media(max-width:900px){.columns{grid-template-columns:1fr}}</style><h1>真实 ROI 双路描述对照</h1><p>ROI 已由原目标检索获得。单病例四组；两次输出相关，不投票、不计分。自动比较与文本复核均不等于图像准确性验证。</p>'+''.join(sections)
    (directory/'comparison.html').write_text(body,encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=Path('run/narrative_141750_20261208_v2'))
    p.add_argument('--source',type=Path,default=Path('run/full_agent_141750_20261206_v1'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',required=True)
    p.add_argument('--seed',type=int,default=20261208)
    p.add_argument('--config',default='configs/agentflow/runtime_v2_probability_fusion.yaml')
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    if args.output.exists():p.error('Output must be new; do not resume or overwrite an experiment')
    started=time.time();registry=default_reviewer_registry();validator=ReviewerJsonSchemaValidator(require_dependency=True)
    original=restore_requests(args.source,registry)
    references={r['request_id']:r for r in map(json.loads,(args.reference/'reviewers/requests.jsonl').read_text().splitlines())}
    pairs=[];excluded=[]
    source_assets=[args.reference/'summary.json',args.reference/'reviewers/requests.jsonl',args.source/'reviewers/requests.jsonl',args.source/'roi/roi_candidates.jsonl']
    for task,request in original:
        if request.to_dict()!=references[request.request_id]:raise ValueError('Reference/source request mismatch')
        registry.validate_request(request);validator.validate_request(request.to_dict())
        if request.pipeline_id=='DYSPLASIA':
            excluded.append(dict(request_id=request.request_id,reason='required_20x_primary_10x_context_unsupported',new_calls=0));continue
        clue=request.request_id.rsplit('_',1)[-1]
        if clue not in ('C02','C03','C04','C05'):raise ValueError('Unexpected morphology request')
        if request.context_views:raise ValueError('Paired experiment cannot remove required context')
        image=Path(request.primary_roi.image_path)
        if hash_file(image)!=request.primary_roi.image_sha256:raise ValueError('Image hash mismatch')
        with Image.open(image) as im:
            im.load()
            if tuple(im.size)!=request.primary_roi.pixel_dimensions:raise ValueError('Image size mismatch')
        source_assets.append(image)
        pairs.append((clue,task,request))
    pairs.sort(key=lambda x:x[0]);assert [x[0] for x in pairs]==['C02','C03','C04','C05']
    config=read_runtime_config(args.config);settings=config['reviewers']['pathoreasoner_r1']
    refgens={}
    for path in (args.reference/'reviewers/raw').glob('*/*/attempt_01/generation_request.json'):
        x=json.loads(path.read_text());refgens[path.parts[-4].rsplit('_',1)[-1]]=x;source_assets.append(path)
    first=refgens['C02'];model=Path(first['model_id']);upstream=Path(first['runner_script'])
    wrapper=REPO_ROOT/'scripts/dual_narrative_seed_runner.py'
    for clue,_,r in pairs:
        ref=refgens[clue]
        if (ref['model_id'],ref['runner_sha256'],ref['max_new_tokens'])!=(str(model),hash_file(upstream),first['max_new_tokens']):raise ValueError('Reference generation identities differ')
        if ref['image']!=r.primary_roi.image_path:raise ValueError('Reference image path mismatch')
    args.output.mkdir(parents=True)
    source_hashes={str(f):hash_file(f) for f in source_assets}
    print('Hashing fixed local model snapshot',flush=True)
    model_files=sorted(f for f in model.iterdir() if f.is_file())
    model_hashes={str(f):hash_file(f) for f in model_files}
    implementation=[Path(__file__),wrapper,upstream,Path('src/adenoma_agent/agentflow/stages/stage4_description/roi_retrieval_vlm/narrative.py')]
    implementation_hashes={str(f):hash_file(f) for f in implementation}
    summary=dict(schema_version=VERSION,case_id='141750_650611001',reference_run=str(args.reference),source_run=str(args.source),
        configuration=dict(model_id=str(model),upstream_runner=str(upstream),model_sha256=model_hashes,implementation_sha256=implementation_hashes,
            seed=args.seed,seed_control='python_numpy_torch_cpu_cuda_wrapper',max_new_tokens=first['max_new_tokens'],gpu=args.gpu,
            image_processing='unchanged upstream AutoProcessor and process_vision_info',
            system_prompt=COMMON_SYSTEM,vlm_attempts_per_branch=1,structuring_config=config['stage4_observation'],
            pair_order={'C02':['neutral','guided'],'C03':['guided','neutral'],'C04':['neutral','guided'],'C05':['guided','neutral']}),
        source_hashes=source_hashes,excluded_tasks=excluded,pairs=[],status='prepared',
        validation_boundaries=dict(automatic_comparison='validated extraction status only',manual_text_review='pending',
            independent_pathologist_review='unavailable',image_accuracy_validation='unavailable',
            population_accuracy='unavailable',probability_calibration='unavailable',stage1_3='not_run',conch='not_run',stage5='not_run',
            outputs_are_correlated=True,roi_selected_by_original_target=True,neutral_meaning='no_target_text_prompt_not_unbiased_roi_selection'))
    for clue,_,request in pairs:
        ps=prompts(request)
        pair=dict(clue_id=clue,target_features=list(request.target_features),request_id=request.request_id,
            image=dict(source_path=request.primary_roi.image_path,image_sha256=request.primary_roi.image_sha256,
                roi_id=request.primary_roi.roi_id,magnification=request.primary_roi.scale,
                level0_bbox=list(request.primary_roi.level0_bbox),pixel_dimensions=list(request.primary_roi.pixel_dimensions),
                source_patch_ids=list(request.primary_roi.source_patch_ids),origin='read_only_original_target_selected_roi'),branches={})
        for branch in ('neutral','guided'):
            directory=args.output/clue/branch;directory.mkdir(parents=True)
            save(directory/'effective_prompt.json',ps[branch])
            save(directory/'internal_request.json',request.to_dict())
            pair['branches'][branch]=dict(directory=str(directory.relative_to(args.output)),status='prepared')
        (args.output/'images').mkdir(exist_ok=True)
        shutil.copyfile(request.primary_roi.image_path,args.output/'images'/ (clue+'.png'))
        assert hash_file(args.output/'images'/(clue+'.png'))==request.primary_roi.image_sha256
        summary['pairs'].append(pair)
    save(args.output/'summary.json',summary)
    if args.prepare_only:return
    # Complete and save all eight independent image descriptions before any
    # extractor gets the original target. No branch can see its counterpart.
    for (clue,_,request),pair in zip(pairs,summary['pairs']):
        for branch in summary['configuration']['pair_order'][clue]:
            entry=pair['branches'][branch];directory=args.output/entry['directory']
            ps=json.loads((directory/'effective_prompt.json').read_text())
            env=dict(AGENTFLOW_DUAL_SEED=str(args.seed),AGENTFLOW_DUAL_UPSTREAM_RUNNER=str(upstream),
                     AGENTFLOW_DUAL_GENERATION_AUDIT=str((directory/'actual_generation.json').resolve()))
            backend=PathoReasonerR1ReviewerBackend(settings['python'],str(wrapper),model_id=str(model),cuda_visible_devices=args.gpu,
                timeout_seconds=settings['timeout_seconds'],max_new_tokens=first['max_new_tokens'],model_version=first['model_version'],env_overrides=env)
            backend.system_prompt=ps['system']
            entry.update(vlm_calls=1,vlm_retries=0,vlm_started_unix=time.time())
            print('VLM '+clue+' '+branch,flush=True)
            try:
                raw,_=backend._call(request,ps['user'],directory)
                entry.update(status='described',raw_text_sha256=hashlib.sha256(raw.encode()).hexdigest(),text_flags=text_flags(raw))
            except Exception as exc:entry.update(status='image_failed',error=str(exc),text_flags={})
            entry['vlm_finished_unix']=time.time();entry['vlm_wall_seconds']=entry['vlm_finished_unix']-entry['vlm_started_unix']
            save(directory/'branch_result.json',entry);save(args.output/'summary.json',summary)
    for (clue,_,request),pair in zip(pairs,summary['pairs']):
        for branch in ('neutral','guided'):
            entry=pair['branches'][branch];directory=args.output/entry['directory'];t=time.time()
            print('STRUCTURE '+clue+' '+branch,flush=True)
            if entry['status']=='described':
                client=build_structurer(config['stage4_observation'],REPO_ROOT)
                try:
                    raw=(directory/'model_output.txt').read_text()
                    obs=client.structure(raw,request,directory/'text_structuring')
                    validate_observation(request,obs);registry.validate_observation(request,obs);validator.validate_observation(obs.to_dict())
                    entry['status']='structured'
                except Exception as exc:entry.update(status='structure_failed',structure_error=str(exc))
            entry['structuring_wall_seconds']=time.time()-t;entry['structure']=validated_state(directory,request)
            if entry['structure'].get('citations'):
                entry['finding_references']=[dict(c,source_branch=branch,source_file=str(directory/'model_output.txt')) for c in entry['structure']['citations']]
            save(directory/'branch_result.json',entry);save(args.output/'summary.json',summary)
        category=classify_pair(pair['branches']['neutral']['structure'],pair['branches']['guided']['structure'])
        pair['automatic_comparison']=dict(category=category,label=CATEGORIES[category],image_correctness='unavailable')
        save(args.output/clue/'comparison.json',pair)
    assert all(hash_file(f)==sha for f,sha in source_hashes.items()),'Historical source changed'
    assert all(hash_file(f)==sha for f,sha in model_hashes.items()),'Model assets changed'
    assert all(hash_file(f)==sha for f,sha in implementation_hashes.items()),'Implementation changed during experiment'
    # Verify actual controls for every model call, independent of the intended configuration.
    audits=[json.loads((args.output/e['directory']/'actual_generation.json').read_text()) for p in summary['pairs'] for e in p['branches'].values()]
    assert len(audits)==8
    for audit in audits:
        assert audit['effective_torch_seed']==args.seed
        assert audit['model_name_or_path']==str(model)
        assert len(audit['image_grid_thw'])==1
        assert audit['generation_overrides']['max_new_tokens']==first['max_new_tokens']
    controls=['generation_config','generation_overrides','processor_class','image_processor_config','model_parameter_dtypes','model_parameter_devices']
    assert all(all(a[k]==audits[0][k] for k in controls) for a in audits),'Actual branch controls differ'
    summary.update(status='completed',source_unchanged=True,model_unchanged=True,actual_controls_verified=True,
        wall_seconds=time.time()-started,category_counts=dict(Counter(p['automatic_comparison']['category'] for p in summary['pairs'])),
        total_vlm_calls=8,total_vlm_retries=0,total_text_calls=sum(e['structure']['model_calls'] for p in summary['pairs'] for e in p['branches'].values()))
    save(args.output/'summary.json',summary);render(args.output,summary)
    print(json.dumps(dict(status=summary['status'],category_counts=summary['category_counts'],wall_seconds=summary['wall_seconds'])),flush=True)


if __name__=='__main__':main()
