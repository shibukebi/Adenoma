#!/usr/bin/env python3
"""Replay only the frozen B Chief input, without regenerating observations or classifications."""
import argparse,hashlib,json,time,shutil,html
from pathlib import Path
from adenoma_agent.agentflow.stages.stage2_planning.transport import DeepSeekAPIPlanningBackend
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.fragment_classification import json_call,validate_classification
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.independent import validate_description
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.narrative import PROMPT_DIR
from adenoma_agent.agentflow.stages.stage5_evidence.independent_assessment import schema,validate_mapping,bind,validate_bound,PROMPT_NAME
from adenoma_agent.agentflow.contracts.independent import ASSESSMENT_VERSION
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.neutral import fingerprint,write

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--relations-v2',action='store_true');args=p.parse_args()
 source=Path('run/observation_context_pathreasoner_r1_7b_lora_20261209_v1').resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
 old=next((source/'B').glob('stage5/independent_assessments/*/*'))
 payload=read(old/'target_assessment/input.json');patches=read(old/'patches.json');bundle=read(source/'B/descriptions.json');spec=payload['task']
 if not args.relations_v2:raise ValueError('Current Chief requires --relations-v2; historical v1 reproduction uses its preserved source snapshot')
 payload['schema_version']=ASSESSMENT_VERSION
 prompt=PROMPT_DIR/PROMPT_NAME;oldreq=read(old/'target_assessment/attempt_01/request.json')
 assert read(old/'target_assessment/schema.json')['properties']['schema_version']['const']=='independent_chief_target_assessment_v1'
 messages=[dict(role='system',content=prompt.read_text()+'\nJSON SCHEMA:\n'+json.dumps(schema())),dict(role='user',content=json.dumps(payload,ensure_ascii=False))]
 assert json.loads(oldreq['messages'][1]['content'])['task']==payload['task'] and oldreq['generation_config']['max_new_tokens']==8000
 assert json.loads(oldreq['messages'][1]['content'])['patches']==payload['patches']
 for patch in patches:
  validate_description(patch['description'],patch['image']);validate_classification(patch['classification'],patch['description'])
 assert len(patches)==5 and all(p['availability']=='classified' for p in patches)
 inputs=[old/'patches.json',source/'B/descriptions.json',old/'target_assessment/input.json',old/'target_assessment/schema.json',old/'target_assessment/attempt_01/request.json',prompt]
 inputs+=list((source/'B').rglob('classification.json'))
 inputs += [Path(row['raw_path']) for row in bundle['samples']]
 inputs += [Path('src/adenoma_agent/agentflow/stages/stage5_evidence/independent_assessment.py'),Path('src/adenoma_agent/agentflow/stages/stage4_description/roi_retrieval_vlm/independent.py')]
 hashes={str(p):sha(p) for p in inputs}
 history_hashes={str(p):sha(p) for p in (source/'B').rglob('*') if p.is_file()}
 frozen=out/'frozen_inputs';frozen.mkdir()
 write(frozen/'payload.json',payload);write(frozen/'patches.json',patches);write(frozen/'descriptions.json',bundle);write(frozen/'schema.json',schema());shutil.copyfile(prompt,frozen/prompt.name)
 write(out/'input_integrity_before.json',dict(files=hashes,historical_B_files=history_hashes,payload=fingerprint(payload),messages=fingerprint(messages),schema=fingerprint(schema()),formal=[dict(patch_id=p['image']['patch_id'],formal_sha256=p['description']['formal_sha256'],classification_id=p['classification']['classification_id'],classification_sha256=fingerprint(p['classification'])) for p in patches]))
 backend=DeepSeekAPIPlanningBackend(api_key_file='configs/agentflow/deepseek_api_key.txt',model='deepseek-flash',endpoint='https://api.deepseek.com/chat/completions',temperature=0,json_mode=True,thinking_type='disabled',reasoning_effort=None)
 started=time.monotonic();result=None;error=None
 try:
  value,provenance=json_call(backend,payload,PROMPT_NAME,schema(),out/'target_assessment',8000,max_attempts=2,validate=lambda v:validate_mapping(v,spec,patches))
  result=bind(value,spec,bundle['patch_set'],patches,provenance);validate_bound(result)
  assert not any(p.get('rejection') for t in result['consumption'] for p in t['patch_results'])
  write(out/'assessment.json',result)
 except Exception as exc:error=str(exc);write(out/'failure.json',dict(error=error))
 elapsed=time.monotonic()-started
 unchanged=all(sha(p)==h for p,h in hashes.items());history_unchanged=all(sha(p)==h for p,h in history_hashes.items())
 write(out/'input_integrity_audit.json',dict(input_unchanged=unchanged,historical_B_unchanged=history_unchanged,files_after={p:sha(p) for p in hashes},exact_original_task_and_patches=True,new_relation_contract=ASSESSMENT_VERSION,new_prompt=PROMPT_NAME,formal_description_count=5,successful_classification_count=5,source_checks_passed=True))
 def stats(directory):
  rows=[]
  for path in sorted(directory.glob('attempt_*/completion.json')):
   c=read(path);usage=c.get('usage') or {};reason=usage.get('completion_tokens_details',{}).get('reasoning_tokens','unavailable');total=usage.get('completion_tokens','unavailable')
   request=path.parent/'http_request.json';timing=path.parent/'http_timing.json';validation=path.parent/'validation.json'
   rows.append(dict(attempt=path.parent.name,finish_reason=c.get('finish_reason'),prompt_tokens=usage.get('prompt_tokens','unavailable'),completion_tokens=total,reasoning_tokens=reason,formal_tokens_by_difference=total-reason if isinstance(total,int) and isinstance(reason,int) else 'unavailable',formal_characters=len(c['raw_text']),reasoning_field_present=c.get('metadata',{}).get('reasoning_content_present',False),actual_request=read(request) if request.exists() else 'unavailable: historical HTTP body not captured',elapsed_seconds=read(timing)['elapsed_seconds'] if timing.exists() else 'unavailable',validation=read(validation) if validation.exists() else None))
  return rows
 oldstats=stats(old/'target_assessment');newstats=stats(out/'target_assessment')
 for row in newstats:
  body=row['actual_request']['body'];assert body['thinking']==dict(type='disabled') and 'reasoning_effort' not in body and body['max_tokens']==8000
  assert body['messages']==messages or row['attempt']!='attempt_01'
 summary=dict(status='validated' if result else 'failed',error=error,source=str(source),old_attempts=oldstats,new_attempts=newstats,elapsed_seconds=elapsed,input_unchanged=unchanged,historical_B_unchanged=history_unchanged,new_VLM_calls=0,new_classification_calls=0,new_planner_calls=0,new_retrieval_calls=0,new_crop_calls=0,new_fusion_calls=0,new_chief_calls=len(newstats),changed_settings=['new three-relation Chief prompt/schema/validation/consumption policy'],thinking='disabled (unchanged from prior B nonthinking retest)',max_new_tokens=8000,max_attempts=2,assessment=result['assessment'] if result else None,consumption=result['consumption'] if result else None,medical_image_accuracy='unavailable',old_valid_chief_conclusion='unavailable; both historical attempts length',response_consistent_with_disabled=all(not x['reasoning_field_present'] and x['reasoning_tokens'] in (0,'unavailable') for x in newstats))
 write(out/'summary.json',summary);write(out/'chief_call_comparison.json',dict(old=oldstats,new=newstats))
 page='<!doctype html><meta charset="utf-8"><title>B Chief thinking disabled</title><style>body{max-width:1200px;margin:30px auto;font-family:sans-serif}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>B组冻结输入 Chief 重测</h1><p>仅新Chief调用；无VLM/分类/检索/裁图/融合。完整输出不等于目标得到支持；图像准确性unavailable。</p>'
 for target in summary['assessment']['targets'] if summary['assessment'] else []:
  page+='<h2>'+html.escape(target['target_id']+' · '+target['relation'])+'</h2><pre>'+html.escape(json.dumps({k:v for k,v in target.items() if k!='patch_results'},ensure_ascii=False,indent=2))+'</pre>'
  for patch in target['patch_results']:page+='<h3>'+html.escape(patch['patch_id']+' · '+patch['relation'])+'</h3><pre>'+html.escape(json.dumps(patch,ensure_ascii=False,indent=2))+'</pre>'
 page+='<h2>调用、消费资格及验证</h2><pre>'+html.escape(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre>'
 (out/'comparison.html').write_text(page);print(json.dumps({k:v for k,v in summary.items() if k not in ['assessment','consumption','old_attempts','new_attempts']},ensure_ascii=False,indent=2))
 if not unchanged or not history_unchanged:raise RuntimeError('Frozen inputs changed')

if __name__=='__main__':main()
