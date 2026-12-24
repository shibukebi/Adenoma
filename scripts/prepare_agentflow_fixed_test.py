import json,csv,hashlib,math,re,shutil,subprocess
from pathlib import Path
import yaml
R=Path('/data1/yuexin/Adenoma'); O=R/'run/agentflow_fixed_test_20261210_v1'; O.mkdir(exist_ok=False)
def save(n,x): (O/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
S=R/'artifacts/baselines/fixed_split_11class_fold0_v1'; ids=(S/'test.csv').read_text().splitlines(); assert len(ids)==len(set(ids))==811
assert '141681_668128003' in (S/'val.csv').read_text().splitlines() and '141681_668128003' not in ids
assert '141750_650611001' in ids
m=json.loads((S/'split_manifest.json').read_text()); assert sha(S/'test.csv')==m['splits']['test']['sha256']
cp=Path(m['checkpoint']['path']); assert sha(cp)==m['checkpoint']['sha256']
pred=cp.parent/'predictions.csv'; evidence=next(e for e in m['evidence'] if e['path']==str(pred)); assert sha(pred)==evidence['sha256']
columns=['prob_ssl','prob_ssl_with_highgrade_dysplasia','prob_hp','prob_tsa','prob_tsa_with_highgrade_dysplasia','prob_usa','prob_ta','prob_ta_with_highgrade_dysplasia','prob_tva','prob_tva_with_highgrade_dysplasia','prob_ip']
# Projection at the file boundary: answer/truth columns are never materialized as a row dictionary.
rows={}
with pred.open() as f:
 reader=csv.reader(f); header=next(reader); selected=[header.index(k) for k in ['slide_id','fold','split']+columns]
 for raw in reader:
  sid,fold,split,*values=[raw[i] for i in selected]
  assert fold=='0' and split=='test' and sid not in rows
  p=list(map(float,values)); assert len(p)==11 and all(math.isfinite(v) and 0<=v<=1 for v in p) and abs(sum(p)-1)<=1e-6
  rows[sid]=dict(case_id=sid,probabilities=dict(zip(columns,p)))
assert set(rows)==set(ids)
shutil.copyfile(S/'test.csv',O/'test.csv'); shutil.copyfile(S/'split_manifest.json',O/'split_manifest.json')
save('stage1_inputs.json',dict(mode='Stage 1保存预测复用，Stage 2–5新执行',source=str(pred),source_sha256=sha(pred),checkpoint=m['checkpoint'],columns=columns,new_dsmil_forward_calls=0,items=[rows[i] for i in ids]))
b=next(x for x in json.loads((R/'run/observation_context_c05_20261209_v1/generation_request.json').read_text())['samples'] if x['experimental_variant']=='B')
prompt=R/'projects/agentflow/prompts/independent_patch_observer_site_v2.md'
if prompt.exists(): assert prompt.read_text()==b['system_prompt']
else: prompt.write_text(b['system_prompt'])
c=yaml.safe_load((R/'configs/agentflow/runtime_v2.yaml').read_text())
c['stage4_observation']['prompt']=str(prompt.relative_to(R))
c['stage4_observation']['observation_context']=dict(specimen_site='colorectal',downstream_task='colorectal_polyp_subtype_assessment',source=b['observation_context']['source'],visible_fields=['specimen_site'])
# Resource assignment remains pending actual driver/GPU checks; never consume occupied GPU0 by default.
c['reviewers']['pathoreasoner_r1']['cuda_visible_devices']='2'
c['assessment_backends']['conch_zero_shot_all_patches'].update(hierarchical_device='cpu',endpoint='http://127.0.0.1:18210/predict')
(O/'runtime.candidate.yaml').write_text(yaml.safe_dump(c,allow_unicode=True,sort_keys=False))
save('B_reference.json',dict(source='run/observation_context_c05_20261209_v1/generation_request.json',system=b['system_prompt'],context=b['observation_context'],status='exact historical system; runtime user rendering regression required'))
# Bounded development audit: maintained README + top-level run names; not a scan of historical image assets.
readme=(R/'projects/agentflow/README.md').read_text(); evidence_by={}
for n,line in enumerate(readme.splitlines(),1):
 for sid in re.findall(r'\b(?:\d{6}_\d{9}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})\b',line):
  if sid in ids: evidence_by.setdefault(sid,[]).append(dict(source='projects/agentflow/README.md',line=n,excerpt=line[:2000]))
for directory in (R/'run').iterdir():
 if not directory.is_dir():continue
 for sid in ids:
  if sid in directory.name: evidence_by.setdefault(sid,[]).append(dict(source=str(directory.relative_to(R)),kind='run_directory_name'))
# Conservatively flag every test ID mentioned in maintained development history; never claim exhaustive exposure reconstruction.
exposed=sorted(evidence_by)
save('development_exposure.json',dict(known_development_or_audit_exposed_ids=exposed,evidence=evidence_by,sensitivity_denominator=811-len(exposed),scope='README explicit slide IDs and top-level run directory names only; historical baseline predictions include all811 but are disclosed separately',exhaustive=False,remaining_unexposed_claim=False,identity_level='slide'))
save('protocol.json',dict(status='candidate_not_execution_frozen',denominator=811,order='original test.csv',batches=[10,40,761],primary='seven classes: MIL-only vs AgentFlow',secondary='independent eleven classes',unavailable_accuracy='incorrect output; denominator811',unavailable_macro_f1='true-class false negative; unavailable confusion column',fallback='legal deterministic MIL prediction scored as final',confidence_interval='paired slide bootstrap 10000 draws seed20261210; no patient independence claim',calibration='uncalibrated; no NLL/Brier/calibration curve planned',scoring_gate='only after all811 inference records sealed; truth read only by independent scorer',resume='sealed outcomes immutable; interrupted attempts retained; runtime/version mismatch requires new version; runner not yet implemented',retry='existing per-stage finite runtime budgets; no correctness-based retry',authorization='historical single-case grants do not cover batch fee; pending explicit scope and spending cap',gates=['811 preflight','matching regressions','real val loop with score_fusion and B','GPU/model identity','batch cost authorization'],formal_test_started=False))
save('resource_check.json',dict(nvidia_smi=subprocess.run(['nvidia-smi'],capture_output=True,text=True).stdout,driver_available=False,other_tasks='not independently visible from current execution environment; no process changed'))
save('status.json',dict(prepared='stage1 identity/probability audit and candidate B configuration',started=False,sealed=0,remaining=811,fused=0,mil_fallback=0,unavailable=0,blockers=['GPU driver inaccessible','batch text/fee authorization not found','real matching val loop pending','dedicated batch runner/scorer and freeze pending']))
# Snapshot only relevant small runtime assets; do not hash WSI, historical patch trees or unrelated projects.
paths=list((R/'src/adenoma_agent/agentflow').rglob('*.py'))+list((R/'projects/agentflow/prompts').glob('*.md'))+list((R/'docs/model/contracts/schemas').glob('*.json'))+[R/'scripts/agentflow_pathreasoner_single_runner.py',R/'configs/agentflow/dsmil_pretrained_10x_fold0.json']
save('candidate_source_manifest.json',{str(p.relative_to(R)):sha(p) for p in paths})
print(O); print('exposed',exposed,'sensitivity',811-len(exposed))
