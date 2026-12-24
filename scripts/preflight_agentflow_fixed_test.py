import json,collections,os,sys
from pathlib import Path
R=Path('/data1/yuexin/Adenoma');sys.path.insert(0,str(R/'src'));O=R/'run/agentflow_fixed_test_20261210_v1';D=O/'preflight';D.mkdir(exist_ok=True)
ids=(O/'test.csv').read_text().splitlines(); index=collections.defaultdict(list)
base=R/'projects/conch_text_architecture/artifacts/conch_text_architecture_poc_v1/mucosa_backfill/mucosa_by_slide'
for p in base.glob('*/manifest.json'):
 try:
  m=json.loads(p.read_text())
  for w in m.get('input',{}).get('wsi_paths',[]):index[Path(w).stem].append(str(p.parent))
 except Exception:pass
try:
 from adenoma_agent.wsi import WSIReader
 import_error=None
except Exception as e:import_error=str(e)
for n,sid in enumerate(ids):
 dest=D/(sid+'.json')
 if dest.exists():continue
 ws=[Path('/mnt/zhengke_usb2/yuexin_data')/('Adenoma_'+ds)/(sid+ext) for ds,ext in [('hp','.isyntax'),('yx','.svs')]];ws=[p for p in ws if p.is_file()]
 row=dict(case_id=sid,ordinal=n+1,stage1='verified_saved_fold0',wsi_candidates=list(map(str,ws)),mucosa_dirs=index[sid],status='failed',truth_read=False)
 try:
  if len(ws)!=1:raise ValueError('missing or ambiguous WSI')
  if import_error:raise RuntimeError(import_error)
  reader=WSIReader(ws[0],allow_raster_fixture=False)
  try:
   row.update(wsi_open=True,dimensions=reader.dimensions,mpp=[reader.mpp_x,reader.mpp_y],base_magnification=reader.base_magnification,physical_source=reader.base_magnification_source)
   # Actual small region read, not existence-only.
   reader.read_region((0,0),0,(1,1))
  finally:reader.close()
  if not row['base_magnification'] or not all(row['mpp']):raise ValueError('physical metadata unavailable')
  if len(index[sid])!=1:raise ValueError('missing or ambiguous existing Mucosa provenance; no substitution')
  directory=Path(index[sid][0]); manifest=directory/'five_x_patch_manifest.jsonl'
  if not manifest.is_file():raise ValueError('candidate patch manifest missing')
  with manifest.open() as f:count=sum(1 for line in f if line.strip())
  row.update(candidate_count=count,candidate_manifest=str(manifest),status='local_asset_checks_passed' if count else 'failed')
 except Exception as e:row['error']=str(e)
 tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(row,ensure_ascii=False,indent=2));tmp.replace(dest)
rows=[json.loads((D/(i+'.json')).read_text()) for i in ids]
(O/'preflight_summary.json').write_text(json.dumps(dict(count=len(rows),counts=dict(collections.Counter(r['status'] for r in rows)),errors=dict(collections.Counter(r.get('error','') for r in rows)),model_runtime_validation='pending',all_cases_retained=True),ensure_ascii=False,indent=2))
print((O/'preflight_summary.json').read_text())
