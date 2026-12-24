"""Read-only explanation replay bound to each original request; no models or score changes."""
import argparse
import json, hashlib
from pathlib import Path
from adenoma_agent.agentflow.stages.stage5_evidence.deepseek import DeepSeekChiefValidator
parser=argparse.ArgumentParser()
parser.add_argument('source', type=Path)
parser.add_argument('output', type=Path)
args=parser.parse_args()
root, out=args.source, args.output
out.mkdir(exist_ok=False)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
files=[p for p in root.rglob('*') if p.is_file()]
hashes={str(p.relative_to(root)):sha(p) for p in files}
ledger={}
for line in (root/'ledger/evidence.jsonl').open():
 event=json.loads(line)
 record=event.get('record',{})
 if record.get('evidence_type') in ('reviewer_evidence','conch_compositional_ratio'):
  ledger[record['evidence_id']]=record
results=[]
for attempt in sorted((root/'stage5_chief').glob('explanation_attempt_*')):
 req=json.loads((attempt/'request.json').read_text()); payload=json.loads(req['messages'][1]['content'])
 raw=json.loads((attempt/'model_output.txt').read_text())
 rows={x['evidence_id']:x for x in payload['active_accepted_evidence']+payload['dysplasia_evidence']['accepted_assessment_results']}
 comparison=[]
 for i,c in enumerate(raw['claims']):
  for eid in c.get('evidence_ids',[]):
   row=rows.get(eid,{})
   assert not row or (ledger[eid]['status']==row['status'] and ledger[eid]['feature']==row['feature']), 'request differs from ledger'
   comparison.append(dict(ledger_record=ledger.get(eid), pointer='/claims/%s'%i,claim=c,evidence=row,aggregates=[a for a in payload['subtype_evidence']['accepted_assessment_results'] if eid in a.get('evidence_ids',[])]))
 report=DeepSeekChiefValidator().validate(raw,payload=payload)
 (out/(attempt.name+'.json')).write_text(json.dumps(dict(validation=report,comparison=comparison,input=payload),ensure_ascii=False,indent=2))
 results.append(dict(attempt=attempt.name,**report))
assert hashes=={str(p.relative_to(root)):sha(p) for p in files}
(out/'summary.json').write_text(json.dumps(dict(source=str(root),source_hashes=hashes,source_unchanged=True,results=results,binding='Each explanation uses its own persisted request, not latest state; no ranking recomputation or model invocation.'),ensure_ascii=False,indent=2))
print(json.dumps(results,ensure_ascii=False,indent=2))
