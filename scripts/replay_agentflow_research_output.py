import json,hashlib
from pathlib import Path
from dataclasses import replace
from adenoma_agent.agentflow.contracts.state import AgentState,TerminationState
from adenoma_agent.agentflow.stages.stage5_evidence.research import freeze_initial,prediction,POLICY
from adenoma_agent.agentflow.stages.stage5_evidence.engine import EvidenceEngine
from adenoma_agent.agentflow.storage.ledger import EvidenceLedger
import argparse
parser=argparse.ArgumentParser(description='Read-only research projection and fixed-rule recomputation; no models')
parser.add_argument('source', type=Path)
parser.add_argument('output', type=Path)
args=parser.parse_args()
src=args.source;out=args.output;out.mkdir(exist_ok=False)
files=[p for p in src.rglob('*') if p.is_file()]; hashes=lambda:{str(p.relative_to(src)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files};before=hashes()
states=[AgentState.from_dict(json.loads(l)['state']) for l in (src/'state/snapshots.jsonl').read_text().splitlines()]
initial=states[0]; frozen=freeze_initial(initial)
from adenoma_agent.agentflow.contracts.domain import EvidenceRecord, LedgerSnapshot
records=[]
for line in (src/'ledger/evidence.jsonl').read_text().splitlines():
    record=json.loads(line).get('record',{})
    if record.get('evidence_type') in ('reviewer_evidence','conch_compositional_ratio'):
        records.append(EvidenceRecord.from_dict(record))
snap=LedgerSnapshot(snapshot_id=states[-1].ledger_snapshot_id,case_id=initial.case_id,records=tuple(records))
# Recompute all accepted fixed-rule effects from source ledger with the real initial state.
engine=EvidenceEngine();updated=engine.update(initial,snap)
result=prediction(updated,frozen)
(out/'recomputed_state.json').write_text(json.dumps(updated.to_dict(),indent=2))
(out/'summary.json').write_text(json.dumps(dict(output_policy=POLICY,research_prediction=result,final_label=result['diagnosis'],final_label_status='research_single_pass',source_hashes=before,initial_state_id=initial.state_id,snapshot_id=snap.snapshot_id,ranking_policy_hash=engine.policy_fingerprint,source_unchanged=before==hashes(),limitations=['Historical Chief effects not injected: fixed-rule-only offline recomputation','No calibration; validated decision unavailable','Queue not evaluated','No GPU/model/WSI calls']),indent=2))
historical=states[-1]
historical_result=prediction(historical,frozen)
(out/'historical_effect_projection.json').write_text(json.dumps(dict(research_prediction=historical_result, final_label=historical_result['diagnosis'], source_state_id=historical.state_id, source_initial_state_id=initial.state_id, limitations=['Historical effects retained, not recomputed in this projection','Validated decision unavailable','Queue not evaluated','Reviewed tissue absence only']),indent=2))
print(json.dumps(dict(recomputed=result, historical=historical_result)))
assert before==hashes()
