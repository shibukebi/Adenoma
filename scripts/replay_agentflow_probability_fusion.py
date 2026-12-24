#!/usr/bin/env python3
"""Run real Stage 5 fusion on read-only historical observations in a new directory."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from adenoma_agent.agentflow.contracts.state import AgentState
from adenoma_agent.agentflow.storage.ledger import EvidenceLedger
from adenoma_agent.agentflow.stages.stage2_planning.transport import DeepSeekAPIPlanningBackend
from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import VERSION, fuse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--api-key-file', default='configs/agentflow/deepseek_api_key.txt')
    args = parser.parse_args()
    if args.output.exists(): parser.error('output must be a new directory')
    files = [args.source / f for f in ('state/latest.json', 'ledger/evidence.jsonl', 'dsmil/hypothesis_seed.json', 'chief/final_decision.json')]
    def hashes(): return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    before = hashes()
    raw = json.loads(files[0].read_text())
    state = AgentState.from_dict(raw.get('state', raw))
    ledger = EvidenceLedger(state.case_id, jsonl_path=files[1], replay=True)
    mil = json.loads(files[2].read_text())['dsmil_prediction']
    old = json.loads(files[3].read_text())
    args.output.mkdir(parents=True)
    backend = DeepSeekAPIPlanningBackend(api_key_file=args.api_key_file)
    result = fuse(SimpleNamespace(backend=backend, max_new_tokens=6000), case_id=state.case_id,
                  state=state, snapshot=ledger.snapshot(), output_dir=args.output, mil_probabilities=mil)
    prediction = {k: result.get(k) for k in ('status','final_label','probabilities','source','failure_reason')}
    final = dict(old, output_policy=VERSION, final_label=result['final_label'], final_diagnosis=result['final_label'],
                 morphology_hypothesis_id=None, final_label_status='research_probability_fusion' if result['status']=='available' else 'unavailable',
                 research_prediction=prediction, subtype_interpretation=result)
    final['morphology_result'] = dict(old.get('morphology_result') or {}, research_prediction=prediction,
                                    legacy_code_prediction=old.get('research_prediction') or (old.get('morphology_result') or {}).get('research_prediction'))
    def save(name, data):
        path = args.output / name; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    save('chief/final_decision.json', final)
    save('run_manifest.json', dict(output_policy=VERSION, case_id=state.case_id, final_label=result['final_label'],research_prediction=prediction,
                                  validation_kind='real_model_historical_evidence_replay', source=str(args.source)))
    save('chief/decision_trace.json', dict(fusion=result, research_prediction=prediction))
    from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import read_prediction
    assert read_prediction(final) == prediction
    assert before == hashes(), 'historical inputs changed'
    save('summary.json', dict(case_id=state.case_id, status=result['status'], mil_probabilities=mil,
        mil_top1=max(mil,key=mil.get), legacy_code_prediction=final['morphology_result']['legacy_code_prediction'],
        fusion=prediction, source_hashes=before, source_unchanged=True, real_model=True,
        limitations=['Historical Stage 1–4 observations reused; no new image inference.',
                     'Single case is not population performance or probability calibration validation.',
                     'Fixed validation split membership not verified.']))
    print(json.dumps(dict(status=result['status'], final_label=result['final_label'], output=str(args.output))))


if __name__ == '__main__': main()
