"""Decision-only replay of saved fusion; no observations or models."""
import argparse
import hashlib
import json
from pathlib import Path
from adenoma_agent.agentflow.stages.stage5_evidence.global_argmax import prediction, CONTRACT, FINGERPRINT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    src=args.source.resolve(); out=args.output.resolve()
    if src==out or src in out.parents:
        raise ValueError('Replay must use a separate new directory')
    files=[p for p in src.rglob('*') if p.is_file()]
    def hashes():
        return {str(p.relative_to(src)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    before=hashes()
    fusion=json.loads((src/'stage5_probability_fusion/result.json').read_text())
    payload=json.loads((src/'stage5_probability_fusion/input.json').read_text())
    state=json.loads((src/'state.json').read_text())
    p=prediction(fusion,payload['mil_probabilities'],source_snapshot=dict(source_directory=str(src),source_hashes=before),
        candidates=state.get('candidate_hypothesis_ids',[]),execution_status='completed_with_limitations',
        limitations=['Decision strategy replay only; no new visual observations',
                      'Historical execution and evidence retained; no claim of evidence sufficiency'])
    out.mkdir(parents=True,exist_ok=False)
    result=dict(research_prediction=p,final_label=p['morphology_label'],
        historical_fusion_label=fusion.get('final_label'),
        old_two_condition_eligibility='unavailable: calibration unavailable; strict policy not rerun',
        validated_decision=dict(status='not_evaluated',final_label=None),
        new_policy_eligible=p['status']=='available',policy_contract=CONTRACT,policy_fingerprint=FINGERPRINT,
        model_calls=0,new_visual_observations=0,source_unchanged=before==hashes(),source_hashes=before)
    (out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    assert before==hashes()
    print(json.dumps(dict(label=p['morphology_label'],scores=p['scores'],source=p['source'],source_unchanged=True)))

if __name__=='__main__':main()
