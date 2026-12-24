"""Explicit offline legacy proposals as scores; never writes the source run."""
import argparse
import hashlib
import json
from pathlib import Path
from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import SCORE_VERSION, normalize_scores, validate_score_output
from adenoma_agent.agentflow.stages.stage5_evidence.chief_assessment import strict_json
from adenoma_agent.agentflow.stages.stage5_evidence.global_argmax import prediction

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    source=args.source.resolve();out=args.output.resolve()
    if out==source or source in out.parents: raise ValueError('Use a separate replay directory')
    files=sorted(p for p in source.rglob('*') if p.is_file())
    hashes={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    payload=strict_json((source/'stage5_probability_fusion/input.json').read_text())
    out.mkdir(parents=True,exist_ok=False);rows=[]
    for path in sorted((source/'stage5_probability_fusion').glob('attempt_*/model_output.txt')):
        original=strict_json(path.read_text());converted=dict(original);converted['schema_version']=SCORE_VERSION;converted['class_scores']=converted.pop('probabilities')
        p,audit=normalize_scores(converted['class_scores']);errors=[]
        try:validate_score_output(converted,payload)
        except ValueError as exc:errors.append(str(exc))
        invalid_references=[]
        evidence={r['evidence_id'] for r in payload['evidence']};targets={r['assessment_id'] for r in payload.get('target_assessments',[])}
        for i,claim in enumerate(converted['claims']):
            for field,eligible in [('evidence_ids',evidence),('target_assessment_ids',targets)]:
                for reference in claim.get(field,[]):
                    if reference not in eligible:invalid_references.append(dict(claim_index=i,field=field,reference=reference))
        numerical_seven=prediction(dict(status='available',source=SCORE_VERSION,probabilities=p),payload['mil_probabilities'],source_snapshot=str(path))
        result=dict(status='available' if not errors else 'unavailable',source=SCORE_VERSION,probabilities=p if not errors else None)
        seven=prediction(result,payload['mil_probabilities'],source_snapshot=str(path))
        row=dict(conversion_source='legacy_proposal_as_scores',historical_contract_valid=False,source_path=str(path),original_proposal=original,**audit,normalized_probabilities=p,eleven_argmax=max(p,key=p.get),original_argmax=max(original['probabilities'],key=original['probabilities'].get),argmax_changed=max(p,key=p.get)!=max(original['probabilities'],key=original['probabilities'].get),evidence_validation_errors=errors,invalid_references=invalid_references,numerical_only_seven_class_distribution=numerical_seven['probabilities'],numerical_only_seven_argmax=numerical_seven['final_label'],research_prediction=seven)
        rows.append(row)
    after={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert hashes==after
    report=dict(source_unchanged=True,source_hashes=hashes,model_calls=0,new_prompt_live_validated=False,proposals=rows)
    (out/'replay.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    import html
    (out/'comparison.html').write_text('<meta charset="utf-8"><h1>离线新策略回放</h1><p>模型原始分数（legacy_proposal_as_scores）与代码归一化研究概率。normalized ≠ calibrated；未调用新prompt，未验证图像正确性。</p>'+''.join('<h2>'+html.escape(r['source_path'])+'</h2><h3>模型原始分数</h3><pre>'+html.escape(json.dumps(r['raw_class_scores'],ensure_ascii=False,indent=2))+'</pre><h3>代码归一化研究概率</h3><pre>'+html.escape(json.dumps(r['normalized_probabilities'],ensure_ascii=False,indent=2))+'</pre><p>引用校验：'+html.escape(str(r['evidence_validation_errors']))+'</p>' for r in rows))
    print(json.dumps([dict(sum=r['raw_score_sum'],label=r['eleven_argmax'],errors=r['evidence_validation_errors']) for r in rows],ensure_ascii=False))
if __name__=='__main__': main()
