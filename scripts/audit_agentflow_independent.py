#!/usr/bin/env python3
"""Source, isolation, classification and consumption audit; not medical accuracy."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
from adenoma_agent.agentflow.contracts.state import AgentState
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.independent import validate_bundle
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.fragment_classification import validate_classification
from adenoma_agent.agentflow.stages.stage5_evidence.independent_assessment import validate_bound,fusion_inputs,chief_payload
from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import read_prediction,validate_output
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.neutral import write


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);root=args.run;summary=json.loads((root/'summary.json').read_text())
    old=json.loads(Path('run/neutral_group_141750_20261209_local_v1/groups.json').read_text())
    expected={r['image_sha256'] for g in old for r in g['images']}
    actual=set();audits=[];coverage=0;failures=[];categories=Counter()
    observation_root=Path(summary['observations_reused_from']) if summary.get('observations_reused_from') else root
    for path in observation_root.glob('independent_observations/*/*/descriptions.json'):
        bundle=json.loads(path.read_text());validate_bundle(bundle)
        for sample in bundle['samples']:
            actual.add(sample['image']['image_sha256'])
            if sample['status']=='described':coverage+=1
            else:failures.append(dict(patch_id=sample['image']['patch_id'],error=sample.get('error')))
        for audit_file in path.parent.glob('sample_*/multimodal_audit.json'):
            a=json.loads(audit_file.read_text());assert a['sample_image_count']==1 and a['context_reuse'] is False
            assert a.get('vision_image_count',1)==1 and len(a.get('image_grid_thw',[[1,1,1]]))==1
            if a.get('status')=='verified':assert a['image_token_count']==a['expected_image_tokens'] and a['generate_calls']==1
            audits.append(a)
    assert actual==expected and len(actual)==20
    state=AgentState.from_dict(json.loads((root/'state.json').read_text()));accepted=[];limits=[];per_patch=[]
    for record in state.chief_target_assessments:
        validate_bound(record);good,bad=fusion_inputs(record);accepted+=good;limits+=bad
        for patch in record['patches']:
            if patch['availability']=='classified':
                validate_classification(patch['classification'],patch['description'])
                categories.update(f['category'] for f in patch['classification']['fragments'])
        per_patch.extend(dict(target_id=t['target_id'],**r) for t in record['consumption'] for r in t['patch_results'])
    # Verify persisted model input boundaries, rather than trusting prompt intent.
    classification_root=Path(summary['classification_source']) if summary.get('classification_source') else root
    for path in classification_root.glob('stage5/independent_assessments/*/*/classification/*/input.json'):
        value=json.loads(path.read_text());assert set(value)=={'schema_version','description_id','magnification','formal_text'}
    for path in classification_root.glob('stage5/independent_assessments/*/*/target_assessment/input.json'):
        value=json.loads(path.read_text());assert 'mil_probabilities' not in value
        for patch in value['patches']:
            assert 'raw_text' not in patch and 'formal_text' not in patch
            assert all(f['category'] in ('morphology_observation','quality_or_limitation') for f in patch['fragments'])
    final=json.loads((root/'final_research_result.json').read_text())['fusion']
    read_prediction(dict(output_policy='stage5_probability_fusion_v1',research_prediction=dict(status=final['status'],probabilities=final['probabilities'],final_label=final['final_label'])))
    payload=json.loads((root/'stage5_probability_fusion/input.json').read_text())
    if final['source']=='mil_only_fallback':assert final['probabilities']==payload['mil_probabilities']
    elif final['status']=='available':validate_output({k:final[k] for k in ('schema_version','probabilities','rationale','claims','limitations')},payload)
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==h for path,h in summary['source_hashes'].items())
    result=dict(status='structure_source_isolation_passed',actual_patch_count=20,image_generation_calls_this_run=summary['image_observation_call_count'],
        original_source_image_generations=sum(a.get('generate_calls',0) for a in audits),reused_observations=summary.get('reused_observation_count',0),
        independent_sample_count=len(audits),located_description_count=coverage,observation_failures=failures,
        classified_patch_count=summary['classified_patch_count'],classification_fragment_counts=dict(categories),
        eligible_target_assessment_count=len(accepted),limited_target_assessment_count=len(limits),patch_consumption=per_patch,
        final_label=final.get('final_label'),final_label_source=final['source'],final_probabilities_equal_MIL=final['probabilities']==payload['mil_probabilities'],
        stage2_3_boundary='20 historical comparison images, not a new scalar retrieval run',source_unchanged=True,
        validated_decision='unavailable',medical_accuracy='not_evaluated')
    write(args.output/'audit.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ('patch_consumption','observation_failures')},indent=2,ensure_ascii=False))


if __name__=='__main__':main()
