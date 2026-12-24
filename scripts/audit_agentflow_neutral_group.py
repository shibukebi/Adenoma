#!/usr/bin/env python3
"""Read-only source and consumption audit of a joint-observation engineering run."""
import argparse
import hashlib
import json
from pathlib import Path
from adenoma_agent.agentflow.contracts.state import AgentState
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.neutral import validate_description,write
from adenoma_agent.agentflow.stages.stage5_evidence.target_assessment import validate_bound,fusion_inputs
from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import validate_output,read_prediction


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('local',type=Path);parser.add_argument('chief',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--final-runner',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    groups=json.loads((args.local/'groups.json').read_text());records=[];hashes={}
    for group in groups:
        directories=list((args.local/'neutral_descriptions').glob('*/*/patch_group.json'))
        path=next(p.parent for p in directories if json.loads(p.read_text())['group_id']==group['group_id'])
        request=json.loads((path/'generation_request.json').read_text());audit=json.loads((path/'multimodal_audit.json').read_text())
        expected=[r['image_sha256'] for r in group['images']]
        assert audit['status']=='verified' and audit['generate_calls']==1
        assert audit['image_sha256']==expected and len(audit['image_grid_thw'])==len(expected)==audit['placeholder_count']==audit['vision_image_count']
        assert audit['image_token_count']==audit['expected_image_tokens']
        trace=json.loads((args.local/'stage3'/ (path.parent.name+'.json')).read_text())['selection']['priority_trace']['selected_action_traces'][0]
        text=audit['rendered_prompt']
        for key in ('stage2_morphological_definition','stage2_retrieval_description','stage2_feature_name'):
            assert not trace.get(key) or trace[key] not in text
        for feature in trace.get('source_target_features',[]):assert feature not in text
        assert all(r['image_path'] not in text and Path(r['image_path']).name not in text for r in group['images'])
        if (path/'description.json').exists():
            d=json.loads((path/'description.json').read_text());validate_description(d,group)
            coverage=d['coverage']
        else:
            d=None;coverage=[]
            assert (path/'model_output.txt').is_file() and (path/'failure.json').is_file()
        records.append(dict(group_id=group['group_id'],selected_count=group['selected_count'],native_image_count=audit['vision_image_count'],
            generate_calls=audit['generate_calls'],coverage=coverage,description_id=d['description_id'] if d else None,
            failure=json.loads((path/'failure.json').read_text()) if (path/'failure.json').exists() else None,
            actual_multimodal_audit=str(path/'multimodal_audit.json')))
    state=AgentState.from_dict(json.loads((args.chief/'state.json').read_text()))
    accepted,limits=fusion_inputs(state)
    for p in (args.chief/'stage5/target_assessments').glob('*/*/input.json'):
        value=json.loads(p.read_text());assert 'raw_text' not in value['description'] and 'mil_probabilities' not in value
        assert 'retrieval' not in value['group']
    final=json.loads((args.chief/'final_research_result.json').read_text())['fusion']
    payload=json.loads((args.chief/'stage5_probability_fusion/input.json').read_text())
    answer={k:final[k] for k in ('schema_version','probabilities','rationale','claims','limitations')}
    validate_output(answer,payload)
    read_prediction(dict(output_policy='stage5_probability_fusion_v1',research_prediction=dict(status=final['status'],
        probabilities=final['probabilities'],final_label=final['final_label'])))
    assert final['input_target_assessment_ids']==[a['assessment_id'] for a in accepted]
    if not accepted and not payload['evidence']:assert final['probabilities']==payload['mil_probabilities']
    final_runner=json.loads((args.final_runner/'multimodal_audit.json').read_text())
    assert final_runner['status']=='verified' and final_runner['generate_calls']==1 and final_runner['vision_image_count']==5
    assert final_runner['runner_sha256']==hashlib.sha256(Path('scripts/agentflow_patho_group_runner.py').read_bytes()).hexdigest()
    source_check={}
    for run in (args.local,args.chief):
        summary=json.loads((run/'summary.json').read_text())
        for path,h in summary['source_hashes'].items():
            if path not in source_check:source_check[path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    assert all(source_check.values())
    result=dict(status='passed_structure_source_and_native_transport',groups=records,selected_image_count=sum(g['selected_count'] for g in groups),
        unique_selected_image_count=len({r['image_sha256'] for g in groups for r in g['images'] if r['role']=='selected_field'}),
        localized_selected_image_count=sum(c['covered'] for r in records for c in r['coverage'] if c['label'].startswith('P')),
        main_joint_calls=len(groups),additional_final_runner_verification_calls=1,chief_target_assessment_count=len(state.chief_target_assessments),
        eligible_fusion_assessments=len(accepted),limited_fusion_assessments=len(limits),final_fusion_status=final['explanation_status'],
        final_label=final['final_label'],final_probabilities_equal_saved_MIL=final['probabilities']==payload['mil_probabilities'],
        source_unchanged=True,checked_source_count=len(source_check),context_capability='not_verified',
        validated_decision='unavailable',medical_accuracy='not_evaluated')
    write(args.output/'audit.json',result)
    write(args.output/'run_manifest.json',dict(schema_version='neutral_group_engineering_audit_v1',**result))
    write(args.output/'decision_trace.json',dict(tasks=state.review_history,
        source_chain_ids=[a['source_chain_id'] for a in state.chief_target_assessments],final_fusion_assessment_ids=final['input_target_assessment_ids'],
        limited_assessment_ids=final['limited_target_assessment_ids']))
    print(json.dumps({k:v for k,v in result.items() if k!='groups'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
