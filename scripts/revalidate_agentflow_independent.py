#!/usr/bin/env python3
"""Explicit OFFLINE policy revalidation; original model outputs remain untouched."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS
from adenoma_agent.agentflow.contracts.state import AgentState
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.neutral import fingerprint,write
from adenoma_agent.agentflow.stages.stage5_evidence.independent_assessment import bind,validate_bound
from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import fuse
from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);old_summary=json.loads((args.source/'summary.json').read_text())
    state_path=args.source/'state.json';state=AgentState.from_dict(json.loads(state_path.read_text()));records=[];mapping={}
    for original in state.chief_target_assessments:
        assert original['assessment_id']=='IPTA_'+fingerprint({k:v for k,v in original.items() if k!='assessment_id'})
        candidates=list((args.source/'stage5/independent_assessments').glob('*/*/target_assessment/assessment.json'))
        saved=next(json.loads(p.read_text()) for p in candidates if json.loads(p.read_text())['assessment_id']==original['assessment_id'])
        assert saved==original
        current=bind(original['assessment'],original['task'],original['patch_set'],original['patches'],original['provenance']);validate_bound(current)
        mapping[original['assessment_id']]=current['assessment_id'];records.append(current)
        write(args.output/'revalidated_assessments'/(current['assessment_id']+'.json'),dict(source_assessment_id=original['assessment_id'],current=current))
    history=[]
    for row in state.review_history:
        row=dict(row)
        if row.get('target_assessment_id') in mapping:row['target_assessment_id']=mapping[row['target_assessment_id']]
        history.append(row)
    state=replace(state,chief_target_assessments=tuple(records),review_history=tuple(history));write(args.output/'state.json',state.to_dict())
    source_input=args.source/'stage5_probability_fusion/input.json';mil=json.loads(source_input.read_text())['mil_probabilities']
    class NoModel:
        calls=0
        def generate(self,*a,**k):
            self.calls+=1
            raise AssertionError('Offline MIL fallback recheck must not call a model')
    backend=NoModel()
    final=fuse(NS(backend=backend,max_new_tokens=100),case_id=state.case_id,state=state,snapshot=NS(records=()),output_dir=args.output,mil_probabilities=mil)
    assert backend.calls==0
    assert final['source']=='mil_only_fallback' and final['probabilities']==mil
    write(args.output/'final_research_result.json',dict(fusion=final,validated_decision=dict(status='unavailable',reason='Existing validated gates not satisfied')))
    summary=AgentFlowV2Orchestrator._neutral_summary(state,final)
    hashes=dict(old_summary['source_hashes']);hashes[str(state_path)]=hashlib.sha256(state_path.read_bytes()).hexdigest();hashes[str(source_input)]=hashlib.sha256(source_input.read_bytes()).hexdigest()
    summary.update(mode='independent_patch_classified_chief_v1',classification_source=str(args.source),observations_reused_from=old_summary['observations_reused_from'],
        final=final,new_model_calls=0,kind='explicit_offline_consumption_policy_revalidation',source_hashes=hashes,
        source_unchanged=all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==h for path,h in hashes.items()),
        source_model_call_counts=dict(image_observations=20,classifications=old_summary['classification_call_count'],chief=old_summary['chief_target_call_count']),
        medical_accuracy='not_evaluated',validated_decision='unavailable')
    # The history preserves original source call accounting; this directory
    # contains no new observation, classification, Chief or fusion model call.
    summary['image_observation_call_count']=0
    write(args.output/'summary.json',summary);write(args.output/'run_manifest.json',dict(schema_version='independent_policy_recheck_v1',**summary))
    write(args.output/'policy_lineage.json',dict(source=str(args.source),assessment_id_mapping=mapping,new_model_calls=0,meaning='Explicit code policy revalidation, not new model conclusions'))


if __name__=='__main__':main()
