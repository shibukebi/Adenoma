#!/usr/bin/env python3
"""Fixed-goal C05 scalar Planner choice and same-scale selection, never mixed replay."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS
from adenoma_agent.agentflow.runtime.factory import build_runtime,read_runtime_config,REPO_ROOT
from adenoma_agent.agentflow.contracts.domain import ROICandidate,ReviewerAction,PlanDecision
from adenoma_agent.agentflow.contracts.stages import DescriptionBatch
from adenoma_agent.agentflow.contracts.state import AgentState,TerminationState
from adenoma_agent.agentflow.contracts.independent import MODE
from adenoma_agent.agentflow.storage.ledger import EvidenceLedger
from adenoma_agent.agentflow.stages.stage2_planning import PlanningAgent
from adenoma_agent.agentflow.stages.stage3_retrieval.cropper import ExistingImageROICropper
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.independent import describe_task,make_patch_set,validate_description
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.neutral import write,fingerprint


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--gpu',required=True);args=p.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False);source=Path('run/full_agent_141750_20261206_v1').resolve();hashes={}
    def read(path):
        data=path.read_bytes();hashes[str(path)]=hashlib.sha256(data).hexdigest();return json.loads(data)
    planfile=source/'planning/plan_decisions.jsonl';hashes[str(planfile)]=hashlib.sha256(planfile.read_bytes()).hexdigest()
    saved=json.loads(planfile.read_text().splitlines()[0]);aid=next(k for k in saved['priority_trace']['conch_focal_retrieval'] if k.endswith('_C05'))
    old=saved['priority_trace']['conch_focal_retrieval'][aid];fixed=old['task_identity']
    target={k:fixed[v] for k,v in [('clue_id','stage2_clue_id'),('feature_name','stage2_feature_name'),('morphological_definition','stage2_morphological_definition'),('retrieval_description','stage2_retrieval_description')]}
    config=read_runtime_config('configs/agentflow/runtime_v2_probability_fusion.yaml')
    config['reviewers']['pathoreasoner_r1'].update(model_id='/data1/yuexin/.cache/huggingface/hub/models--WenchuanZhang--Patho-R1-3B/snapshots/ed2bc27593a8e885cd0b2e20bfa42fa7a04924b4',cuda_visible_devices=args.gpu)
    runtime,cropper=build_runtime(config,case_id='141750_650611001',wsi_path='/mnt/zhengke_usb2/yuexin_data/Adenoma_yx/141750_650611001.svs')
    runtime.stage4.output_dir=out;runtime.stage5.output_dir=out;runtime.stage3.preparer.cropper=ExistingImageROICropper()
    runtime.reviewer_backend.env_overrides.update(HF_HUB_OFFLINE='1',LD_LIBRARY_PATH='/data1/yuexin/.conda/envs/patho-r1/lib/python3.10/site-packages/nvidia/nvjitlink/lib')
    write(out/'original_target.json',target)
    prompt=Path(config['planner']['prompt']).read_text()+ '\nFIXED-GOAL ENGINEERING REPLAY CONTRACT:\n'+json.dumps(target,ensure_ascii=False)+'''\nThe user requires executing the SAME C05 morphology goal at exactly one primary magnification. Preserve the four fields above VERBATIM in clue C05. Choose magnification yourself as a numeric scalar from 5 or 10 (the original available low-power retrieval magnifications for this goal); do not return both. Preserve necessary anatomical requirements; record unavailable conditions, never assume adequate. The C05 assessment_spec must be FOCAL_PRESENCE with target_components ["monotonous_tubular_architecture"]. Generate the normal complete plan, including other clues and the required dysplasia object, but only C05 will execute. Do not use probabilities, scores, labels or truth to choose its magnification.'''
    pp=out/'fixed_goal_scalar_prompt.txt';pp.write_text(prompt)
    planner=PlanningAgent(runtime.stage2_planner.backend,prompt_path=pp,max_attempts=2,max_new_tokens=12000,
        magnification_contract='single_value_v2',require_dysplasia_assessment=True,require_standard_dysplasia_profile=True)
    requests=list((source/'planning/round_000').glob('*/attempt_01/request.json'));payload=read(requests[0])['input']
    result=planner.plan(payload,case_id='141750_650611001',output_dir=out)
    if result.status!='ready_for_retrieval':raise ValueError('Planner did not produce a valid scalar plan; no retrieval was executed')
    clue=next(c for c in result.parsed_plan['morphology_clues'] if c['clue_id']=='C05')
    if any(clue[k]!=v for k,v in target.items()):raise ValueError('Planner changed the fixed C05 goal; no observation was executed')
    scale=clue['observation_requirements']['magnification']
    if type(scale) not in (int,float) or scale not in (5,10):raise ValueError('Invalid scalar magnification')
    write(out/'planner_choice.json',dict(source='new_real_Planner_call',magnification=scale,clue=clue,attempts=result.attempts))
    print('Planner chose C05 magnification='+str(scale),flush=True)
    roi_file=source/'roi/roi_candidates.jsonl';hashes[str(roi_file)]=hashlib.sha256(roi_file.read_bytes()).hexdigest()
    by_id={r['roi_id']:ROICandidate(**r) for r in map(json.loads,roi_file.read_text().splitlines())};candidates=[]
    for ranked in old['ranked_candidates']:
        roi=by_id[ranked['roi_id']]
        if roi.scale!=scale:continue
        path=source/'reviewers/crops'/('141750_650611001__'+roi.roi_id+'.png');prov=read(path.with_name(path.stem+'.provenance.json'))
        actual=hashlib.sha256(path.read_bytes()).hexdigest();hashes[str(path)]=actual
        if actual!=prov['crop']['image_sha256'] or prov['crop']['requested_magnification']!=scale or prov['crop']['level0_bbox']!=list(roi.level0_bbox):raise ValueError('Saved crop provenance mismatch')
        candidates.append(replace(roi,image_path=str(path),image_sha256=actual,pixel_dimensions=tuple(prov['crop']['output_pixel_dimensions']),mpp=sum(prov['crop']['output_mpp'])/2,
            metadata=dict(roi.metadata,image_hash_scope='png_file_content')))
    candidates=runtime.stage3._augment_image_qc(tuple(candidates))
    class ExactSavedCosines:
        model_version=old['model_version']
        def rank_focal_presence(self,rows,*,clue):
            if clue!=old['query']:raise ValueError('Cannot reuse cosine scores for a different query')
            ids={r['roi_id'] for r in rows};return [r for r in old['ranked_candidates'] if r['roi_id'] in ids]
    runtime.stage3.conch_client=ExactSavedCosines()
    action=ReviewerAction('C05_SCALAR_'+result.invocation_id,'Q_C05','MorphologyReviewer','free_morphology_observation',candidates[0].roi_id,scale,
        ('monotonous_tubular_architecture',),'Observe original C05 morphology',0,{})
    trace=dict(fixed,action_id=action.action_id,requested_scales=[scale],observation_mode=MODE,
        observation_requirements=clue['observation_requirements'],context_requirements=[])
    plan=PlanDecision('C05_SINGLE_'+result.invocation_id,'ledger_v000000','invoke_reviewer',(),None,action,False,None,selected_actions=(action,),
        priority_trace=dict(selected_action_traces=[trace]))
    plan=runtime.stage3._rerank_focal_action(plan,result,candidates)
    audit=plan.priority_trace['conch_focal_retrieval'][action.action_id]
    audit.update(cache_reuse=True,model_call_attempted=False,score_provenance='Saved real CONCH raw cosine scores, exact same query/images; filtered AFTER new Planner scalar choice',actual_new_conch_model_calls=0)
    write(out/'retrieval_selection.json',audit)
    if plan.stop:raise ValueError('No eligible same-scale candidates')
    batch=runtime.stage3.run(plan,case_id='141750_650611001',round_id=0,candidates=candidates);task=batch.tasks[0]
    patch_set=make_patch_set(task)
    assert {r['magnification'] for r in patch_set['images']}=={scale} and not task.context_views
    write(out/'selected_images.json',patch_set)
    # Reuse only exact, successful ONE-image observations with identical generation
    # model/prompt/settings; never reuse the old 10x image for a 5x selection.
    runtime.stage4.independent_cache={}
    saved_descriptions=[]
    for path in Path('run/independent_patch_141750_20261209_v1/independent_observations').glob('*/*/descriptions.json'):
        bundle=read(path);saved_descriptions.extend(s for s in bundle['samples'] if s['status']=='described')
    for image in patch_set['images']:
        old_sample=next((s for s in saved_descriptions if s['image']['patch_id']==image['patch_id'] and s['image']['image_sha256']==image['image_sha256']),None)
        if old_sample:
            d=old_sample['description'];validate_description(d,image)
            audit=read(Path(old_sample['raw_path']).parent/'multimodal_audit.json')
            if audit.get('runner_sha256')!=hashlib.sha256(Path(runtime.reviewer_backend.runner_script).read_bytes()).hexdigest():continue
            if audit.get('generation_kwargs')!=dict(do_sample=False,max_new_tokens=runtime.reviewer_backend.max_new_tokens):continue
            if fingerprint(audit['processor'])!=d['provenance']['preprocessing_hash']:continue
            if d['provenance']['model_id']!=runtime.reviewer_backend.model_id or d['provenance']['prompt_hash']!=fingerprint([runtime.reviewer_backend.system_prompt,image['magnification']]):continue
            key=fingerprint(dict(image={k:v for k,v in image.items() if k!='label'},backend=runtime.reviewer_backend.independent_generation_fingerprint,
                scope=str(out),policy='independent_fragment_source_v1'))
            runtime.stage4.independent_cache[key]=dict(description=d,raw_path=old_sample['raw_path'])
    rawstate=source/'state/snapshots.jsonl';hashes[str(rawstate)]=hashlib.sha256(rawstate.read_bytes()).hexdigest()
    state=AgentState.from_dict(json.loads(rawstate.read_text().splitlines()[0])['state']);ledger=EvidenceLedger(state.case_id,out/'evidence/ledger.jsonl')
    state=replace(state,ledger_snapshot_id=ledger.snapshot().snapshot_id,active_evidence_ids=(),evidence_history=(),evidence_effects=(),assessment_results=(),review_history=(),chief_target_assessments=(),termination_state=TerminationState())
    description=describe_task(runtime.stage4,task);update=runtime.stage5.run(DescriptionBatch((description,)),state=state,ledger=ledger);state=update.state
    write(out/'state.json',state.to_dict())
    mil=read(source/'result.json')['dsmil_hypothesis_seed']['dsmil_prediction']
    final=runtime.stage5_diagnosis.diagnose(case_id=state.case_id,plan=plan,state=state,snapshot=ledger.snapshot(),output_dir=out,mil_probabilities=mil)
    write(out/'final_research_result.json',dict(fusion=final,validated_decision=dict(status='unavailable')))
    summary=runtime._neutral_summary(state,final)
    summary.update(goal='original C05 monotonous_tubular_architecture',primary_magnification=scale,actual_image_magnifications=[r['magnification'] for r in patch_set['images']],
        actual_new_conch_model_calls=0,conch_scores='reused exact-query real cosines; new single-scale selection',final=final,source_hashes=hashes,
        source_unchanged=all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==h for path,h in hashes.items()),medical_accuracy='not_evaluated')
    write(out/'summary.json',summary);write(out/'run_manifest.json',summary);cropper.close();print(json.dumps(summary,ensure_ascii=False,default=str),flush=True)


if __name__=='__main__':main()
