#!/usr/bin/env python3
"""Engineering retest via production Stage 3/4/5 and final fusion on saved ranked sources."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from adenoma_agent.agentflow.contracts.domain import ROICandidate,ReviewerAction,PlanDecision
from adenoma_agent.agentflow.contracts.state import AgentState,TerminationState
from adenoma_agent.agentflow.contracts.neutral import MODE
from adenoma_agent.agentflow.runtime.factory import read_runtime_config,build_runtime,REPO_ROOT
from adenoma_agent.agentflow.stages.stage3_retrieval.cropper import ExistingImageROICropper
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.neutral import write,build_group
from adenoma_agent.agentflow.storage.ledger import EvidenceLedger


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--gpu',required=True)
    parser.add_argument('--local-only',action='store_true',help='No external Chief or fusion calls')
    parser.add_argument('--reuse-descriptions',type=Path,help='Reuse exact saved joint descriptions without any VLM call')
    args=parser.parse_args();args.output=args.output.resolve();args.source=args.source.resolve()
    args.output.mkdir(parents=True,exist_ok=False)
    hashes={}
    def read(path):
        data=path.read_bytes();hashes[str(path)]=hashlib.sha256(data).hexdigest();return json.loads(data)
    config=read_runtime_config(REPO_ROOT/'configs/agentflow/runtime_v2_probability_fusion.yaml')
    model=Path('/data1/yuexin/.cache/huggingface/hub/models--WenchuanZhang--Patho-R1-3B/snapshots/ed2bc27593a8e885cd0b2e20bfa42fa7a04924b4')
    config['reviewers']['pathoreasoner_r1'].update(model_id=str(model),cuda_visible_devices=args.gpu)
    # Build the normal runtime wiring. No Stage 2, WSI or CONCH invocation here:
    # exact saved ranks and crop provenance are explicitly reused below.
    runtime,cropper=build_runtime(config,case_id='141750_650611001',wsi_path='/mnt/zhengke_usb2/yuexin_data/Adenoma_yx/141750_650611001.svs')
    runtime.stage3.preparer.cropper=ExistingImageROICropper();runtime.stage3.preparer.output_dir=args.output
    runtime.stage4.output_dir=args.output;runtime.stage5.output_dir=args.output
    if args.local_only:runtime.stage5.target_assessor=None
    runtime.reviewer_backend.env_overrides['HF_HUB_OFFLINE']='1'
    runtime.reviewer_backend.env_overrides['LD_LIBRARY_PATH']=str(Path(runtime.reviewer_backend.python_executable).resolve().parents[1]/'lib/python3.10/site-packages/nvidia/nvjitlink/lib')
    candidates={r['roi_id']:ROICandidate(**r) for r in map(json.loads,(args.source/'roi/roi_candidates.jsonl').read_text().splitlines())}
    source_plan=args.source/'planning/plan_decisions.jsonl';hashes[str(source_plan)]=hashlib.sha256(source_plan.read_bytes()).hexdigest()
    plan_data=json.loads(source_plan.read_text().splitlines()[0]);audits=plan_data['priority_trace']['conch_focal_retrieval']
    statefile=args.source/'state/snapshots.jsonl';hashes[str(statefile)]=hashlib.sha256(statefile.read_bytes()).hexdigest()
    initial=json.loads(statefile.read_text().splitlines()[0])['state']
    state=AgentState.from_dict(initial);ledger=EvidenceLedger(state.case_id,args.output/'evidence/ledger.jsonl')
    state=replace(state,active_evidence_ids=(),ledger_snapshot_id=ledger.snapshot().snapshot_id,evidence_history=(),
        evidence_effects=(),assessment_results=(),review_history=(),chief_target_assessments=(),termination_state=TerminationState())
    old_result=read(args.source/'result.json');mil=old_result['dsmil_hypothesis_seed']['dsmil_prediction']
    model_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in model.iterdir() if p.is_file()}
    write(args.output/'model_identity.json',model_hashes)
    write(args.output/'boundary.json',dict(case_id=state.case_id,stage1='saved real fold0 probabilities; no new DSMIL',stage2='saved goals',
        stage3='saved real per-task CONCH ranks; crop identity/hash/coordinates/magnification/QC rechecked, no CONCH rerun',
        stage4='new native joint VLM per group',stage5='new independent target Chief, then separate final research fusion',
        excluded='Original CONCH ratio not rerun or imported; independent mandatory context capability remains unverified',
        validated_decision='unavailable; existing gates unchanged',medical_accuracy='not_evaluated'))
    groups=[];results=[]
    try:
        for action_data in plan_data['selected_actions']:
            aid=action_data['action_id']
            if aid not in audits:continue
            original=audits[aid];prepared=[]
            for rank in original['ranked_candidates']:
                roi=candidates[rank['roi_id']]
                prov=args.source/'reviewers/crops'/(state.case_id+'__'+roi.roi_id+'.provenance.json')
                value=read(prov);crop=value['crop'];image=prov.with_name(prov.name.replace('.provenance.json','.png'))
                digest=hashlib.sha256(image.read_bytes()).hexdigest();hashes[str(image)]=digest
                if (digest!=crop['image_sha256'] or value['roi_id']!=roi.roi_id or value['slide_id']!=roi.slide_id
                    or crop['level0_bbox']!=list(roi.level0_bbox) or crop['requested_magnification']!=roi.scale):raise ValueError('Historical ranked crop identity mismatch')
                prepared.append(replace(roi,image_path=str(image),image_sha256=digest,pixel_dimensions=tuple(crop['output_pixel_dimensions']),
                    mpp=sum(crop['output_mpp'])/2,metadata=dict(roi.metadata,image_hash_scope='image_content')))
            prepared=runtime.stage3._augment_image_qc(tuple(prepared))
            class SavedRanks:
                model_version=original['model_version']
                def rank_focal_presence(self,rows,*,clue):
                    if clue!=original['query']:raise ValueError('Saved retrieval query mismatch')
                    ids={r['roi_id'] for r in rows}
                    return [r for r in original['ranked_candidates'] if r['roi_id'] in ids]
            runtime.stage3.conch_client=SavedRanks()
            action=ReviewerAction(**action_data)
            trace=original['task_identity']
            plan=PlanDecision('NEUTRAL_'+aid,ledger.snapshot().snapshot_id,'invoke_reviewer',(),None,action,False,None,
                selected_actions=(action,),priority_trace=dict(selected_action_traces=[trace]))
            plan=runtime.stage3._rerank_focal_action(plan,None,prepared)
            write(args.output/'stage3'/ (aid+'.json'),dict(reuse='historical real ranking',selection=plan.to_dict()))
            batch=runtime.stage3.run(plan,case_id=state.case_id,round_id=state.round_id,candidates=prepared)
            if not batch.tasks:raise ValueError('No actual ranked group')
            group=build_group(batch.tasks[0]).to_dict();groups.append(group)
            write(args.output/'groups.json',groups)
            print('Joint observing '+aid+' with '+str(group['selected_count'])+' selected images',flush=True)
            if args.reuse_descriptions:
                from adenoma_agent.agentflow.contracts.stages import DescriptionBatch,DescriptionResult
                from adenoma_agent.agentflow.contracts.neutral import PatchGroup,NeutralDescription
                paths=list((args.reuse_descriptions/'neutral_descriptions'/batch.tasks[0].task_id).glob('*/description.json'))
                if len(paths)==1:
                    saved=read(paths[0]);saved_group=read(paths[0].parent/'patch_group.json')
                    if saved_group!=group:raise ValueError('Saved description group changed')
                    descriptions=DescriptionBatch((DescriptionResult(batch.tasks[0],patch_group=PatchGroup(group),neutral_description=NeutralDescription(saved),
                        artifacts=dict(artifact_dir=str(paths[0].parent.resolve()),model_calls=0)),))
                elif not paths:
                    failed=list((args.reuse_descriptions/'neutral_descriptions'/batch.tasks[0].task_id).glob('*/failure.json'))
                    if len(failed)!=1:raise ValueError('A single saved description or failure is required')
                    descriptions=DescriptionBatch((DescriptionResult(batch.tasks[0],patch_group=PatchGroup(group),failure=read(failed[0]),
                        artifacts=dict(artifact_dir=str(failed[0].parent.resolve()),model_calls=0)),))
                else:raise ValueError('Ambiguous saved descriptions')
            else:
                descriptions=runtime.stage4.run(batch)
            update=runtime.stage5.run(descriptions,state=state,ledger=ledger);state=update.state
            write(args.output/'state.json',state.to_dict())
            row=next(r for r in state.review_history if r['action_id']==aid);results.append(row)
            write(args.output/'progress.json',results)
            print(json.dumps(row,ensure_ascii=False),flush=True)
        final=dict(status='not_run',explanation_status='not_run',reason='local_only_no_external_transmission') if args.local_only else runtime.stage5_diagnosis.diagnose(case_id=state.case_id,plan=None,state=state,snapshot=ledger.snapshot(),output_dir=args.output,mil_probabilities=mil)
        write(args.output/'final_research_result.json',dict(fusion=final,validated_decision=dict(status='unavailable',reason='Original validated gates not satisfied')))
        summary=runtime._neutral_summary(state,final)
        summary.update(results=results,fusion=final,stage1_reused=True,stage2_reused=True,stage3_ranking_reused=True,
            real_joint_generation_count=0 if args.reuse_descriptions else sum(1 for r in results if 'description_id' in r),local_only=args.local_only,
            descriptions_reused_from=str(args.reuse_descriptions) if args.reuse_descriptions else None,medical_accuracy='not_evaluated')
    except BaseException as exc:
        summary=dict(status='blocked_or_failed',error=str(exc),results=results,groups=groups,medical_accuracy='not_evaluated')
        raise
    finally:
        summary['source_hashes']=hashes;summary['source_unchanged']=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
        summary['model_unchanged']=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in model_hashes.items())
        write(args.output/'summary.json',summary)
        write(args.output/'run_manifest.json',dict(schema_version='neutral_group_engineering_retest_v1',
            observation_mode=MODE,summary=summary,stage1='saved_probabilities',stage2='saved_goals',stage3='saved_ranking_revalidated',
            validated_decision_status='unavailable',medical_accuracy='not_evaluated'))
        write(args.output/'decision_trace.json',dict(tasks=results,source_chain_ids=[a['source_chain_id'] for a in state.chief_target_assessments],
            fusion_input_assessment_ids=summary.get('fusion_input_assessment_ids',[]),
            source_dependence_policy='correlated image hashes and targets, not independent likelihoods'))
        cropper.close()


if __name__=='__main__':main()
