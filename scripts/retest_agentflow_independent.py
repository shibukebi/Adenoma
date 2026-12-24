#!/usr/bin/env python3
"""Real independent-observation replay of the exact historical 20-patch comparison inputs."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
from adenoma_agent.agentflow.contracts.domain import ROICandidate,ReviewerAction
from adenoma_agent.agentflow.contracts.state import AgentState,TerminationState
from adenoma_agent.agentflow.contracts.stages import ObservationTask,DescriptionBatch
from adenoma_agent.agentflow.contracts.independent import MODE
from adenoma_agent.agentflow.runtime.factory import build_runtime,read_runtime_config,REPO_ROOT
from adenoma_agent.agentflow.storage.ledger import EvidenceLedger
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.neutral import write
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.independent import make_patch_set,describe_task
from adenoma_agent.agentflow.stages.stage5_evidence.independent_assessment import fusion_inputs


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--gpu',required=True)
    p.add_argument('--source',type=Path,default=Path('run/neutral_group_141750_20261209_local_v1'))
    p.add_argument('--planning-check',action='store_true');p.add_argument('--reuse-observations',type=Path);args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    original=Path('run/full_agent_141750_20261206_v1').resolve();source=args.source.resolve();hashes={}
    def read(path):
        data=path.read_bytes();hashes[str(path)]=hashlib.sha256(data).hexdigest();return json.loads(data)
    config=read_runtime_config(REPO_ROOT/'configs/agentflow/runtime_v2_probability_fusion.yaml')
    model=Path('/data1/yuexin/.cache/huggingface/hub/models--WenchuanZhang--Patho-R1-3B/snapshots/ed2bc27593a8e885cd0b2e20bfa42fa7a04924b4')
    config['reviewers']['pathoreasoner_r1'].update(model_id=str(model),cuda_visible_devices=args.gpu)
    write(out/'resolved_config.json',config)
    runtime,cropper=build_runtime(config,case_id='141750_650611001',wsi_path='/mnt/zhengke_usb2/yuexin_data/Adenoma_yx/141750_650611001.svs')
    runtime.stage4.output_dir=out;runtime.stage5.output_dir=out
    runtime.reviewer_backend.env_overrides.update(HF_HUB_OFFLINE='1',LD_LIBRARY_PATH='/data1/yuexin/.conda/envs/patho-r1/lib/python3.10/site-packages/nvidia/nvjitlink/lib')
    # Freeze the exact code/prompt/schema bytes used by this development run.
    snapshot={}
    paths=list(Path('src/adenoma_agent/agentflow').rglob('*.py'))+list(Path('projects/agentflow/prompts').glob('*.md'))+[
        Path('scripts/agentflow_patho_single_runner.py'),Path(__file__).resolve()]+list(Path('docs/model/contracts/schemas').glob('*independent*.json'))
    for path in paths:
        name=path.resolve().relative_to(REPO_ROOT);dest=out/'source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
        snapshot[str(name)]=hashlib.sha256(path.read_bytes()).hexdigest()
    write(out/'source_manifest.json',snapshot)
    raw_plan=original/'planning/plan_decisions.jsonl';hashes[str(raw_plan)]=hashlib.sha256(raw_plan.read_bytes()).hexdigest();plan=json.loads(raw_plan.read_text().splitlines()[0])
    audits=plan['priority_trace']['conch_focal_retrieval'];actions={a['action_id']:ReviewerAction(**a) for a in plan['selected_actions']}
    roi_file=original/'roi/roi_candidates.jsonl';hashes[str(roi_file)]=hashlib.sha256(roi_file.read_bytes()).hexdigest()
    candidates={r['roi_id']:ROICandidate(**r) for r in map(json.loads,roi_file.read_text().splitlines())}
    statefile=original/'state/snapshots.jsonl';hashes[str(statefile)]=hashlib.sha256(statefile.read_bytes()).hexdigest();first=json.loads(statefile.read_text().splitlines()[0])['state']
    state=AgentState.from_dict(first);ledger=EvidenceLedger(state.case_id,out/'evidence/ledger.jsonl')
    state=replace(state,active_evidence_ids=(),ledger_snapshot_id=ledger.snapshot().snapshot_id,evidence_history=(),evidence_effects=(),
        assessment_results=(),review_history=(),chief_target_assessments=(),termination_state=TerminationState())
    prior=read(original/'result.json');mil=prior['dsmil_hypothesis_seed']['dsmil_prediction']
    model_hashes={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in model.iterdir() if path.is_file()};write(out/'model_identity.json',model_hashes)
    write(out/'boundary.json',dict(case_id=state.case_id,stage1='Reused saved real fold0 MIL; no new DSMIL',
        stage2_3='Original goals and exact 20 historical images reused, including original mixed magnifications; NOT new scalar retrieval verification',
        stage4='20 new independent single-image generations; resident model per task, fresh messages and no prior sample outputs',
        classification='New independent DeepSeek fragment classifications, no targets or MIL',chief='New target assessment from allowed fragments only',
        final='Independent research probability fusion if eligible evidence, otherwise deterministic MIL fallback',
        data_authorization='User explicitly requested this experiment; same case/text destination covered by prior authorization, no images sent',
        source_contract='historical_comparison_replay',validated_decision='unavailable',medical_accuracy='not_evaluated'))
    results=[];summary={}
    try:
        for gp in sorted((source/'neutral_descriptions').glob('*/*/patch_group.json')):
            group=read(gp);aid=gp.parent.parent.name;trace=audits[aid]['task_identity'];images=[]
            for row in group['images']:
                image=Path(row['image_path']);actual=hashlib.sha256(image.read_bytes()).hexdigest();hashes[str(image)]=actual
                if actual!=row['image_sha256']:raise ValueError('Original comparison image hash changed')
                roi=candidates[row['patch_id']]
                if list(roi.level0_bbox)!=row['bbox'] or roi.scale!=row['magnification'] or roi.slide_id!=row['slide_id']:raise ValueError('Original image spatial/magnification binding changed')
                prov=read(image.with_name(image.stem+'.provenance.json'))
                if prov['crop']['image_sha256']!=actual:raise ValueError('Crop provenance hash mismatch')
                images.append(replace(roi,image_path=str(image),image_sha256=actual,pixel_dimensions=tuple(prov['crop']['output_pixel_dimensions']),
                    mpp=sum(prov['crop']['output_mpp'])/2,metadata=dict(roi.metadata,image_hash_scope='png_file_content')))
            action=replace(actions[aid],roi_id=images[0].roi_id,scale=images[0].scale)
            task=ObservationTask(aid,state.case_id,state.round_id,'llm_plan','INDEPENDENT_REPLAY_'+aid,ledger.snapshot().snapshot_id,action,images[0],
                selected_patches=tuple(images),provenance=dict(trace,observation_mode=MODE,historical_comparison_replay=True,retrieval_patch_count=5,
                    group_overlaps=group['overlaps']))
            patch_set=make_patch_set(task,images,historical_replay=True)
            print('Independent observations '+aid,flush=True)
            if args.reuse_observations:
                from adenoma_agent.agentflow.contracts.independent import IndependentPatchDescriptions
                from adenoma_agent.agentflow.contracts.stages import DescriptionResult
                saved=list((args.reuse_observations/'independent_observations'/aid).glob('*/descriptions.json'))
                if len(saved)!=1:raise ValueError('Expected one exact prior independent observation bundle')
                bundle=read(saved[0])
                if bundle['patch_set']!=patch_set:raise ValueError('Cannot reuse observations of a changed patch set')
                descriptions=DescriptionResult(task,neutral_description=IndependentPatchDescriptions(bundle),artifacts=dict(artifact_dir=str(saved[0].parent),
                    image_observation_calls=0,reused_observations=bundle['description_coverage']['described']))
            else:
                descriptions=describe_task(runtime.stage4,task,patch_set=patch_set)
            update=runtime.stage5.run(DescriptionBatch((descriptions,)),state=state,ledger=ledger);state=update.state
            row=state.review_history[-1];results.append(row);write(out/'progress.json',results);write(out/'state.json',state.to_dict())
            print(json.dumps(row,ensure_ascii=False),flush=True)
        if args.planning_check:
            inputs=list((original/'planning/round_000').glob('*/attempt_01/request.json'))
            payload=read(inputs[0])['input']
            planned=runtime.stage2_planner.plan(payload,case_id=state.case_id,output_dir=out/'scalar_planning_check')
            write(out/'upstream_validation.json',dict(stage2_real_new_call=planned.to_dict(),stage3='Offline tests only; no new CONCH query/ranking/crop in this replay'))
        final=runtime.stage5_diagnosis.diagnose(case_id=state.case_id,plan=None,state=state,snapshot=ledger.snapshot(),output_dir=out,mil_probabilities=mil)
        write(out/'final_research_result.json',dict(fusion=final,validated_decision=dict(status='unavailable',reason='Existing validated gates not satisfied')))
        summary=runtime._neutral_summary(state,final)
        summary.update(mode=MODE,results=results,final=final,stage2_3_comparison='historical inputs; new upstream tested separately',
            observations_reused_from=str(args.reuse_observations) if args.reuse_observations else None,actual_image_count=20,validated_decision='unavailable',medical_accuracy='not_evaluated')
    except BaseException as exc:
        summary.update(status='failed',error=str(exc),results=results);raise
    finally:
        summary['source_hashes']=hashes;summary['source_unchanged']=all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==h for path,h in hashes.items())
        summary['model_unchanged']=all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==h for path,h in model_hashes.items())
        write(out/'summary.json',summary);write(out/'run_manifest.json',dict(schema_version='independent_patch_engineering_run_v1',**summary))
        cropper.close()


if __name__=='__main__':main()
