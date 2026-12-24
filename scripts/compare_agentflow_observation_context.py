#!/usr/bin/env python3
"""New A/B/C one-image generations on five fixed C05 images; no clinical accuracy claim."""
import argparse
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
from adenoma_agent.agentflow.contracts.observation_context import configured_context,user_text
from adenoma_agent.agentflow.contracts.stages import ObservationTask,DescriptionResult,DescriptionBatch
from adenoma_agent.agentflow.contracts.domain import ROICandidate,ReviewerAction
from adenoma_agent.agentflow.contracts.state import AgentState,TerminationState
from adenoma_agent.agentflow.contracts.independent import MODE,IndependentPatchDescriptions,BUNDLE_VERSION
from adenoma_agent.agentflow.runtime.factory import build_runtime,read_runtime_config,REPO_ROOT
from adenoma_agent.agentflow.storage.ledger import EvidenceLedger
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.neutral import fingerprint,write
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.independent import make_patch_set,bind_description
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.narrative import PROMPT_DIR
from adenoma_agent.utils import run_command


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--gpu',required=True);p.add_argument('--shared-gpu',action='store_true');p.add_argument('--local-only',action='store_true');p.add_argument('--consume-existing',action='store_true');args=p.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=args.consume_existing);source=Path('run/c05_single_scale_141750_20261209_v1')
    hashes={}
    def read(path):
        data=path.read_bytes();hashes[str(path)]=hashlib.sha256(data).hexdigest();return json.loads(data)
    selection=read(source/'selected_images.json');goal=read(source/'original_target.json');choice=read(source/'planner_choice.json')
    config=read_runtime_config('configs/agentflow/runtime_v2_probability_fusion.yaml')
    backend=config['reviewers']['backend']
    if backend!='pathoreasoner_r1':raise ValueError('Expected configured new PathReasoner backend')
    config['reviewers'][backend]['cuda_visible_devices']=args.gpu
    model=Path(config['reviewers'][backend]['model_id']).resolve()
    runtime,cropper=build_runtime(config,case_id=selection['case_id'],wsi_path='/mnt/zhengke_usb2/yuexin_data/Adenoma_yx/141750_650611001.svs')
    images=selection['images'];assert len(images)==5 and {i['magnification'] for i in images}=={10}
    for image in images:
        actual=hashlib.sha256(Path(image['image_path']).read_bytes()).hexdigest();assert actual==image['image_sha256'];hashes[image['image_path']]=actual
    rois=tuple(ROICandidate(i['patch_id'],i['slide_id'],tuple(i['bbox']),i['magnification'],'local',(),('MorphologyReviewer',),.5,.5,.1,
        source_patch_ids=tuple(i['source_patch_ids']),image_path=i['image_path'],image_sha256=i['image_sha256'],pixel_dimensions=(256,256),
        metadata=dict(lesion_id=i['lesion_id'],image_hash_scope='png_file_content')) for i in images)
    base=configured_context(config['stage4_observation']['observation_context'])
    historical=read(Path('run/observation_context_c05_20261209_v1/generation_request.json'))
    variants={}
    for name in ('A','B','C'):
        sample=next(x for x in historical['samples'] if x['experimental_variant']==name)
        variants[name]={k:copy.deepcopy(sample[k]) for k in ('system_prompt','prompt_version','observation_context')}
    # Fixed, recorded interleaving; each item remains a fresh one-image sample.
    order=[(v,i) for i,seq in enumerate(['ABC','BCA','CAB','ACB','CBA']) for v in seq]
    samples=[]
    for variant,index in order:
        image=images[index];samples.append(dict(image_path=image['image_path'],image_sha256=image['image_sha256'],magnification=10,
            experimental_variant=variant,**variants[variant]))
    payload=dict(model_id=str(model),max_new_tokens=runtime.reviewer_backend.max_new_tokens,system_prompt=variants['A']['system_prompt'],
        seed=20261209,samples=samples,backend=backend,adapter_path=runtime.reviewer_backend.adapter_path,
        model_identity=runtime.reviewer_backend.model_identity,model_version=runtime.reviewer_backend.model_version,
        allow_shared_gpu=args.shared_gpu,min_free_gib=17 if args.shared_gpu else 10)
    if not args.consume_existing:
        write(out/'generation_request.json',payload);write(out/'order.json',[dict(sequence=j+1,variant=v,patch_label=images[i]['label']) for j,(v,i) in enumerate(order)])
        write(out/'boundary.json',dict(case_id=selection['case_id'],known_metadata_source=base['source'],site_not_inferred_from_filename_or_truth=True,
            input_images='same exact five C05 10x crops, no new retrieval or crop',new_VLM_calls=15,reuse=False,
            A='current generic v1; site/task not shown to VLM',B='only supplied colorectal site added to v1',
            C='supplied site, downstream task and common morphology framework v2',
            classifiers='all variants receive known supplied metadata separately, never as a visual finding',
            final_probability_fusion='not called; argmax/weights unchanged',medical_accuracy='not_evaluated'))
        manifest={}
        paths=list(Path('src/adenoma_agent/agentflow').rglob('*.py'))+list(PROMPT_DIR.glob('*.md'))+[Path(runtime.reviewer_backend.runner_script),Path('src/adenoma_agent/qwen_inference.py'),Path('src/adenoma_agent/qwen_adapter.py'),Path(__file__).resolve()]
        for path in paths:
            relative=path.resolve().relative_to(REPO_ROOT);dest=out/'source_snapshot'/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
            manifest[str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()
        write(out/'source_manifest.json',manifest)
        model_hashes={str(f):file_hash(f) for directory in (model,Path(runtime.reviewer_backend.adapter_path)) for f in directory.iterdir() if f.is_file()};write(out/'model_identity.json',model_hashes)
        env=dict(CUDA_VISIBLE_DEVICES=args.gpu,HF_HUB_OFFLINE='1',LD_LIBRARY_PATH='/data1/yuexin/.conda/envs/patho-r1/lib/python3.10/site-packages/nvidia/nvjitlink/lib')
        result=run_command([runtime.reviewer_backend.python_executable,runtime.reviewer_backend.runner_script,'--input',str(out/'generation_request.json'),'--output',str(out/'vlm')],
            timeout=runtime.reviewer_backend.timeout_seconds,env_overrides=env)
        (out/'stderr.txt').write_text(result.get('stderr',''));(out/'stdout.txt').write_text(result.get('stdout',''))
        if result.get('returncode')!=0:raise RuntimeError('Independent A/B/C runner failed; see preserved stderr and audits')
    else:
        payload=read(out/'generation_request.json');model_hashes=read(out/'model_identity.json')
        if payload['model_identity']!=runtime.reviewer_backend.model_identity:raise ValueError('Saved and current model identity differ')
        frozen=read(out/'frozen_downstream_manifest.json')
        if not all(file_hash(path)==h for path,h in frozen.items()):raise ValueError('Frozen downstream assets changed')
    returned=read(out/'vlm/independent_results.json');assert len(returned)==15
    grouped={v:[] for v in variants};records=[]
    for (variant,index),paths in zip(order,returned):
        audit=read(Path(paths['audit_path']));image=images[index];row=dict(image=image,reused=False,status='failed',raw_path=paths['raw_path'])
        assert audit['sample_image_count']==audit['vision_image_count']==audit['placeholder_count']==len(audit['image_grid_thw'])==1
        assert audit['image_sha256']==image['image_sha256'] and audit['context_reuse'] is False
        assert audit['system_prompt']==variants[variant]['system_prompt'] and audit['user_text']==user_text(10,variants[variant]['observation_context'])
        assert audit['generation_kwargs']==dict(do_sample=False,max_new_tokens=payload['max_new_tokens']) and audit['seed']==20261209
        raw=Path(paths['raw_path']).read_text()
        try:
            if audit['status']!='verified':raise ValueError(audit.get('error','Visual inference failed'))
            system=audit['system_prompt'];ctx=audit['observation_context'];user=audit['user_text']
            provenance=dict(model_identity=runtime.reviewer_backend.model_identity,adapter_preparation=audit.get('adapter_preparation'),adapter_validation=audit.get('adapter_validation'),model_id=str(model),model_version=runtime.reviewer_backend.model_version,runner_sha256=audit['runner_sha256'],
                preprocessing_hash=fingerprint(audit['processor']),prompt_version=audit['prompt_version'],observation_context=ctx,
                effective_prompt=dict(system=system,user=user,system_sha256=hashlib.sha256(system.encode()).hexdigest(),rendered_prompt_sha256=hashlib.sha256(audit['rendered_prompt'].encode()).hexdigest()),
                prompt_hash=fingerprint(dict(system=system,user=user,context=ctx)),actual_audit_sha256=fingerprint(audit),context_reuse=False)
            row.update(status='described',description=bind_description(raw,image,provenance))
        except ValueError as exc:row['error']=str(exc)
        grouped[variant].append(row);records.append(dict(variant=variant,patch_label=image['label'],status=row['status'],raw_path=paths['raw_path'],audit_path=paths['audit_path']))
    if args.local_only:
        summary=dict(status='local_generation_complete_downstream_pending',samples=records,new_VLM_calls=15,
            source_hashes=hashes,medical_accuracy='unavailable',model_unchanged=all(file_hash(path)==h for path,h in model_hashes.items()))
        write(out/'summary.json',summary);cropper.close();return
    state=AgentState.from_dict(read(source/'state.json'));state=replace(state,active_evidence_ids=(),evidence_history=(),evidence_effects=(),assessment_results=(),
        review_history=(),chief_target_assessments=(),termination_state=TerminationState())
    summaries={}
    for variant in variants:
        directory=out/variant;directory.mkdir();runtime.stage5.output_dir=directory
        action=ReviewerAction('CONTEXT_'+variant,'Q_C05','MorphologyReviewer','free_morphology_observation',rois[0].roi_id,10,('monotonous_tubular_architecture',),'Observe original morphology',0,{})
        task=ObservationTask('C05_CONTEXT_'+variant,selection['case_id'],0,'llm_plan','CONTEXT_COMPARISON','ledger_v000000',action,rois[0],selected_patches=rois,
            provenance=dict(observation_mode=MODE,stage2_morphological_definition=goal['morphological_definition'],observation_requirements=choice['clue']['observation_requirements'],retrieval_patch_count=5))
        patch_set=make_patch_set(task);by_id={s['image']['patch_id']:s for s in grouped[variant]};patches=[by_id[r['patch_id']] for r in images]
        bundle=dict(schema_version=BUNDLE_VERSION,patch_set=patch_set,samples=patches,counts=dict(image_observation_calls=5,reused_observations=0),
            description_coverage=dict(described=sum(s['status']=='described' for s in patches),total=5))
        bundle['bundle_id']='IPB_'+fingerprint(bundle);write(directory/'descriptions.json',bundle)
        ledger=EvidenceLedger(selection['case_id']);current=replace(state,ledger_snapshot_id=ledger.snapshot().snapshot_id)
        desc=DescriptionResult(task,neutral_description=IndependentPatchDescriptions(bundle),artifacts=dict(artifact_dir=str(directory),image_observation_calls=5,reused_observations=0))
        update=runtime.stage5.run(DescriptionBatch((desc,)),state=current,ledger=ledger)
        write(directory/'state.json',update.state.to_dict());summaries[variant]=runtime._neutral_summary(update.state,None)
        write(out/'progress.json',summaries);print(variant,json.dumps(summaries[variant],ensure_ascii=False),flush=True)
    assert len({fingerprint(read(Path(r['audit_path']))['processor']) for r in records})==1
    summary=dict(variants=summaries,samples=records,new_VLM_calls=0 if args.consume_existing else 15,source_VLM_calls=15,model_unchanged=all(file_hash(path)==h for path,h in model_hashes.items()),
        source_hashes=hashes,source_unchanged=all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==h for path,h in hashes.items()),medical_accuracy='not_evaluated')
    write(out/'summary.json',summary);cropper.close()


if __name__=='__main__':main()
