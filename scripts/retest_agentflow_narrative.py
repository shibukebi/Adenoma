#!/usr/bin/env python3
"""Real Stage 4 engineering replay on read-only saved image/task inputs, in a new directory."""
import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from adenoma_agent.agentflow.contracts.domain import ROICandidate, ReviewerTaskRequest, ReviewerAction
from adenoma_agent.agentflow.contracts.stages import ObservationTask
from adenoma_agent.agentflow.runtime.factory import read_runtime_config, REPO_ROOT
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import PathoReasonerR1ReviewerBackend, default_reviewer_registry
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.service import MorphologyDescriptionStage
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.validation import ReviewerJsonSchemaValidator
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.narrative import build_structurer, TextStructurer, formal_description, NarrativeFailure
from adenoma_agent.agentflow.stages.stage5_evidence.service import EvidenceUpdateStage
from adenoma_agent.agentflow.stages.stage5_evidence.engine import reviewer_observation_to_evidence


def restore_requests(source, registry):
    candidates={r['roi_id']:ROICandidate(**r) for r in map(json.loads,(source/'roi/roi_candidates.jsonl').read_text().splitlines())}
    rows=[]
    for line in (source/'reviewers/requests.jsonl').read_text().splitlines():
        wire=json.loads(line)
        def roi(value):
            original=candidates[value['roi_id']]
            return replace(original,image_path=value['image_ref'],image_sha256=value['image_sha256'],
                pixel_dimensions=tuple(value['pixel_dimensions']),mpp=value.get('mpp'),
                metadata=dict(original.metadata,parent_roi_id=value.get('parent_roi_id')))
        primary=roi(wire['model_input']['primary_roi'])
        context=tuple((v['view_role'],roi(v['roi'])) for v in wire['model_input'].get('context_views',()))
        profile=registry.profile(wire['reviewer'],wire['model_input']['task_profile'])
        request=ReviewerTaskRequest(**wire,primary_roi=primary,context_views=context,registry_version=registry.version,
            prompt_id=profile.prompt_id,prompt_version=profile.prompt_version)
        action=ReviewerAction(request.action_id,request.question_id,request.reviewer,request.task_profile,primary.roi_id,primary.scale,
                              request.target_features,'Reobserve original target',0,{})
        task=ObservationTask(request.task_id,primary.slide_id,0,'system_mandatory' if request.pipeline_id=='DYSPLASIA' else 'llm_plan',
            request.plan_id,request.snapshot_id,action,primary,context,provenance=dict(pipeline_id=request.pipeline_id),
            pipeline_id=request.pipeline_id,assessment_id=request.assessment_id)
        rows.append((task,request))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--gpu',required=True);p.add_argument('--config',default='configs/agentflow/runtime_v2_probability_fusion.yaml')
    p.add_argument('--check-inputs-only',action='store_true')
    args=p.parse_args()
    registry=default_reviewer_registry();validator=ReviewerJsonSchemaValidator(require_dependency=True)
    inputs=restore_requests(args.source,registry)
    for _,r in inputs:registry.validate_request(r);validator.validate_request(r.to_dict())
    if args.check_inputs_only:
        print('Validated original request identity, real image bytes, scale and context for %d requests'%len(inputs));return
    if args.output.exists():p.error('output must be a new directory')
    source_files=[args.source/'reviewers/requests.jsonl',args.source/'test_audit.json']+list((args.source/'reviewers/raw').rglob('model_output.txt'))
    image_files={Path(r.model_input['primary_roi']['image_ref']) for _,r in inputs}
    image_files.update(Path(v['roi']['image_ref']) for _,r in inputs for v in r.model_input.get('context_views',()))
    source_files+=sorted(image_files)
    def hashes():return {str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in source_files}
    before=hashes();args.output.mkdir(parents=True)
    def save(name,data):(args.output/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    config=read_runtime_config(args.config);settings=config['reviewers']['pathoreasoner_r1']
    model='/data1/yuexin/.cache/huggingface/hub/models--WenchuanZhang--Patho-R1-3B/snapshots/ed2bc27593a8e885cd0b2e20bfa42fa7a04924b4'
    backend=PathoReasonerR1ReviewerBackend(settings['python'],settings['runner_script'],model_id=model,
        cuda_visible_devices=args.gpu,max_new_tokens=settings['max_new_tokens'],timeout_seconds=settings['timeout_seconds'],
        model_version=settings['model_version'],observation_mode='narrative_then_structure_v1',
        text_structurer=build_structurer(config['stage4_observation'],REPO_ROOT))
    stage=MorphologyDescriptionStage(backend,registry,validator,args.output,max_retries=0,max_schema_repairs=0)
    stage5=EvidenceUpdateStage(None,args.output,registry=registry,validator=validator)
    save('boundary.json',dict(case_id=inputs[0][0].case_id,kind='stage4_engineering_retest',stage1='saved fold0 probabilities retained; DSMIL not rerun',
        stage2_3='historical task/crops reused and image hashes revalidated',stage4='new real natural-language VLM and text structuring',
        stage5='descriptive persistence only; no Chief, scoring or fusion calls',full_pipeline_acceptance='not_run',
        diagnosis_tuning=False,constrained_decoding='unavailable',multi_image_fix='out_of_scope'))
    results=[]
    for task,request in inputs:
        print('Observing '+request.request_id,flush=True)
        result=stage.describe(task,request=request,max_attempts=1)
        if result.observation:
            key=stage5._persist_narrative(request,result.observation,task)
            assert reviewer_observation_to_evidence(task.case_id,request,result.observation)==[]
            results.append(dict(request_id=request.request_id,status='structured_descriptive' if result.observation.findings else 'uncovered',
                source_key=key,coverage=list(result.observation.target_coverage),findings=len(result.observation.findings),
                observation_confidence=None,numeric_scoring_eligible=False))
        else:results.append(dict(request_id=request.request_id,status='failed',failure=result.failure))
        save('progress.json',results)
        print(json.dumps(results[-1],ensure_ascii=False),flush=True)
    assert hashes()==before,'Historical sources changed'
    legacy=[]
    for q in (args.source/'reviewers/raw').rglob('model_output.txt'):
        try:formal_description(q.read_text());status='accepted_formal'
        except NarrativeFailure as exc:status='rejected:'+str(exc)
        legacy.append(dict(path=str(q),status=status))
    save('summary.json',dict(results=results,source_hashes=before,source_unchanged=True,legacy_compatibility=legacy,
        real_model_calls=True,full_pipeline_acceptance='not_run',meaning='engineering text/image interface validation only',
        image_accuracy='unavailable',probability_calibration='unavailable'))


if __name__=='__main__':main()
