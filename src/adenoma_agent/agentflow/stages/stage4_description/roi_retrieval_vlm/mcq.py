"""Blind ROI/context choice observations; raw answers remain separate from interpretation."""
import hashlib,json,random,re,uuid
from pathlib import Path
from adenoma_agent.agentflow.contracts.independent import IndependentPatchDescriptions
from adenoma_agent.agentflow.contracts.stages import DescriptionResult
from .independent import make_patch_set
from .neutral import image_row,fingerprint,write

FORMAT='mcq_roi_context_v1'

def neutral_text(value):
    text=str(value or '')
    text=re.sub(r'\s*\((?:SSL|HP|TA)(?:-like)?\)', '', text)
    text=re.sub(r'\s+of (?:HP|TA)\b','',text)
    for word,replacement in [('adenomatous','glandular'),('dysplastic','atypical'),('dysplasia','epithelial atypia'),('neoplastic','')]:
        text=re.sub(r'\b'+word+r'\b',replacement,text,flags=re.I)
    # Derive a blind display view; the source planning text is kept in provenance.
    for label in ('sessile serrated lesion','hyperplastic polyp','traditional serrated adenoma',
                  'unclassified serrated adenoma','tubulovillous adenoma','tubular adenoma',
                  'inflammatory / reactive polyp','inflammatory polyp','reactive polyp'):
        text=re.sub(r'\b'+re.escape(label)+r'\b','the compared morphology',text,flags=re.I)
    text=re.sub(r'\b(?:H[123]|SSLD|SSL|HP|TSAD|TSA|TVAD|TVA|TAD|TA)(?:-like)?\b','the compared morphology',text)
    return re.sub(r'\s+',' ',text).strip()

def decode_answer(raw):
    """Remove a transport wrapper only; never repair or validate model judgments."""
    from adenoma_agent.agentflow.contracts.json_io import strict_json
    value=raw.strip()
    wrapper=re.fullmatch(r'```(?:json)?\s*\n(.*?)\n```',value,flags=re.DOTALL)
    if wrapper:
        return strict_json(wrapper.group(1)), 'outer_json_fence_removed'
    return strict_json(value), None

def samples_for_task(task,system_prompt,seed=42):
    contexts={roi.metadata['source_roi_id']:roi for _,roi in task.group_context_views}
    options=task.provenance.get('visual_options') or []
    samples=[]
    for index,roi in enumerate(task.selected_patches or (task.primary_roi,),1):
        context=contexts[roi.roi_id]
        private=list(options)
        rng=random.Random(int(fingerprint([task.task_id,roi.image_sha256,seed])[:16],16));rng.shuffle(private)
        mapping={chr(65+i):o for i,o in enumerate(private)}
        visible=[dict(choice_id=k,visual_text=neutral_text(v.get('visual_text'))) for k,v in mapping.items()]
        question=neutral_text(task.provenance.get('stage2_morphological_definition') or task.provenance.get('stage2_feature_name'))
        landmarks=neutral_text((task.provenance.get('observation_requirements') or {}).get('required_anatomical_context'))
        text=system_prompt+'\nQuestion: '+question+'\nRequired landmarks: '+landmarks+'\nChoices: '+json.dumps(visible,ensure_ascii=False)
        user='Image 1: original ROI, actual magnification %gx. Image 2: registered 5x context, %d x %d pixels; cyan outline locates the ROI. Known site: colorectal.'%(roi.scale,*context.pixel_dimensions)
        samples.append(dict(job_id='MCQ_'+fingerprint([task.task_id,roi.roi_id])[:24],
            image=image_row(roi,'P%d'%index,'selected_field'),context=image_row(context,'CONTEXT','background_context'),
            registration=dict(context.metadata),private_mapping=mapping,system_prompt=text,user_text=user,
            images=[dict(image_path=r.image_path,image_sha256=r.image_sha256,role=role,magnification=r.scale) for r,role in ((roi,'original_roi'),(context,'background_context'))]))
    return samples

def describe_task(stage,task):
    directory=Path(stage.output_dir or '/tmp/agentflow_mcq')/'mcq_observations'/task.task_id/uuid.uuid4().hex
    directory.mkdir(parents=True,exist_ok=False)
    settings=stage.backend.mcq_settings
    samples=samples_for_task(task,stage.backend.system_prompt,settings.get('seed',42))
    write(directory/'sample_mapping.json',samples)
    outputs=stage.backend.invoke_mcq(samples,directory,seed=settings.get('seed',42))
    records=[]
    for sample,output in zip(samples,outputs):
        record=dict(image=sample['image'],context=sample['context'],registration=sample['registration'],status='failed',**output)
        try:
            if output.get('error'):raise ValueError(output['error'])
            raw=Path(output['raw_path']).read_text()
            answer,normalization=decode_answer(raw)
            choice=sample['private_mapping'].get(answer.get('selected_choice_id'))
            candidates=[sample['private_mapping'].get(k) for k in (answer.get('candidate_choice_ids') or [])]
            candidates=[c for c in candidates if c is not None]
            observation=dict(raw_text=raw,raw_path=output['raw_path'],answer=answer,format_normalization=normalization,
                selected_option_id=choice.get('option_id') if choice else None,
                selected_visual_text=neutral_text(choice.get('visual_text')) if choice else None,
                candidate_option_ids=[c.get('option_id') for c in candidates],
                candidate_visual_texts=[neutral_text(c.get('visual_text')) for c in candidates],
                images=sample['images'],context=sample['context'],registration=sample['registration'],
                provenance=output.get('provenance',{}))
            observation['observation_id']='MCQ_'+fingerprint(observation)
            record.update(status='mcq_answered',mcq_observation=observation)
        except (ValueError,TypeError,KeyError,OSError,AttributeError) as exc:record['error']=str(exc)
        records.append(record)
    bundle=dict(schema_version=FORMAT,case_id=task.case_id,patch_set=make_patch_set(task,context_supplied=True),samples=records,
        description_coverage=dict(described=sum(s['status']=='mcq_answered' for s in records),total=len(samples)))
    bundle['bundle_id']='MCQB_'+fingerprint(bundle);write(directory/'mcq_results.json',bundle)
    return DescriptionResult(task,neutral_description=IndependentPatchDescriptions(bundle),
        artifacts=dict(response_format=FORMAT,artifact_dir=str(directory),image_observation_calls=sum(o.get('generate_calls',0) for o in outputs),reused_observations=0))
