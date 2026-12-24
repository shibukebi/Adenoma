from adenoma_agent.agentflow.contracts.validation import L1ValidationError
"""Independent neutral observations; code binds each sample to exactly one image."""
import hashlib
import json
import re
import time
import uuid
from pathlib import Path
from adenoma_agent.agentflow.contracts.independent import (
    MODE,SET_VERSION,DESCRIPTION_VERSION,BUNDLE_VERSION,VALIDATION_POLICY,IndependentPatchDescriptions)
from .neutral import image_row,fingerprint,write,validate_schema
from .narrative import digest,PROMPT_DIR


def formal_answer(raw):
    """Known textual boundaries only; no diagnostic keyword masking."""
    if not isinstance(raw,str) or not raw.strip():raise ValueError('Empty visual output')
    value=raw.strip();start=raw.index(value)
    if value.startswith('<think>'):
        if value.count('<think>')!=1 or value.count('</think>')!=1:raise ValueError('Ambiguous reasoning delimiters')
        end=value.index('</think>')+8;start+=end;value=value[end:]
        trim=len(value)-len(value.lstrip());start+=trim;value=value.strip()
    if value.startswith('<answer>'):
        if value.count('<answer>')!=1 or value.count('</answer>')!=1 or value[value.index('</answer>')+9:].strip():raise ValueError('Ambiguous formal answer boundaries')
        start+=8;value=value[8:value.index('</answer>')]
        trim=len(value)-len(value.lstrip());start+=trim;value=value.strip()
    if not value or re.search(r'</?(?:think|answer)\b|</?[A-Za-z][^>]*>',value) or value.startswith(('{','[','```')):
        raise ValueError('Unknown markup or ambiguous reasoning/formal boundary; raw output retained')
    return value,start


def make_patch_set(task,images=None,historical_replay=False,context_supplied=False):
    rois=list(images or task.selected_patches or (task.primary_roi,))
    if not 1<=len(rois)<=5:raise ValueError('Expected 1..5 actual selected patches')
    if not historical_replay and len({float(r.scale) for r in rois})!=1:raise ValueError('Production retrieval must have one scalar magnification')
    rows=[image_row(r,'P%d'%(i+1),'selected_field') for i,r in enumerate(rois)]
    if len({r['slide_id'] for r in rows})!=1 or len({r['lesion_id'] for r in rows})!=1:raise ValueError('Cross-case/lesion independent patch set')
    if len({r['patch_id'] for r in rows})!=len(rows) or len({r['image_sha256'] for r in rows})!=len(rows):raise ValueError('Duplicate selected patch source')
    value=dict(schema_version=SET_VERSION,case_id=task.case_id,images=rows,
        input_origin='historical_comparison_replay' if historical_replay else 'production_single_magnification',
        primary_magnification=None if historical_replay else rows[0]['magnification'],
        requested_count=task.provenance.get('retrieval_patch_count',5),overlaps=list(task.provenance.get('group_overlaps',())),
        missing_conditions=list((task.provenance.get('observation_requirements') or {}).get('missing_conditions',())))
    for requirement in task.provenance.get('context_requirements',()):
        value['missing_conditions'].append('Required additional context is unavailable in independent single-image mode: '+json.dumps(requirement,sort_keys=True))
    if not context_supplied and (task.context_views or task.group_context_views):value['missing_conditions'].append('Additional context images were not supplied to independent observations')
    value['set_id']='IPS_'+fingerprint(value);return value


def validate_set(value,verify_files=True):
    validate_schema(value,SET_VERSION)
    basis={k:v for k,v in value.items() if k!='set_id'}
    if value['schema_version']!=SET_VERSION or value['set_id']!='IPS_'+fingerprint(basis):raise L1ValidationError('Patch set identity/version overwritten')
    rows=value['images']
    if not 1<=len(rows)<=5 or len({r['patch_id'] for r in rows})!=len(rows) or len({r['image_sha256'] for r in rows})!=len(rows):raise ValueError('Invalid/duplicate patch set')
    if value['input_origin']=='production_single_magnification':
        if len({r['magnification'] for r in rows})!=1 or rows[0]['magnification']!=value['primary_magnification']:raise ValueError('Mixed production magnifications')
    elif value['input_origin']!='historical_comparison_replay':raise ValueError('Unknown input contract')
    if len({r['slide_id'] for r in rows})!=1 or len({r['lesion_id'] for r in rows})!=1:raise L1ValidationError('Cross-case/scope patch set')
    for row in rows if verify_files else ():
        if hashlib.sha256(Path(row['image_path']).read_bytes()).hexdigest()!=row['image_sha256']:raise L1ValidationError('Patch image hash mismatch')
    return value


def bind_description(raw,image,provenance):
    if provenance.get('observation_context') is not None:
        from adenoma_agent.agentflow.contracts.observation_context import validate_context,user_text
        ctx=validate_context(provenance['observation_context']);effective=provenance['effective_prompt']
        if effective['user']!=user_text(image['magnification'],ctx) or effective['system_sha256']!=digest(effective['system']):raise ValueError('Effective prompt/context provenance overwritten')
        if provenance['prompt_hash']!=fingerprint(dict(system=effective['system'],user=effective['user'],context=ctx)):raise ValueError('Prompt/context hash mismatch')
    formal,offset=formal_answer(raw)
    value=dict(schema_version=DESCRIPTION_VERSION,validation_policy=VALIDATION_POLICY,image=image,raw_text=raw,raw_sha256=digest(raw),
        formal_text=formal,formal_sha256=digest(formal),formal_offset=offset,provenance=provenance,confidence=None,
        source_binding='one_image_per_independent_sample',diagnostic_filter='none_classification_required')
    value['description_id']='IPD_'+fingerprint(value);return value


def validate_description(value,image=None):
    validate_schema(value,DESCRIPTION_VERSION)
    if image is not None and {k:v for k,v in value['image'].items() if k!='label'}!={k:v for k,v in image.items() if k!='label'}:
        raise L1ValidationError('Description is bound to another patch')
    if value!=bind_description(value['raw_text'],value['image'],value['provenance']):raise L1ValidationError('Description identity/hash/formal text overwritten')
    return value


def describe_task(stage,task,patch_set=None):
    from adenoma_agent.agentflow.contracts.stages import DescriptionResult
    directory=(stage.output_dir or Path('/tmp/agentflow_independent'))/'independent_observations'/task.task_id/uuid.uuid4().hex
    directory.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    value=patch_set or make_patch_set(task);validate_set(value,verify_files=False);write(directory/'patch_set.json',value)
    if not hasattr(stage,'independent_cache'):stage.independent_cache={}
    samples=[];pending=[];counts=dict(image_observation_calls=0,reused_observations=0)
    try:
        context=stage.backend.resolve_observation_context(task) if hasattr(stage.backend,'resolve_observation_context') else None
        write(directory/'observation_context.json',dict(status='resolved',context=context))
    except (OSError,L1ValidationError):raise
    except ValueError as exc:
        write(directory/'observation_context.json',dict(status='failed',error=str(exc)))
        return DescriptionResult(task,failure=dict(stage='observation_context',error=str(exc)),artifacts=dict(artifact_dir=str(directory),image_observation_calls=0))
    backend_key=getattr(stage.backend,'independent_generation_fingerprint',None) or getattr(stage.backend,'independent_policy_fingerprint',None)
    for image in value['images']:
        key=fingerprint(dict(image={k:v for k,v in image.items() if k!='label'},backend=backend_key,context=context,scope=str(stage.output_dir),policy=VALIDATION_POLICY))
        cached=stage.independent_cache.get(key)
        if cached:
            try:
                validate_description(cached['description'],image)
                if Path(cached['raw_path']).read_text()!=cached['description']['raw_text']:raise ValueError('Cached raw output overwritten')
                samples.append(dict(image=image,status='described',description=cached['description'],raw_path=cached['raw_path'],reused=True));counts['reused_observations']+=1;continue
            except (OSError,L1ValidationError):raise
            except (ValueError,OSError):stage.independent_cache.pop(key,None)
        pending.append((image,key))
    # Backend receives only neutral images/magnifications. It runs independent
    # sample generations, optionally with a resident model, never a joint sample.
    returned=(stage.backend.invoke_independent([r for r,_ in pending],directory,observation_context=context) if context is not None else stage.backend.invoke_independent([r for r,_ in pending],directory)) if pending else []
    if len(returned)!=len(pending):raise ValueError('Independent backend sample mapping/count mismatch')
    for (image,key),result in zip(pending,returned):
        row=dict(image=image,status='failed',reused=False)
        counts['image_observation_calls']+=result.get('generate_calls',0)
        try:
            if result.get('image_sha256')!=image['image_sha256'] or result.get('sample_image_count')!=1:raise ValueError('Independent sample image binding/count mismatch')
            if result.get('error'):raise ValueError(result['error'])
            raw_path=Path(result['raw_path']);raw=raw_path.read_text(encoding='utf-8')
            description=bind_description(raw,image,result['provenance']);validate_description(description,image)
            row.update(status='described',description=description,raw_path=str(raw_path))
            stage.independent_cache[key]=dict(description=description,raw_path=str(raw_path))
        except (OSError,L1ValidationError):raise
        except Exception as exc:row.update(error=str(exc),failure_stage='independent_image_or_formal_boundary',raw_path=result.get('raw_path'))
        samples.append(row)
    by_id={s['image']['patch_id']:s for s in samples};samples=[by_id[r['patch_id']] for r in value['images']]
    bundle=dict(schema_version=BUNDLE_VERSION,patch_set=value,samples=samples,counts=counts,
        description_coverage=dict(described=sum(s['status']=='described' for s in samples),total=len(samples)))
    bundle['bundle_id']='IPB_'+fingerprint(bundle)
    write(directory/'descriptions.json',bundle)
    return DescriptionResult(task,neutral_description=IndependentPatchDescriptions(bundle),attempt_count=counts['image_observation_calls'],
        latency_ms=int((time.monotonic()-started)*1000),artifacts=dict(artifact_dir=str(directory),model_calls=counts['image_observation_calls'],**counts))


def validate_bundle(value,case_id=None,verify_samples=True):
    if value['schema_version']!=BUNDLE_VERSION or value['bundle_id']!='IPB_'+fingerprint({k:v for k,v in value.items() if k!='bundle_id'}):raise L1ValidationError('Independent bundle identity overwritten')
    patch_set=validate_set(value['patch_set'],verify_files=False)
    if case_id is not None and case_id!=patch_set['case_id']:raise L1ValidationError('Independent bundle case mismatch')
    if [r['image'] for r in value['samples']]!=patch_set['images']:raise L1ValidationError('Missing/reordered independent patch samples')
    for sample in value['samples'] if verify_samples else ():
        if sample['status']=='described':
            validate_description(sample['description'],sample['image'])
            if Path(sample['raw_path']).read_text()!=sample['description']['raw_text']:raise L1ValidationError('Saved raw output differs from description')
    return value
