"""Joint image-group boundary; segmentation recognizes only explicit neutral labels."""
import hashlib
import json
import re
import time
import uuid
from pathlib import Path
from adenoma_agent.agentflow.contracts.neutral import (
    MODE, GROUP_VERSION, DESCRIPTION_VERSION, POLICY, GROUP_POLICY, PatchGroup, NeutralDescription)
from .narrative import formal_description, digest, PROMPT_DIR


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False))


def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def image_row(roi, label, role):
    from .reviewer import validate_image_content
    validate_image_content(roi)
    return dict(label=label, role=role, patch_id=roi.roi_id, slide_id=roi.slide_id,
        lesion_id=roi.metadata.get('lesion_id'), image_path=roi.image_path,
        image_sha256=roi.image_sha256, magnification=roi.scale, bbox=list(roi.level0_bbox),
        source_patch_ids=list(roi.source_patch_ids))


def build_group(task):
    selected=tuple(task.selected_patches or (task.primary_roi,))
    if not 1 <= len(selected) <= 5: raise ValueError('Selected patch count must be 1..5')
    # Stable image-identity order conceals retrieval order from the observer.
    selected=sorted(selected,key=lambda r:(r.image_sha256 or '',r.roi_id))
    if len({float(r.scale) for r in selected})!=1:raise ValueError('Selected patches must have one primary magnification')
    if task.provenance.get('primary_magnification') is not None and float(selected[0].scale)!=float(task.provenance['primary_magnification']):
        raise ValueError('Group magnification differs from bound retrieval magnification')
    rows=[image_row(r,'P%d'%(i+1),'selected_field') for i,r in enumerate(selected)]
    contexts=tuple(task.group_context_views or task.context_views)
    unique={}
    for role,roi in contexts: unique[(role,roi.roi_id)]=roi
    for (role,_),roi in sorted(unique.items()):
        if role not in ('parent_architecture','overview','parent','low_power_overview','same_region_overview','adjacent_mucosa','quality_context','peer'):
            raise ValueError('Unrecognized neutral context role: '+role)
        rows.append(image_row(roi,'C%d'%(len(rows)-len(selected)+1),role))
    if len({r['slide_id'] for r in rows})!=1 or rows[0]['slide_id']!=task.primary_roi.slide_id:
        raise ValueError('Cross-case image group')
    if len({r['lesion_id'] for r in rows})!=1:raise ValueError('Incompatible lesion scope')
    scope=(task.assessment_spec or {}).get('scope') or {}
    if scope.get('lesion_id') is not None and any(r['lesion_id']!=scope['lesion_id'] for r in rows):
        raise ValueError('Requested lesion scope cannot be established for group')
    if len({r['image_sha256'] for r in rows[:len(selected)]})!=len(selected):raise ValueError('Duplicate selected image source')
    source=dict(schema_version=GROUP_VERSION,case_id=task.case_id,images=rows,
        selected_count=len(selected),requested_count=task.provenance.get('retrieval_patch_count',5),
        context_links=list(task.provenance.get('group_context_links',())),
        overlaps=list(task.provenance.get('group_overlaps',())),
        retrieval=list(task.provenance.get('selected_patch_ranking',())),policy=GROUP_POLICY)
    source['shortfall']=len(selected)<source['requested_count']
    source['group_id']='PG_'+fingerprint(source)
    return PatchGroup(source)


def validate_schema(value, name):
    import jsonschema
    path=PROMPT_DIR.parents[2]/'docs/model/contracts/schemas'/(name+'.schema.json')
    jsonschema.Draft202012Validator(json.loads(path.read_text())).validate(value)


def validate_group(group, verify_files=True):
    value=group.to_dict() if hasattr(group,'to_dict') else group
    validate_schema(value,GROUP_VERSION)
    original=dict(value);gid=original.pop('group_id')
    if value['schema_version']!=GROUP_VERSION or value['policy']!=GROUP_POLICY or gid!='PG_'+fingerprint(original):
        raise ValueError('Patch group identity/version mismatch')
    n=value['selected_count'];rows=value['images']
    if not 1<=n<=5 or len(rows)<n:raise ValueError('Invalid group size')
    if [r['label'] for r in rows]!=['P%d'%(i+1) for i in range(n)]+['C%d'%(i+1) for i in range(len(rows)-n)]:
        raise ValueError('Group label/order mismatch')
    if len({r['slide_id'] for r in rows})!=1 or len({r['lesion_id'] for r in rows})!=1:
        raise ValueError('Cross-case/scope group')
    if len({r['magnification'] for r in rows[:n]})!=1:raise ValueError('Selected patches must have one primary magnification')
    if len({r['patch_id'] for r in rows[:n]})!=n or len({r['image_sha256'] for r in rows[:n]})!=n:
        raise ValueError('Duplicate selected image')
    if verify_files:
        for r in rows:
            if hashlib.sha256(Path(r['image_path']).read_bytes()).hexdigest()!=r['image_sha256']:
                raise ValueError('Group image hash mismatch')
    return value


def neutral_prompt(group):
    return '\n'.join('%s: %gx; %s'%(r['label'],r['magnification'],r['role']) for r in group['images'])


def bind_description(raw, group, provenance):
    formal,offset=formal_description(raw)
    labels={r['label'] for r in group['images']}
    headers=list(re.finditer(r'(?m)^(P\d+|C\d+|GROUP\[[^\]\n]*\]):[ \t]*$',formal))
    spans=[];warnings=[]
    for i,h in enumerate(headers):
        end=headers[i+1].start() if i+1<len(headers) else len(formal)
        start=h.end()
        while start<end and formal[start].isspace():start+=1
        while end>start and formal[end-1].isspace():end-=1
        tag=h[1];members=tag[6:-1].split(',') if tag.startswith('GROUP[') else [tag]
        valid=all(m in labels for m in members) and len(set(members))==len(members)
        level='group' if tag.startswith('GROUP[') else 'image'
        if not valid or not formal[start:end].strip():
            warnings.append(dict(code='unlocated_description',feature_id=None,quotes=[formal[h.start():end]],reason='Invalid or empty explicit image heading'))
            continue
        if level=='image' and (sum(x[1]==tag for x in headers)!=1 or re.search(r'\b(?:P|C)\d+\b',formal[start:end])):
            warnings.append(dict(code='ambiguous_image_segment',feature_id=None,quotes=[formal[h.start():end]],reason='Repeated heading or cross-image labels in single-image text'))
            continue
        spans.append(dict(level=level,labels=members,start=start,end=end,quote=formal[start:end]))
    covered={m for s in spans if s['level']=='image' for m in s['labels']}
    if not headers or formal[:headers[0].start()].strip():
        warnings.append(dict(code='unlocated_description',feature_id=None,quotes=[],reason='Text without an explicit unambiguous image heading is not localized evidence'))
    missing=sorted(labels-covered)
    if missing:warnings.append(dict(code='description_uncovered',feature_id=None,quotes=[],reason='Images without individual descriptions: '+','.join(missing)))
    value=dict(schema_version=DESCRIPTION_VERSION,group_id=group['group_id'],case_id=group['case_id'],
        images=group['images'],raw_text=raw,raw_sha256=digest(raw),formal_text=formal,formal_sha256=digest(formal),
        formal_offset=offset,spans=spans,coverage=[dict(label=r['label'],covered=r['label'] in covered) for r in group['images']],
        warnings=warnings,requires_review=bool(warnings),provenance=provenance,validation_policy=POLICY,
        validation_meaning='structure_and_quote_provenance_only')
    value['description_id']='ND_'+fingerprint(value)
    return NeutralDescription(value)


def validate_description(description,group):
    value=description.to_dict() if hasattr(description,'to_dict') else description
    validate_schema(value,DESCRIPTION_VERSION)
    validate_group(group)
    expected=bind_description(value['raw_text'],group,value['provenance']).to_dict()
    if expected!=value:raise ValueError('Neutral description identity, spans, warnings or hash overwritten')
    return value


def describe_task(stage,task):
    from adenoma_agent.agentflow.contracts.stages import DescriptionResult
    directory=(stage.output_dir or Path('/tmp/agentflow_neutral'))/'neutral_descriptions'/task.task_id/uuid.uuid4().hex
    directory.mkdir(parents=True,exist_ok=False)
    group=None;raw=None;started=time.monotonic()
    try:
        group=build_group(task).to_dict();write(directory/'patch_group.json',group)
        raw,provenance=stage.backend.invoke_group(group,directory)
        description=bind_description(raw,group,provenance)
        validate_description(description,group)
        write(directory/'description.json',description.to_dict())
        # Masks preserve original offsets and expose the existing lexical filter.
        formal=description.payload['formal_text'];offset=description.payload['formal_offset']
        write(directory/'source_filter.json',dict(policy='existing_diagnostic_keyword_sentence_mask_v1',
            raw_sha256=digest(raw),formal_sha256=digest(formal),formal_offset=offset,
            masked_positions=[i+offset for i,c in enumerate(formal) if c!=raw[offset+i]],
            limitation='Keyword filtering may remove valid text or retain diagnostic text'))
        return DescriptionResult(task,neutral_description=description,patch_group=PatchGroup(group),attempt_count=1,latency_ms=int((time.monotonic()-started)*1000),
            artifacts=dict(artifact_dir=str(directory),model_calls=1))
    except OSError:raise
    except Exception as exc:
        failure=dict(stage=getattr(exc,'stage','joint_image_observation'),error=str(exc),error_type=type(exc).__name__,model_unavailable=type(exc).__name__=='ModelUnavailableError')
        write(directory/'failure.json',failure)
        if not (directory/'source_filter.json').exists():
            write(directory/'source_filter.json',dict(status='failed_before_formal_description',raw_sha256=digest(raw) if raw is not None else None,
                policy='existing_diagnostic_keyword_sentence_mask_v1',reason=str(exc),
                limitation='Keyword filtering may remove valid text or retain diagnostic text'))
        audit=json.loads((directory/'multimodal_audit.json').read_text()) if (directory/'multimodal_audit.json').exists() else {}
        return DescriptionResult(task,failure=failure,patch_group=PatchGroup(group) if group else None,
            attempt_count=1,latency_ms=int((time.monotonic()-started)*1000),artifacts=dict(artifact_dir=str(directory),model_calls=audit.get('generate_calls',0),backend_attempts=int((directory/'generation_request.json').exists())))
