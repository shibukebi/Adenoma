"""Explicit supplied observation metadata, never inferred from paths or model labels."""
import copy

VERSION='observation_background_v1'
FIELDS=('specimen_site','downstream_task')


def validate_context(value):
    if not isinstance(value,dict) or set(value)!={'schema_version','specimen_site','downstream_task','source','visible_fields','corroborating_sources'}:
        raise ValueError('Invalid observation background fields')
    if value['schema_version']!=VERSION:raise ValueError('Unknown observation background version')
    if value['specimen_site']!='colorectal' or value['downstream_task']!='colorectal_polyp_subtype_assessment':
        raise ValueError('Unsupported/conflicting specimen site or downstream task for this explicit project context')
    def source(s):
        return isinstance(s,dict) and set(s)=={'kind','reference'} and s['kind'] in ('explicit_configuration','case_metadata','dataset_metadata','experiment_configuration') and isinstance(s['reference'],str) and bool(s['reference'].strip())
    if not source(value['source']) or not isinstance(value['corroborating_sources'],list) or not all(source(s) for s in value['corroborating_sources']):
        raise ValueError('Observation background requires explicit configuration/case/dataset source references')
    visible=value['visible_fields']
    if not isinstance(visible,list) or len(set(visible))!=len(visible) or any(x not in FIELDS for x in visible):raise ValueError('Invalid visible observation metadata fields')
    return copy.deepcopy(value)


def configured_context(settings):
    if settings is None:return None
    if not isinstance(settings,dict) or set(settings) not in ({'specimen_site','downstream_task','source'}, {'specimen_site','downstream_task','source','visible_fields'}):raise ValueError('Explicit observation_context requires site, task and source')
    supplied=copy.deepcopy(settings)
    visible=supplied.pop('visible_fields',list(FIELDS))
    return validate_context(dict(schema_version=VERSION,**supplied,visible_fields=visible,corroborating_sources=[]))


def resolve_context(base,metadata_sources=()):
    result=validate_context(base) if base is not None else None
    for kind,metadata in metadata_sources:
        supplied={k:metadata[k] for k in FIELDS if metadata.get(k) is not None}
        if not supplied:continue
        if result is not None:
            for key,value in supplied.items():
                if result[key]!=value:raise ValueError('observation_context_conflict: '+key+' configured='+str(result[key])+' metadata='+str(value))
        reference=metadata.get('observation_metadata_source')
        if not isinstance(reference,str) or not reference.strip():raise ValueError('Observation metadata source reference is missing')
        src=dict(kind=kind,reference=reference)
        if result is None:
            if set(supplied)!=set(FIELDS):raise ValueError('Site and task must both be explicit when no project context is configured')
            result=validate_context(dict(schema_version=VERSION,**supplied,source=src,visible_fields=list(FIELDS),corroborating_sources=[]))
        elif src not in result['corroborating_sources']:result['corroborating_sources'].append(src)
    return result


def user_text(magnification,context=None):
    text='Actual magnification: %gx. Describe the current image.'%magnification
    if context is not None:
        context=validate_context(context)
        text+=''.join('\nSupplied metadata — '+key+': '+context[key]+'.' for key in context['visible_fields'])
        if context['visible_fields']:text+='\nSupplied metadata is not a visual finding.'
    return text


def configure_backend(backend,settings,repository_root):
    from .independent import ASSESSMENT_VERSION
    if settings.get('target_relation_contract',ASSESSMENT_VERSION)!=ASSESSMENT_VERSION:raise ValueError('Chief relation contract changed; use a new versioned run')
    backend.mcq_settings = dict(settings) if settings.get('response_format')=='mcq_roi_context_v1' else None
    context=configured_context(settings.get('observation_context'))
    path=settings.get('prompt')
    if path is None:
        if context is not None:raise ValueError('Contextual observation requires an explicit versioned prompt path')
        return backend
    from pathlib import Path
    path=Path(path);path=path if path.is_absolute() else Path(repository_root)/path
    if path.name!='independent_patch_observer_v1.md' and context is None:raise ValueError('Contextual prompt cannot run without explicit supplied metadata')
    backend.system_prompt=path.read_text(encoding='utf-8');backend.independent_prompt_version=path.name
    backend.observation_context=context
    return backend


def validate_resume_metadata(previous,incoming):
    """A resumed case cannot silently replace its known site/task/source."""
    for field in FIELDS+('observation_metadata_source',):
        if field in incoming and incoming[field]!=previous.get(field):
            raise ValueError('observation_metadata_resume_mismatch: '+field+'; use a new output directory')
