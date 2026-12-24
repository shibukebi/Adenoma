from adenoma_agent.agentflow.contracts.validation import L1ValidationError
"""Source-only text fragment classification; no target or diagnostic priors."""
import json
import time
from pathlib import Path
from adenoma_agent.agentflow.contracts.independent import CATEGORIES,CLASSIFICATION_VERSION,VALIDATION_POLICY,CLASSIFICATION_POLICY
from .neutral import fingerprint,write
from .narrative import strict_json,PROMPT_DIR


def obj(properties):return dict(type='object',properties=properties,required=list(properties),additionalProperties=True)


def classification_schema(with_context=False):
    fields=dict(quote=dict(type='string',minLength=1),category=dict(enum=list(CATEGORIES)+['supplied_background']),reason=dict(type='string'))
    if with_context:fields['evidence_origin']=dict(type='string')
    item=dict(type='object',properties=fields,required=['quote','category'],additionalProperties=True)
    return obj(dict(schema_version=dict(const='patch_text_classification_v2' if with_context else CLASSIFICATION_VERSION),
        fragments=dict(type='array',items=item)))



def json_call(backend,payload,prompt_name,schema,directory,max_tokens=8000,max_attempts=1,validate=None,validation_mode='strict'):
    """One extraction/inference call; check only the consumer's minimal contract."""
    from ...stage5_evidence.generation import save_request,save_completion
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    prompt=(PROMPT_DIR/prompt_name).read_text()
    if len(json.dumps(payload,ensure_ascii=False))>120000:raise ValueError('Text context budget exceeded; input was not truncated')
    write(directory/'input.json',payload);write(directory/'schema.json',schema)
    messages=[dict(role='system',content=prompt+'\nJSON SCHEMA:\n'+json.dumps(schema)),dict(role='user',content=json.dumps(payload,ensure_ascii=False))]
    errors=[];started=time.monotonic()
    for attempt in range(1,2):
        path=directory/('attempt_%02d'%attempt);path.mkdir(exist_ok=False)
        save_request(path,messages,dict(max_new_tokens=max_tokens,prompt_sha256=fingerprint(prompt)))
        repair_warnings=[]
        try:
            if backend is None:raise RuntimeError('Text backend unavailable')
            completion=backend.generate(messages,'independent_'+directory.name,path,dict(max_new_tokens=max_tokens))
            save_completion(path,completion);raw=completion.answer();(path/'model_output.txt').write_text(raw,encoding='utf-8')
            value=strict_json(raw)
            write(path/'parsed.json',value)
            if validate is not None:validate(value)
            write(path/'validation.json',dict(status='structure_and_source_passed'))
            return value,dict(prompt_sha256=fingerprint(prompt),backend_model=getattr(backend,'model','unavailable'),
                validation_warnings=repair_warnings+[dict(level='L2',code='text_attempt_failed',details=e) for e in errors],generation_policy=getattr(backend,'generation_policy',None),attempts=attempt,latency_ms=int((time.monotonic()-started)*1000))
        except OSError:raise
        except (OSError,L1ValidationError):raise
        except Exception as exc:
            errors.append(dict(attempt=attempt,error=str(exc),validation_warnings=repair_warnings));write(path/'validation.json',errors[-1])

    write(directory/'failure.json',dict(stage='text_generation_or_validation',errors=errors))
    raise ValueError(str(errors))


def resolve_fragments(value,description,validation_mode='strict'):
    if not isinstance(value,dict) or not isinstance(value.get('fragments'),list):raise ValueError('fragments must be an array')
    resolved=[]
    for i,row in enumerate(value['fragments']):
        if not isinstance(row,dict) or not isinstance(row.get('quote'),str) or not row['quote'].strip():continue
        for key,expected in [('patch_id',description['image']['patch_id']),('description_id',description['description_id']),('observation_id',description['description_id']),('case_id',description.get('case_id',description['image'].get('case_id')))]:
            if key in row and expected is not None and row[key]!=expected:raise L1ValidationError('Fragment source binding mismatch: '+key)
        category=row.get('category')
        extra={} if category in list(CATEGORIES)+['supplied_background'] else dict(original_category=category)
        resolved.append(dict(row,**extra,category=category if not extra else 'other',fragment_id='FR_'+fingerprint(dict(description_id=description['description_id'],index=i)),
            patch_id=description['image']['patch_id'],observation_id=description['description_id'],consumption_eligible=True))
    return resolved


def bind_classification(value,description,provenance):
    fragments=resolve_fragments(value,description)
    invalid=[dict(index=i,record=r) for i,r in enumerate(value['fragments']) if not isinstance(r,dict) or not isinstance(r.get('quote'),str) or not r['quote'].strip() ]
    bound=dict(schema_version=value.get('schema_version',CLASSIFICATION_VERSION),validation_policy='trusted_extraction_v2',
        description_id=description['description_id'],patch_id=description['image']['patch_id'],formal_sha256=description['formal_sha256'],
        output=value,fragments=fragments,provenance=provenance,confidence=None,
        validation_warnings=([dict(code='invalid_fragment_fields',records=invalid)] if invalid else [])+[dict(code='category_fallback',original_category=f['original_category']) for f in fragments if 'original_category' in f])
    bound['classification_id']='CL_'+fingerprint(bound)
    return bound


def validate_classification(bound,description):
    if bound['patch_id']!=description['image']['patch_id'] or bound['description_id']!=description['description_id']:
        raise L1ValidationError('Classification patch/observation binding mismatch')
    resolve_fragments(dict(fragments=bound['fragments']),description)
    return bound


class FragmentClassifier:
    def __init__(self,backend,max_new_tokens=8000,validation_mode='strict'):self.backend=backend;self.max_new_tokens=int(max_new_tokens);self.cache={};self.validation_mode=validation_mode
    def classify(self,description,directory):
        payload=dict(schema_version=CLASSIFICATION_VERSION,description_id=description['description_id'],
            magnification=description['image']['magnification'],formal_text=description['formal_text'])
        context=description['provenance'].get('observation_context')
        prompt_name='patch_fragment_classifier_context_v2.md' if context is not None else 'patch_fragment_classifier_v1.md'
        if context is not None:
            payload['schema_version']='patch_text_classification_v2'
            payload['supplied_metadata']=context
            payload['metadata_is_visual_evidence']=False
        key=fingerprint(dict(validation_mode=self.validation_mode,description_id=description['description_id'],context=context,prompt=(PROMPT_DIR/prompt_name).read_text(),
            generation_policy=getattr(self.backend,'generation_policy',None),model=getattr(self.backend,'model',None),endpoint=getattr(self.backend,'endpoint',None),policy='trusted_extraction_v2',max_tokens=self.max_new_tokens))
        if key in self.cache:
            validate_classification(self.cache[key],description);return self.cache[key],True
        value,provenance=json_call(self.backend,payload,prompt_name,classification_schema(context is not None),directory,
            self.max_new_tokens,validate=lambda v:resolve_fragments(v,description,self.validation_mode),validation_mode=self.validation_mode)
        if self.validation_mode=='research':provenance['validation_mode']='research'
        bound=bind_classification(value,description,provenance)
        write(Path(directory)/'classification.json',bound)
        self.cache[key]=bound;return bound,False


def build_classifier(settings,repository_root):
    from adenoma_agent.agentflow.planning_transport import DeepSeekAPIPlanningBackend
    config=settings.get('fragment_classification') or {}
    key=Path(config.get('api_key_file','configs/agentflow/deepseek_api_key.txt'))
    if not key.is_absolute():key=Path(repository_root)/key
    backend=DeepSeekAPIPlanningBackend(api_key_file=str(key),model=config.get('model','deepseek-flash'),
        endpoint=config.get('endpoint','https://api.deepseek.com/chat/completions'),timeout_seconds=float(config.get('timeout_seconds',180)),
        temperature=0,json_mode=True,thinking_type='disabled')
    return FragmentClassifier(backend,max_new_tokens=config.get('max_new_tokens',8000),validation_mode=settings.get('validation_mode','strict'))
