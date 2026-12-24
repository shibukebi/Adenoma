"""Versioned natural-language observation and source-bound text extraction."""
import hashlib
import json
import re
from pathlib import Path
from adenoma_agent.agentflow.contracts.domain import ReviewerObservation, ReviewerFinding

VALIDATION_POLICY = 'structure_source_identity_v2'
OBS_VERSION = 'reviewer_observation_v2'
INPUT_VERSION = 'morphology_text_input_v1'
OUTPUT_VERSION = 'morphology_text_extraction_v1'
PROMPT_DIR = Path(__file__).resolve().parents[6] / 'projects/agentflow/prompts'


class NarrativeFailure(ValueError):
    def __init__(self, stage, message):
        self.stage = stage
        super().__init__(message)


def digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def strict_json(text):
    def pairs(values):
        out = {}
        for k, v in values:
            if k in out: raise ValueError('Duplicate JSON key: ' + k)
            out[k] = v
        return out
    def invalid(v): raise ValueError('Invalid JSON constant: ' + v)
    import math
    def number(v):
        result = float(v)
        if not math.isfinite(result): raise ValueError('Non-finite JSON number')
        return result
    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid, parse_float=number)


def task_projection(request):
    """Explicit allowlist: no IDs, hashes, paths, MIL, ranks or expected effects."""
    value = request.model_input
    requirements = value.get('task_requirements') or {}
    observation = requirements.get('observation_requirements') or {}
    return dict(target_features=list(request.target_features), observation_goal=value.get('observation_goal'),
        morphological_definition=value.get('morphological_definition'), primary_magnification=request.primary_roi.scale,
        anatomical_context=requirements.get('anatomical_context') or observation.get('required_anatomical_context'),
        requires_intact_architecture=observation.get('requires_intact_architecture'),
        context_views=[dict(role=v['view_role'],magnification=v['roi']['magnification']) for v in value.get('context_views',())])


def observer_prompt(request):
    return 'OBSERVATION TASK:\n' + json.dumps(task_projection(request), ensure_ascii=False) + '\nDescribe what is visible in natural language, including any limits of this local view.'


DIAGNOSIS = re.compile(r'\b(?:adenoma|adenocarcinoma|carcinoma|sessile serrated lesion|hyperplastic polyp|ssl|ssld|tsa|tsad|tad|tvad|final diagnosis|diagnostic of|diagnostic criteria|pathognomonic|hallmark|non-neoplastic process|neoplastic process|benign|helps exclude|further[^.]*evaluation|would be needed|recommend|next action)\b|腺瘤|腺癌|最终诊断|建议进一步',re.I)
NEGATIVE = re.compile(r'\b(?:absent|not (?:seen|identified|observed|present|evident)|no\b)\b|未见|不存在',re.I)
POSITIVE = re.compile(r'\b(?:present|visible|identified|observed|seen|shows|show|exhibit|exhibits|display|displays|demonstrates|demonstrate)\b|可见|存在',re.I)
UNCERTAIN = re.compile(r'\b(?:uncertain|cannot (?:determine|establish|exclude)|may|might|possible|insufficient|equivocal)\b|不确定|不能确定|无法判断|可能',re.I)
UNEVALUABLE = re.compile(r'\b(?:not evaluable|cannot (?:assess|evaluate)|unassessable)\b|不可评估|无法评估',re.I)


def formal_description(raw):
    """Never use thought text as observation; refuse legacy JSON and diagnoses."""
    if not isinstance(raw,str) or not raw.strip(): raise NarrativeFailure('image_observation','Empty VLM description')
    start = 0
    if '<think>' in raw:
        if raw.count('<think>') != 1 or raw.count('</think>') != 1 or raw.index('</think>') < raw.index('<think>'):
            raise NarrativeFailure('image_observation','Unclosed or ambiguous reasoning segment')
        if raw[:raw.index('<think>')].strip(): raise NarrativeFailure('image_observation','Ambiguous formal description')
        start = raw.index('</think>') + len('</think>')
    elif '</think>' in raw: raise NarrativeFailure('image_observation','Orphan reasoning delimiter')
    value = raw[start:].strip()
    if value.startswith('<answer>'):
        if value.count('<answer>') != 1 or value.count('</answer>') != 1 or value[value.index('</answer>')+9:].strip():
            raise NarrativeFailure('image_observation','Ambiguous answer boundaries')
        value = value[8:value.index('</answer>')].strip()
    if not value or '<think>' in value or '</answer>' in value or value.startswith(('{','[','```')):
        raise NarrativeFailure('image_observation','No unambiguous natural-language formal description')
    offset = raw.index(value,start)
    # Exclude whole diagnostic/action sentences; whitespace masks preserve raw
    # character offsets. Only direct descriptive sentences go to the extractor.
    masked = list(value)
    for segment in re.finditer(r'[^.!?。！？\n]+[.!?。！？]?',value):
        if DIAGNOSIS.search(segment.group()):
            masked[segment.start():segment.end()] = ' ' * (segment.end()-segment.start())
    formal = ''.join(masked)
    if not formal.strip(): raise NarrativeFailure('final_validation','No non-diagnostic formal observation remains')
    return formal, offset


def extraction_schema(targets):
    def obj(props):return dict(type='object',properties=props,required=list(props),additionalProperties=False)
    def nullable(enum=None):
        return dict(type=['string','null'], **({'enum':[None]+list(enum)} if enum else {}))
    row = obj(dict(feature_id=dict(type='string',enum=list(targets)),coverage=dict(enum=['covered','not_covered']),
        status=nullable(['present','absent','uncertain','not_evaluable']),
        evaluability=nullable(['adequate','limited','not_evaluable']),scope=nullable(['roi_local','roi_overview']),
        assertion_quote=nullable(),evaluability_quote=nullable(),scope_quote=nullable(),
        limitations=dict(type='array',items=dict(type='string',minLength=1))))
    return obj(dict(schema_version=dict(const=OUTPUT_VERSION),targets=dict(type='array',minItems=len(targets),maxItems=len(targets),items=row),
                    contradictions=dict(type='array',items=dict(type='string',minLength=1)),
                    limitations=dict(type='array',items=dict(type='string',minLength=1))))


def validate_extraction(value, payload):
    import jsonschema
    jsonschema.Draft202012Validator(extraction_schema(payload['task']['target_features'])).validate(value)
    source = payload['description']
    seen = set()
    for row in value['targets']:
        if row['feature_id'] in seen: raise NarrativeFailure('final_validation','Duplicate target')
        seen.add(row['feature_id'])
        for field in ('assertion_quote','evaluability_quote','scope_quote'):
            quote = row[field]
            if quote is not None and (not quote.strip() or quote not in source):
                raise NarrativeFailure('final_validation','Invented quote: ' + field)
        for quote in row['limitations']:
            if not quote.strip() or quote not in source:raise NarrativeFailure('final_validation','Invented limitation quote')
        if row['coverage']=='not_covered':
            if any(row[k] is not None for k in ('status','evaluability','scope','assertion_quote','evaluability_quote','scope_quote')) or row['limitations']:
                raise NarrativeFailure('final_validation','Uncovered target cannot carry an observation')
            continue
        quote = row['assertion_quote']
        if not quote or not row['status']:raise NarrativeFailure('final_validation','Covered finding requires an explicit source assertion')
        if row['evaluability'] is not None and not row['evaluability_quote']:
            raise NarrativeFailure('final_validation','Evaluability requires a nonempty quote')
        if row['scope'] is not None and not row['scope_quote']:
            raise NarrativeFailure('final_validation','Scope requires a nonempty quote')
        if row['status']=='absent' and row['evaluability']!='adequate':
            raise NarrativeFailure('final_validation','Local absence requires adequate evaluability and quote')
        if (row['status']=='not_evaluable') != (row['evaluability']=='not_evaluable'):
            raise NarrativeFailure('final_validation','Not evaluable status and evaluability must agree')
    for quote in value['contradictions']+value['limitations']:
        if not quote.strip() or quote not in source:raise NarrativeFailure('final_validation','Invented source quote')
    return value


def extraction_warnings(value, source):
    """Lexical hints only; these do not establish semantic support."""
    warnings = []
    def warn(code, feature_id, quotes, reason):
        warnings.append(dict(code=code, feature_id=feature_id, quotes=quotes, reason=reason))
    for row in value['targets']:
        if row['coverage'] != 'covered':
            continue
        feature, quote = row['feature_id'], row['assertion_quote']
        status = row['status']
        patterns = {'present': POSITIVE, 'absent': NEGATIVE, 'uncertain': UNCERTAIN, 'not_evaluable': UNEVALUABLE}
        if not patterns[status].search(quote) or (status=='present' and (NEGATIVE.search(quote) or UNCERTAIN.search(quote))):
            warn('status_requires_review',feature,[quote],'Lexical status hint is ambiguous; semantic support has not been verified')
        ev = row['evaluability_quote']
        if ev and not re.search(r'adequate|evaluable|limited|insufficient|reliable evaluation|可评估|充分|有限|不足',ev,re.I):
            warn('evaluability_requires_review',feature,[ev],'Evaluability wording requires semantic review')
        scope = row['scope_quote']
        if (row['scope']=='roi_overview' and not re.search(r'overview|全景|低倍',scope or '',re.I)) or re.search(r'whole.slide|全片',quote+' '+(scope or ''),re.I):
            warn('scope_requires_review',feature,[q for q in (quote,scope) if q],'Possible scope expansion requires review')
        terms = feature.replace('_',' ')
        sentences = [s.strip() for s in re.split(r'[.。\n]',source) if terms.lower() in s.lower()]
        if any(NEGATIVE.search(s) for s in sentences) and any(POSITIVE.search(s) and not NEGATIVE.search(s) for s in sentences):
            warn('contradiction_requires_review',feature,sentences,'Possible conflicting source assertions; no automatic resolution')
    if value['contradictions']:
        warn('contradiction_requires_review',None,list(value['contradictions']),'Extractor reported contradictions; original quotes retained without adjudication')
    return warnings


def bind_observation(value, request, raw, formal, offset):
    from .reviewer import _reviewer_observation_from_payload
    warnings = extraction_warnings(value, formal)
    coverage, findings = [], []
    for row in value['targets']:
        coverage.append(dict(feature_id=row['feature_id'],coverage=row['coverage']))
        if row['coverage']=='not_covered':continue
        findings.append(dict(feature_id=row['feature_id'],status=row['status'],status_confidence=None,
            feature_evaluability=row['evaluability'],scope=row['scope'],evidence_text=row['assertion_quote'],limitations=row['limitations']))
    citations = []
    for row in value['targets']:
        for field in ('assertion_quote','evaluability_quote','scope_quote'):
            if row[field] is not None:
                pos = formal.index(row[field]) + offset
                citations.append(dict(feature_id=row['feature_id'],field=field,quote=row[field],start=pos,end=pos+len(row[field])))
    observation = _reviewer_observation_from_payload(dict(schema_version=OBS_VERSION,
        observation_id='OBS_TEXT_' + digest(request.request_id+'|'+raw)[:24],request_id=request.request_id,
        reviewer=request.reviewer,task_profile=request.task_profile,primary_roi_id=request.primary_roi.roi_id,
        primary_magnification=request.primary_roi.scale,target_features=list(request.target_features),findings=findings,
        incidental_findings=[],quality=dict(overall_evaluability=None,status_confidence=None,adequate_for_requested_features=None,limitations=[]),
        overall_evidence_strength=dict(level='unavailable',score=None),limitations=value['limitations'],does_not_decide_final_diagnosis=True),
        request,model_version='unavailable',prompt_version='narrative_then_structure_v1')
    from dataclasses import replace
    return replace(observation,target_coverage=tuple(coverage),source_description=dict(raw_sha256=digest(raw),formal_sha256=digest(formal),
        raw_text=raw,citations=citations,extraction=value,validation_policy=VALIDATION_POLICY,
        validation_meaning='structure_and_quote_provenance_only',warnings=warnings,requires_review=bool(warnings),policy='descriptive_only_no_numeric_scoring',structuring_contract=OUTPUT_VERSION))


class TextStructurer:
    def __init__(self, backend, max_new_tokens=3000, max_attempts=2):
        self.backend = backend
        self.max_new_tokens = int(max_new_tokens)
        self.max_attempts = min(2,max(1,int(max_attempts)))

    def structure(self, raw, request, directory):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        def save(name,obj): (directory/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        try:formal,offset=formal_description(raw)
        except NarrativeFailure as exc:
            save('validation.json',dict(stage=exc.stage,status='failed',error=str(exc)))
            raise
        original_formal = raw[offset:offset+len(formal)]
        excluded = []
        if offset:
            excluded.append(dict(kind='excluded_prefix_or_reasoning',start=0,end=offset))
        for segment in re.finditer(r'[^.!?。！？\n]+[.!?。！？]?',original_formal):
            if DIAGNOSIS.search(segment.group()):
                excluded.append(dict(kind='excluded_diagnostic_or_action_sentence',quote=segment.group(),
                                     start=offset+segment.start(),end=offset+segment.end()))
        save('source_filter.json',dict(raw_sha256=digest(raw),formal_sha256=digest(formal),excluded_segments=excluded))
        payload=dict(schema_version=INPUT_VERSION,task=task_projection(request),description=formal)
        import jsonschema
        schema_path = PROMPT_DIR.parents[2] / 'docs/model/contracts/schemas/morphology_text_input_v1.schema.json'
        jsonschema.Draft202012Validator(json.loads(schema_path.read_text())).validate(payload)
        prompt=(PROMPT_DIR/'morphology_text_structurer_v1.md').read_text(encoding='utf-8')
        save('input.json',payload);save('schema.json',extraction_schema(request.target_features))
        messages=[dict(role='system',content=prompt+'\nOUTPUT JSON SCHEMA:\n'+json.dumps(extraction_schema(request.target_features))),
                  dict(role='user',content=json.dumps(payload,ensure_ascii=False))]
        save('request.json',dict(messages=messages,prompt_sha256=digest(prompt),constrained_decoding='unavailable',
            generation_policy=getattr(self.backend,'generation_policy',None),json_mode=getattr(self.backend,'json_mode','unavailable'),backend_model=getattr(self.backend,'model','unavailable')))
        errors=[]
        for attempt in range(1,self.max_attempts+1):
            path=directory/('attempt_%02d'%attempt);path.mkdir(exist_ok=False)
            (path/'request.json').write_text(json.dumps(messages,ensure_ascii=False),encoding='utf-8')
            stage='structuring'
            try:
                if self.backend is None:raise RuntimeError('Text structuring backend unavailable')
                completion=self.backend.generate(messages,'stage4_text_'+request.request_id+'_%d'%attempt,path,{'max_new_tokens':self.max_new_tokens})
                text=completion.answer();(path/'model_output.txt').write_text(text,encoding='utf-8')
                (path/'generation.json').write_text(json.dumps(dict(finish_reason=getattr(completion,'finish_reason',None) or 'unavailable',
                    usage=getattr(completion,'usage',None) or 'unavailable',model_id=getattr(completion,'model_id',None) or 'unavailable')),encoding='utf-8')
                if getattr(completion,'finish_reason',None) in ('length','max_tokens','content_filter'):raise ValueError('Incomplete structuring generation')
                value=strict_json(text);(path/'parsed.json').write_text(json.dumps(value,ensure_ascii=False),encoding='utf-8')
                stage='final_validation';validate_extraction(value,payload)
                observation=bind_observation(value,request,raw,formal,offset)
                save('extraction.json',value);save('observation.json',observation.to_dict())
                save('validation.json',dict(status='validated',meaning='structure_and_quote_provenance_only',validation_policy=VALIDATION_POLICY,
                    warnings=observation.source_description['warnings'],requires_review=observation.source_description['requires_review'],image_correctness='unavailable',
                    target_coverage=list(observation.target_coverage)))
                return observation
            except Exception as exc:
                errors.append(dict(attempt=attempt,stage=stage,error=str(exc)))
                (path/'validation.json').write_text(json.dumps(errors[-1],ensure_ascii=False),encoding='utf-8')
                messages.append(dict(role='user',content='Extraction failed: '+str(exc)+'. Extract only source-supported information; do not add observations.'))
        save('validation.json',dict(status='failed',errors=errors))
        raise NarrativeFailure(errors[-1]['stage'],errors[-1]['error'])


def validate_observation(request, observation):
    """Recheck source support and identity also at the Stage 5 boundary."""
    source=observation.source_description
    if source.get('validation_policy') != VALIDATION_POLICY:
        raise NarrativeFailure('final_validation','Historical validation policy requires its original validator')
    raw=source.get('raw_text','')
    formal,offset=formal_description(raw)
    if source.get('raw_sha256')!=digest(raw) or source.get('formal_sha256')!=digest(formal):
        raise NarrativeFailure('final_validation','Description hash mismatch')
    value=source.get('extraction')
    validate_extraction(value,dict(task=task_projection(request),description=formal))
    expected=bind_observation(value,request,raw,formal,offset)
    if expected.to_dict()!=observation.to_dict():
        raise NarrativeFailure('final_validation','Observation identity, source quotes or extracted values were overwritten')


def build_structurer(config, repository_root):
    """Reuse the project's raw text transport, with an explicit independent config."""
    from adenoma_agent.agentflow.planning_transport import DeepSeekAPIPlanningBackend
    settings = config.get('text_structuring') or {}
    if settings.get('backend', 'deepseek_api') != 'deepseek_api':
        raise ValueError('Unsupported Stage 4 text structuring backend')
    keyfile = settings.get('api_key_file')
    key = None
    if keyfile:
        path = Path(keyfile)
        path = path if path.is_absolute() else Path(repository_root)/path
        if path.exists():key=path.read_text().strip()
    backend=DeepSeekAPIPlanningBackend(api_key=key,model=settings.get('model','deepseek-flash'),
        endpoint=settings.get('endpoint','https://api.deepseek.com/chat/completions'),
        timeout_seconds=float(settings.get('timeout_seconds',180)),temperature=0,
        json_mode=True,thinking_type=settings.get('thinking_type','disabled'))
    return TextStructurer(backend,max_new_tokens=settings.get('max_new_tokens',3000),max_attempts=settings.get('max_attempts',2))
