from adenoma_agent.agentflow.contracts.validation import L1ValidationError
"""Research-only evidence interpretation; code owns eligibility and contributions."""
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

from adenoma_agent.agentflow.contracts.domain import EvidenceEffect
from .normalization import stable_id

RESEARCH_POLICY = {
    'version': 'chief_evidence_research_v1',
    'strength_contributions': {'none': 0.0, 'limited': 0.10, 'moderate': 0.18, 'strong': 0.20},
    'clinical_validation_status': 'unavailable',
    'scope': 'sampled_regions',
}
SYSTEM_PROMPT = '''Assess only the supplied validated evidence and assessments for research.
Return one unwrapped JSON object with exactly assessment_id, evidence_assessments,
unresolved_questions, assessment_status. assessment_id must equal the supplied input_id;
assessment_status must be completed (code alone validates). Use short rationale, at most one net row per assessment and candidate. Each evidence_assessments item has exactly:
assessment_id, evidence_ids, hypothesis_id, feature_id, direction, strength, scope,
rationale, limitations. Reference one eligible assessment and its actual evidence IDs.
Directions: support, oppose, neutral, insufficient. Strength: none, limited, moderate,
strong. Scope must equal the supplied assessment scope. Do not assess fixed mappings,
use dysplasia for subtype, turn local absence into global negative evidence, change
measurements or denominators, invent evidence, or output diagnosis, label, ranking,
contribution or confidence. Hierarchical ratios are patch-count fractions, never areas.
Uncertainty and insufficient evidence are valid outcomes. Do not look at images.'''


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


from adenoma_agent.agentflow.contracts.json_io import strict_json


def fixed_mapping_applies(assessment, knowledge_base):
    from .mapping import target_relations
    return bool(target_relations(assessment))


class ChiefEvidenceAssessor:
    def __init__(self, backend, output_dir, max_new_tokens=8000, max_attempts=2):
        self.backend = backend
        self.output_dir = Path(output_dir)
        self.max_new_tokens = max_new_tokens
        self.max_attempts = 1
        self.cache = {}
        self.last_result = None

    def assess(self, state, records, assessments, knowledge_base):
        eligible = [a for a in assessments if not fixed_mapping_applies(a, knowledge_base)]
        eligible_ids = {eid for a in eligible for eid in a.evidence_ids}
        # Use a bounded projection, never the full WSI context or raw model text.
        def row(record):
            return {'evidence_id': record.evidence_id, 'feature': record.feature,
                    'status': record.status, 'quality': record.quality,
                    'confidence': record.confidence, 'scope': record.metadata.get('scope', 'sampled_regions'),
                    'evidence_text': record.metadata.get('evidence_text'),
                    'limitations': list(record.limitations),
                    'morphological_definition': record.metadata.get('morphological_definition'),
                    'roi_id': record.roi_id, 'source_version': record.source_version,
                    'provenance': {k: record.metadata.get(k) for k in
                        ('observation_id', 'image_sha256', 'mapping_status', 'protocol_id', 'evidence_group', 'backend_provenance')}}
        def assessment_view(assessment):
            value = assessment.to_dict()
            components = value['components']
            value['components'] = {k: components[k] for k in (
                'counts', 'proportions', 'denominator', 'protocol_id', 'schema_version',
                'proportions_all_classified', 'conventional_internal_proportions',
                'conventional_denominator', 'measurement_basis', 'coverage',
                'conventional_composition_status') if k in components}
            value['components']['source_measurement_sha256'] = digest(components)
            if 'provenance' in components:
                value['components']['protocol_provenance'] = {k: components['provenance'][k]
                    for k in ('protocol_id', 'schema_version', 'threshold', 'comparison',
                              'weights_sha256', 'preprocessing', 'prototype_config_sha256')
                    if k in components['provenance']}
            value['metadata'] = {k: value['metadata'][k] for k in (
                'assessment_key', 'protocol_id', 'diagnostic_valid', 'mapping_status',
                'diagnostic_mapping_status', 'validity') if k in value['metadata']}
            value['provenance'] = {'source_sha256': digest(value.get('provenance', {}))}
            return value
        subtype = [r for r in records if r.metadata.get('evidence_group', 'subtype_evidence') == 'subtype_evidence'
                   and r.evidence_id in eligible_ids]
        payload = {'subtype_evidence': [row(r) for r in subtype if r.evidence_type == 'reviewer_evidence'],
                   'dysplasia_evidence': [],
                   'unmapped_descriptive_evidence': [],
                   'ratio_measurements': [],
                   'assessment_context': [assessment_view(a) for a in eligible],
                   'policy': dict(RESEARCH_POLICY, prompt_hash=digest(SYSTEM_PROMPT)),
                   'candidate_hypotheses': list(state.candidate_hypothesis_ids),
                   'candidate_names': {h.hypothesis_id: h.subtype for h in state.hypotheses if h.hypothesis_id in state.candidate_hypothesis_ids},
                   'generation_identity': {'budget': self.max_new_tokens, 'attempts': self.max_attempts,
                       'strategy': 'bounded_retry_v1', 'model': getattr(self.backend, 'model', None),
                       'thinking': getattr(self.backend, 'thinking_type', None),
                       'reasoning_effort': getattr(self.backend, 'reasoning_effort', None)}}
        payload['input_id'] = digest(payload)
        key = payload['input_id']
        directory = self.output_dir / 'stage5_chief' / 'evidence_assessment' / key
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'request.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
        if key in self.cache and self.cache[key].get('assessment_status') == 'validated':
            result = self.cache[key]
        else:
            try:
                saved_output = directory / 'model_output.txt'
                if saved_output.exists():
                    generation_path = directory / 'generation.json'
                    generation = strict_json(generation_path.read_text(encoding='utf-8'))
                    body = saved_output.read_text(encoding='utf-8')
                    if generation.get('raw_sha256') != hashlib.sha256(body.encode('utf-8')).hexdigest():
                        raise ValueError('Saved Chief assessment raw hash mismatch')
                    if generation.get('finish_reason') in ('length', 'max_tokens', 'content_filter'):
                        raise ValueError('Saved Chief evidence assessment generation was incomplete')
                    raw = strict_json(body)
                elif not eligible:
                    raw = {'assessment_id': key, 'evidence_assessments': [], 'unresolved_questions': [], 'assessment_status': 'validated'}
                else:
                    messages = [{'role': 'system', 'content': SYSTEM_PROMPT},
                                {'role': 'user', 'content': json.dumps(payload, allow_nan=False)}]
                    last_error = None
                    for attempt in range(1, self.max_attempts + 1):
                        attempt_number = 1
                        while (directory / ('attempt_%02d' % attempt_number)).exists():
                            attempt_number += 1
                        attempt_dir = directory / ('attempt_%02d' % attempt_number)
                        attempt_dir.mkdir(parents=True, exist_ok=True)
                        from .generation import save_request, save_completion
                        save_request(attempt_dir, messages, {'max_new_tokens': self.max_new_tokens})
                        completion = self.backend.generate(messages, 'stage5_evidence_' + key + '_a%02d' % attempt,
                                                           attempt_dir, {'max_new_tokens': self.max_new_tokens})
                        save_completion(attempt_dir, completion)
                        body = completion.answer()
                        finish = getattr(completion, 'finish_reason', None)
                        (attempt_dir / 'generation.json').write_text(json.dumps({'finish_reason': finish,
                            'raw_sha256': hashlib.sha256(body.encode('utf-8')).hexdigest(),
                            'generation_config': {'max_new_tokens': self.max_new_tokens},
                            'attempt': attempt}), encoding='utf-8')
                        (attempt_dir / 'model_output.txt').write_text(body, encoding='utf-8')
                        try:
                            raw = strict_json(body)
                            candidate = self.validate(raw, payload, eligible, subtype)
                            if candidate.get('assessment_status') == 'validated':
                                (directory / 'model_output.txt').write_text(body, encoding='utf-8')
                                (directory / 'generation.json').write_text(json.dumps({'finish_reason': finish, 'raw_sha256': hashlib.sha256(body.encode('utf-8')).hexdigest()}))
                                (attempt_dir / 'validation.json').write_text(json.dumps(candidate))
                                break
                            raise ValueError('; '.join(candidate.get('errors', ())) or 'contract validation failed')
                        except L1ValidationError:raise
                        except Exception as exc:
                            last_error = str(exc)
                            (attempt_dir / 'validation.json').write_text(json.dumps({'errors': [last_error]}))
                            if attempt == self.max_attempts:
                                if 'candidate' in locals() and candidate.get('assessment_status') == 'validation_failed':
                                    raw = {'__validation_failure': candidate}
                                    break
                                raise ValueError(last_error)
                            messages.insert(-1, {'role': 'user', 'content': 'Previous attempt failed: %s. Return one concise complete JSON object.' % last_error})
                result = raw['__validation_failure'] if isinstance(raw, dict) and '__validation_failure' in raw else self.validate(raw, payload, eligible, subtype)
            except L1ValidationError:raise
            except Exception as exc:
                result = {'assessment_status': 'generation_failed', 'evidence_assessments': [], 'errors': [str(exc)]}
            if result.get('assessment_status') == 'validated':
                self.cache[key] = result
        self.last_result = dict(result, input_id=key, policy_hash=digest(RESEARCH_POLICY))
        (directory / 'validation.json').write_text(json.dumps(self.last_result, indent=2), encoding='utf-8')
        effects = self.effects(result, eligible, key)
        inferred = {e.metadata['assessment_id'] for e in effects}
        return tuple(replace(a, metadata=dict(a.metadata, diagnostic_mapping_status='chief_inferred',
                         clinical_validation_status='unavailable')) if a.assessment_id in inferred else a
                     for a in assessments), effects

    @staticmethod
    def validate(raw, payload, assessments, records):
        from ..stage1_hypothesis.dsmil import CLASS_TO_HYPOTHESIS,MORPHOLOGY_HYPOTHESES
        if not isinstance(raw,dict) or not isinstance(raw.get('evidence_assessments'),list):
            return dict(assessment_status='validation_failed',evidence_assessments=[],errors=['Missing assessment records'])
        if raw.get('assessment_id')!=payload['input_id']:
            return dict(assessment_status='validation_failed',evidence_assessments=[],errors=['Assessment source identity mismatch'])
        by_id={a.assessment_id:a for a in assessments};latest={}
        for item in raw['evidence_assessments']:
            if not isinstance(item,dict) or item.get('assessment_id') not in by_id:
                return dict(assessment_status='validation_failed',evidence_assessments=[],errors=['Unknown assessment source'])
            hypothesis=CLASS_TO_HYPOTHESIS.get(item.get('hypothesis_id'),item.get('hypothesis_id'))
            direction={'conflict':'oppose','not_observed':'neutral'}.get(item.get('direction'),item.get('direction'))
            if hypothesis not in MORPHOLOGY_HYPOTHESES or direction not in ('support','oppose','neutral','insufficient'):
                return dict(assessment_status='validation_failed',evidence_assessments=[],errors=['Invalid diagnostic target or stance'])
            a=by_id[item['assessment_id']]
            row=dict(item,hypothesis_id=hypothesis,direction=direction)
            row.setdefault('evidence_ids',list(a.evidence_ids));row.setdefault('feature_id',a.feature or a.metadata['assessment_key'])
            row.setdefault('scope',a.scope);row.setdefault('strength','moderate');row.setdefault('rationale','');row.setdefault('limitations',[])
            latest[(a.assessment_id,hypothesis)]=row
        return dict(raw,assessment_status='validated',evidence_assessments=list(latest.values()),
            unresolved_questions=[str(v) for v in raw.get('unresolved_questions',[])] if isinstance(raw.get('unresolved_questions',[]),list) else [str(raw['unresolved_questions'])],errors=[])

    @staticmethod
    def effects(result, assessments, key):
        if result['assessment_status'] != 'validated':
            return ()
        by_id = {a.assessment_id: a for a in assessments}
        output = []
        for item in result['evidence_assessments']:
            if item['direction'] in ('neutral', 'insufficient'):
                continue
            a = by_id[item['assessment_id']]
            strength=item['strength']
            weight=RESEARCH_POLICY['strength_contributions'].get(strength,1.0) if isinstance(strength,str) else strength
            if type(weight) not in (int,float) or not math.isfinite(weight) or weight<0:raise L1ValidationError('Invalid inferred score weight')
            if weight <= 0:
                continue
            output.append(EvidenceEffect(
                effect_id=stable_id('CHIEF_EFFECT', (key, a.assessment_id, item['hypothesis_id'])),
                evidence_id=a.assessment_id, hypothesis_id=item['hypothesis_id'], feature_id=item['feature_id'],
                direction=item['direction'], sign=1 if item['direction'] == 'support' else -1,
                diagnostic_weight=weight, confidence=1.0, quality=1.0, independence=1.0,
                kb_rule_id=RESEARCH_POLICY['version'], metadata={
                    'assessment_id': a.assessment_id, 'assessment_key': a.metadata['assessment_key'],
                    'source_evidence_ids': list(a.evidence_ids), 'witness_evidence_ids': item['evidence_ids'],
                    'source': 'chief_inferred', 'mapping_status': 'research_inferred',
                    'clinical_validation_status': 'unavailable', 'scope': a.scope,
                    'validity': a.metadata.get('validity', {}), 'rationale': item['rationale'],
                    'limitations': item['limitations'], 'chief_assessment_ref': key,
                    'policy_version': RESEARCH_POLICY['version'], 'policy_hash': digest(RESEARCH_POLICY),
                    'mapping_rule_version': RESEARCH_POLICY['version'],
                    'evidence_group': 'subtype_evidence', 'diagnostic_valid': False}))
        return tuple(output)
