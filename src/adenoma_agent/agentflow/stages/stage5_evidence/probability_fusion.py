"""One-pass eleven-class fusion. Explanations are preserved, never gated."""
import json
import math
from dataclasses import replace
from pathlib import Path
from ..stage1_hypothesis.dsmil import DSMIL_CLASS_LABELS
from .chief_assessment import strict_json
from .generation import save_request, save_completion
from adenoma_agent.agentflow.contracts.validation import AUDIT_FIELDS, VALIDATION_POLICY, L1ValidationError, validation_mode as check_mode

VERSION = 'stage5_probability_fusion_v1'
SCORE_VERSION = 'stage5_score_fusion_v2'
NORMALIZATION_METHOD = 'max_scale_fsum_v1'
RESULT_VERSION = 'stage5_normalized_fusion_result_v2'
PAYLOAD_POLICY = 'composition_summary_with_source_ids_v1'


def composition_summary(composition):
    """Keep denominators, QC and source identity; raw patch rows stay in the ledger."""
    summary = {k: v for k, v in composition.items() if k != 'predictions'}
    if 'predictions' in composition:
        summary['source_patch_ids'] = [x.get('patch_id') for x in composition['predictions']]
    return summary


def aggregate_summary(aggregate):
    payload = aggregate.to_dict()
    if payload.get('assessment_type') == 'COMPOSITIONAL_RATIO':
        payload = dict(payload)
        if isinstance(payload.get('components'), dict):
            payload['components'] = composition_summary(payload['components'])
        metadata = dict(payload.get('metadata') or {})
        if isinstance(metadata.get('composition'), dict):
            metadata['composition'] = composition_summary(metadata['composition'])
        payload['metadata'] = metadata
    return payload


def validate_probabilities(value):
    if not isinstance(value,dict) or set(value)!=set(DSMIL_CLASS_LABELS):
        raise L1ValidationError('probabilities must cover exactly the eleven MIL classes')
    try:valid=all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for v in value.values())
    except OverflowError:valid=False
    if not valid:raise L1ValidationError('probabilities must be finite numbers in [0,1]')
    total=math.fsum(value.values())
    if abs(total-1)>1e-3:raise L1ValidationError('probability sum outside tolerance')
    return {k:value[k]/total for k in DSMIL_CLASS_LABELS} if abs(total-1)>1e-12 else {k:value[k] for k in DSMIL_CLASS_LABELS}


def normalize_scores(value):
    """Validate before normalizing; the audit sum never drives computation."""
    if not isinstance(value, dict) or set(value) != set(DSMIL_CLASS_LABELS):
        raise ValueError('class_scores must cover exactly the eleven MIL classes')
    try:
        valid = all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in value.values())
    except OverflowError:
        valid = False
    if not valid or not any(v > 0 for v in value.values()):
        raise ValueError('class_scores require finite nonnegative numbers and a positive score')
    raw = {k: value[k] for k in DSMIL_CLASS_LABELS}
    maximum = max(raw.values())
    scaled = {k: v / maximum for k, v in raw.items()}
    denominator = math.fsum(scaled.values())
    probabilities = validate_probabilities({k: v / denominator for k, v in scaled.items()})
    try:
        total = math.fsum(raw.values())
        total_status = 'finite'
    except OverflowError:
        total, total_status = 'not_representable_as_finite_float', 'overflow'
    return probabilities, dict(raw_class_scores=raw, raw_score_sum=total, raw_score_sum_status=total_status,
        normalization_method=NORMALIZATION_METHOD, normalization_policy_version=NORMALIZATION_METHOD,
        scale_max=maximum, scaled_denominator=denominator, calibration_status='uncalibrated',
        result_schema_version=RESULT_VERSION)


def validate_output(result, payload=None, validation_mode=None):
    """Only the numeric vector is validated; all explanation fields stay raw."""
    if not isinstance(result,dict):raise L1ValidationError('Fusion must be a JSON object')
    if payload and result.get('case_id',payload.get('case_id'))!=payload.get('case_id'):raise L1ValidationError('Fusion case binding mismatch')
    validate_probabilities(result.get('probabilities'))
    return result


def validate_score_output(result,payload=None,validation_mode=None):
    if not isinstance(result,dict):raise L1ValidationError('Fusion must be a JSON object')
    if payload and result.get('case_id',payload.get('case_id'))!=payload.get('case_id'):raise L1ValidationError('Fusion case binding mismatch')
    return normalize_scores(result.get('class_scores'))


def build_payload(case_id, state, snapshot, mil_probabilities):
    if getattr(state,'case_id',case_id)!=case_id or getattr(snapshot,'case_id',case_id)!=case_id:raise L1ValidationError('Fusion case binding mismatch')
    if any(getattr(r,'case_id',case_id)!=case_id for r in snapshot.records):raise L1ValidationError('Evidence case binding mismatch')
    mil = validate_probabilities(mil_probabilities)
    from .aggregation import is_assessment
    rows = []
    from .normalization import EvidenceNormalizer
    for r in EvidenceNormalizer().normalize(snapshot.records).records:
        if not is_assessment(r):continue
        row = {k: v for k, v in r.to_dict().items() if k in (
            'evidence_id', 'evidence_type', 'feature', 'status', 'value', 'quality', 'confidence',
            'feature_evaluability', 'source', 'source_version', 'roi_id', 'patch_id', 'level0_bbox', 'limitations')}
        row['scope'] = r.metadata.get('observation_scope') or 'reviewed_tissue'
        from .planning_context import absence_significance
        significance = absence_significance(r.metadata)
        if significance is not None:
            row['absence_significance'] = significance
        row['provenance'] = {k: v for k, v in r.metadata.items() if k in (
            'protocol_id', 'evidence_group', 'source_evidence_ids', 'reused_from_evidence_ids',
            'observation_id', 'measurement_id', 'source_patch_ids', 'review_status')}
        for key in ('ratio_definition', 'hypotheses_mapping'):
            if r.metadata.get(key):
                row[key] = r.metadata[key]
        composition = r.metadata.get('composition')
        if isinstance(composition, dict):
            row['measurement'] = composition_summary(composition)
        rows.append(row)
    ids = {r['evidence_id'] for r in rows}
    aggregates = [aggregate_summary(a) for a in state.assessment_results]
    from .target_assessment import fusion_inputs
    target_assessments,target_limits=fusion_inputs(state)
    return dict(schema_version=VERSION, case_id=case_id, class_order=list(DSMIL_CLASS_LABELS),
                target_assessments=target_assessments,target_assessment_limitations=target_limits,
                source_dependence_policy='One source chain, not independent patch/target likelihoods; match image hashes across groups and measurements', 
                mil_probabilities=mil, evidence=rows, aggregates=aggregates,
                limitations=['Observations are bounded by recorded scope; shared sources are correlated, not independent votes.'])


def fuse(agent, *, case_id, state, snapshot, output_dir, mil_probabilities, score_mode=False, validation_mode=None):
    mode=check_mode(validation_mode or getattr(agent,'validation_mode','strict'))
    version=SCORE_VERSION if score_mode else VERSION
    directory=Path(output_dir)/'stage5_probability_fusion';directory.mkdir(parents=True,exist_ok=True)
    def save(name,value):
        (directory/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    payload=build_payload(case_id,state,snapshot,mil_probabilities)
    payload['schema_version']=version;save('input.json',payload)
    common=dict(validation_mode=mode,validation_policy=VALIDATION_POLICY,
        input_target_assessment_ids=[r['assessment_id'] for r in payload['target_assessments']],
        limited_target_assessment_ids=[r['assessment_id'] for r in payload['target_assessment_limitations']])
    if not payload['evidence'] and not payload['target_assessments']:
        probs=payload['mil_probabilities']
        result=dict(common,status='available',explanation_status='not_requested',probabilities=probs,
            final_label=max(DSMIL_CLASS_LABELS,key=lambda k:probs[k]),source='mil_only_no_evidence',
            claims=[],limitations=payload['limitations'],attempt_count=0,attempt_errors=[],
            fallback_reason='No extracted evidence or assessment was supplied')
        save('result.json',result);return result
    prompt=Path(__file__).resolve().parents[5]/'projects/agentflow/prompts'/('stage5_score_fusion_v2.md' if score_mode else 'stage5_probability_fusion.md')
    prompt_text=prompt.read_text(encoding='utf-8')
    if payload['target_assessments']:
        prompt_text+='\n'+(prompt.parent/'neutral_target_fusion_relations_v2.md').read_text(encoding='utf-8')
    save('prompt.json',dict(text=prompt_text))
    messages=[dict(role='system',content=prompt_text),dict(role='user',content=json.dumps(payload,ensure_ascii=False))]
    attempt=directory/'attempt_01';attempt.mkdir(exist_ok=False)
    save_request(attempt,messages,dict(max_new_tokens=agent.max_new_tokens))
    try:
        completion=agent.backend.generate(messages,'fusion_'+case_id,attempt,dict(max_new_tokens=agent.max_new_tokens))
        save_completion(attempt,completion);raw=completion.answer()
        (attempt/'model_output.txt').write_text(raw,encoding='utf-8')
        parsed=strict_json(raw)
        if not isinstance(parsed,dict):raise ValueError('Fusion must be a JSON object')
        if parsed.get('case_id',case_id)!=case_id:raise L1ValidationError('Fusion case binding mismatch')
        save('parsed.json',parsed)
        if score_mode:probs,audit=normalize_scores(parsed.get('class_scores'))
        else:
            values=parsed.get('probabilities')
            try:probs,audit=validate_probabilities(values),{}
            except L1ValidationError as original:
                try:probs,_=normalize_scores(values)
                except ValueError:raise original
                audit=dict(raw_probability_values=values,numeric_normalization='nonnegative_proposal_rescaled')
    except (OSError,L1ValidationError):raise
    except Exception as exc:
        result=dict(common,status='unavailable',explanation_status='not_available',probabilities=None,final_label=None,
            source=version,failure_reason=str(exc),attempt_errors=[dict(attempt=1,error=str(exc))],attempt_count=1)
        save('result.json',result);return result
    # Numeric validity alone commits this proposal, irrespective of explanation shape/content.
    result=dict(parsed)
    result.update(common,**audit)
    result.update(status='available',probabilities=probs,final_label=max(DSMIL_CLASS_LABELS,key=lambda k:probs[k]),
        source=version,explanation_status='unvalidated',evidence_validation_status='identity_and_numeric_only',
        proposal_contract_version=version,attempt_count=1,attempt_errors=[],raw_model_output=raw)
    save('locked_numeric.json',dict(probabilities=probs,**audit))
    save('result.json',result)
    (attempt/'validation.json').write_text(json.dumps(dict(status='identity_and_numeric_passed')),encoding='utf-8')
    if score_mode:
        import html
        (directory/'comparison.html').write_text('<meta charset="utf-8"><h1>最终融合</h1><pre>'+html.escape(json.dumps(result,ensure_ascii=False,indent=2))+'</pre>',encoding='utf-8')
    return result


def project_fusion(decision, result):
    prediction = {k: result.get(k) for k in ('status', 'probabilities', 'final_label', 'source', 'failure_reason')}
    prediction.update({k: result[k] for k in ('raw_class_scores', 'raw_score_sum', 'raw_score_sum_status', 'normalization_method', 'normalization_policy_version', 'scale_max', 'scaled_denominator', 'proposal_contract_version', 'result_schema_version', 'evidence_validation_status', 'calibration_status') if k in result})
    prediction.update({k:result[k] for k in AUDIT_FIELDS if k in result})
    prediction.update(status=result.get('status', 'unavailable'), diagnosis=result.get('final_label'))
    if result.get('source')=='mil_only_fallback':
        prediction.update(fallback_reason=result.get('fallback_reason'),limitations=result.get('limitations',[]),
            limited_target_assessment_ids=result.get('limited_target_assessment_ids',[]))
    if prediction['status'] == 'unavailable' and not prediction['failure_reason']:
        prediction['failure_reason'] = result.get('validation_errors') or result.get('error') or 'fusion_not_completed'
    morphology = dict(decision.morphology_result or {})
    morphology['legacy_code_prediction'] = decision.research_prediction or morphology.get('research_prediction')
    morphology['research_prediction'] = prediction
    return replace(decision, research_prediction=prediction, morphology_result=morphology,
                   subtype_interpretation=result,
                   final_label=prediction['final_label'], final_diagnosis=prediction['final_label'],
                   morphology_hypothesis_id=None, output_policy=result.get('source') if result.get('source') == SCORE_VERSION else VERSION,
                   final_label_status='research_probability_fusion' if prediction['status'] == 'available' else 'unavailable')

def read_prediction(decision):
    """Evaluation reader: fusion unavailable must never fall back to legacy Top-3."""
    if decision.get('output_policy') == 'single_pass_global_argmax_v1':
        from .global_argmax import select
        p = decision['research_prediction']
        if p['status'] == 'available':
            label, tied = select(p['scores'], p['score_type'])
            if label != p['morphology_label'] or tied != p['tied_labels']:
                raise ValueError('Global prediction disagrees with scores')
        elif p.get('morphology_label') is not None:
            raise ValueError('Unavailable prediction must have null label')
        if p.get('source') == SCORE_VERSION and p['status'] == 'available':
            expected, audit = normalize_scores(p.get('raw_class_scores'))
            if expected != p['dataset_prediction']['probabilities'] or any(p.get(k) != v for k, v in audit.items()):
                raise ValueError('Persisted normalization audit disagrees with scores')
        return p
    if decision.get('output_policy') in (VERSION, SCORE_VERSION):
        prediction = decision.get('research_prediction')
        if not isinstance(prediction, dict):
            raise ValueError('fusion prediction missing')
        if prediction.get('status') == 'available':
            probabilities = validate_probabilities(prediction.get('probabilities'))
            if prediction.get('source') == SCORE_VERSION:
                expected, audit = normalize_scores(prediction.get('raw_class_scores'))
                if probabilities != expected or any(prediction.get(k) != v for k, v in audit.items()):
                    raise ValueError('Persisted normalization audit disagrees with scores')
            if prediction.get('final_label') != max(DSMIL_CLASS_LABELS, key=lambda k: probabilities[k]):
                raise ValueError('fusion label disagrees with probabilities')
        elif prediction.get('probabilities') is not None or prediction.get('final_label') is not None:
            raise ValueError('unavailable fusion must have null probabilities and label')
        return prediction
    return decision.get('research_prediction') or (decision.get('morphology_result') or {}).get('research_prediction')
