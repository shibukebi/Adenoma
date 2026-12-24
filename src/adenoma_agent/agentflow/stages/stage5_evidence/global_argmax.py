"""Single-pass research projection. Does not assert evidence sufficiency."""
import hashlib
from adenoma_agent.agentflow.contracts.validation import AUDIT_FIELDS
import json
import math
from dataclasses import replace
from ..stage1_hypothesis.dsmil import MORPHOLOGY_HYPOTHESES, CLASS_TO_HYPOTHESIS
from .probability_fusion import validate_probabilities

VERSION = 'single_pass_global_argmax_v1'
ORDER = tuple(MORPHOLOGY_HYPOTHESES)
MAPPING_VERSION = 'dsmil_direct_11class_v1'
CONTRACT = dict(version=VERSION, schema_version='global_research_prediction_v1',
                order=ORDER, mapping_version=MAPPING_VERSION, mapping=CLASS_TO_HYPOTHESIS,
                probability_tolerance=1e-6, tie_policy='first_in_order_v1')
FINGERPRINT = hashlib.sha256(json.dumps(CONTRACT, sort_keys=True).encode()).hexdigest()


def select(scores, score_type):
    if not isinstance(scores, dict) or set(scores) != set(ORDER):
        raise ValueError('Exactly eleven diagnostic classes required')
    if score_type not in ('ranking_score', 'uncalibrated_probability', 'calibrated_probability'):
        raise ValueError('Unknown score type')
    if any(type(v) not in (float, int) or not math.isfinite(v) for v in scores.values()):
        raise ValueError('Finite numeric scores required')
    if score_type != 'ranking_score' and (any(not 0 <= v <= 1 for v in scores.values()) or abs(sum(scores.values())-1) > 1e-6):
        raise ValueError('Invalid probabilities')
    tied = [k for k in ORDER if scores[k] == max(scores.values())]
    return tied[0], tied


def prediction(result, mil, *, source_snapshot, candidates=(), limitations=(), execution_status='completed', termination_status='single_pass_completed', execution_records=()):
    raw_limits=result.get('limitations')
    limits=list(limitations)+(raw_limits if isinstance(raw_limits,list) else [] if raw_limits is None else [raw_limits])
    base = dict(decision_policy=VERSION, policy_fingerprint=FINGERPRINT,
                schema_version=CONTRACT['schema_version'], prediction_status='unavailable', status='unavailable',
                morphology_label=None, hypothesis_id=None, final_label=None, diagnosis=None,
                scores=None, probabilities=None, score_type='uncalibrated_probability', calibration_status='unavailable',
                tied_labels=[], active_candidate_coverage={}, execution_status=execution_status,
                termination_status=termination_status, execution_records=list(execution_records), limitations=limits, source_snapshot=source_snapshot,
                prediction_source=None, source=None, mapping_version=MAPPING_VERSION,
                dataset_prediction=None, source_fingerprint=None)
    base.update({k:result[k] for k in AUDIT_FIELDS if k in result})
    if execution_status not in ('completed', 'completed_with_limitations') or termination_status != 'single_pass_completed':
        limits.append('Execution not sealed; prediction unavailable')
        return base
    if not source_snapshot:
        base['limitations'].append('Missing source snapshot')
        return base
    source = result.get('source')
    try:
        if result.get('status') != 'available' or source not in ('stage5_probability_fusion_v1', 'stage5_score_fusion_v2', 'mil_only_fallback', 'mil_only_no_evidence'):
            raise ValueError('Fusion unavailable or untrusted source')
        probs = validate_probabilities(result.get('probabilities'))
    except ValueError as exc:
        limits.append(str(exc))
        try:
            probs = validate_probabilities(mil)
            source = 'mil_only_fallback'
            limits.append('Fusion not used; saved MIL retained by code')
        except ValueError as mil_exc:
            limits.append(str(mil_exc))
            return base
    if source == 'mil_only_no_evidence':
        source = 'mil_only_fallback'
    contributions = {h: {k:v for k,v in probs.items() if CLASS_TO_HYPOTHESIS.get(k)==h} for h in ORDER}
    if set(CLASS_TO_HYPOTHESIS) != set(probs) or set(CLASS_TO_HYPOTHESIS.values()) != set(ORDER):
        limits.append('Mapping cannot express complete distribution')
        return base
    scores = {CLASS_TO_HYPOTHESIS[k]: v for k, v in probs.items()}
    label, tied = select(scores, 'uncalibrated_probability')
    coverage = dict(initial_candidates=list(candidates), winner_in_active_candidates=label in candidates)
    if label not in candidates:
        limits.append('Global winner outside original evidence candidate coverage')
    dataset_label = max(probs, key=probs.get)
    base.update(prediction_status='available', status='available', morphology_label=label,
                hypothesis_id=label, final_label=label, diagnosis=label, scores=scores,
                probabilities=scores, tied_labels=tied, active_candidate_coverage=coverage,
                prediction_source=source, source=source, contributions=contributions,
                source_fingerprint=hashlib.sha256(json.dumps(dict(snapshot=source_snapshot, source=source, probabilities=probs),sort_keys=True).encode()).hexdigest(),
                dataset_prediction=dict(label=dataset_label, probabilities=probs, score_type='uncalibrated_probability'),
                fusion_failure=result.get('failure_reason') or result.get('attempt_errors'))
    if source == 'stage5_score_fusion_v2':
        base.update({k: result[k] for k in ('raw_class_scores', 'raw_score_sum', 'raw_score_sum_status', 'normalization_method', 'normalization_policy_version', 'scale_max', 'scaled_denominator', 'result_schema_version', 'proposal_contract_version', 'evidence_validation_status') if k in result})
        base['calibration_status'] = 'uncalibrated'
    return base


def project(decision, result, mil, **kwargs):
    p = prediction(result, mil, **kwargs)
    morphology = dict(decision.morphology_result or {})
    morphology.update(research_prediction=p, validated_decision=dict(status='not_evaluated', final_label=None,
                      reason='Independent strict policy not evaluated by global argmax'))
    return replace(decision, research_prediction=p, morphology_result=morphology,
                   validated_decision=morphology['validated_decision'],
                   final_label=p['morphology_label'], final_diagnosis=p['morphology_label'],
                   morphology_hypothesis_id=p['morphology_label'], output_policy=VERSION,
                   final_label_status='research_global_argmax' if p['status']=='available' else 'unavailable')
