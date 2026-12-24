"""Exactly two diagnostic loop stopping conditions."""
import math
from .evidence_queue import evaluate_queue


def evaluate_two_conditions(state, hypotheses, confidence, queue, policy):
    candidate_ids = tuple(state.candidate_hypothesis_ids)
    candidates = sorted((row for row in hypotheses if row.hypothesis_id in candidate_ids), key=lambda row: (-row.ranking_score, row.hypothesis_id))
    leading = candidates[0].hypothesis_id if candidates else None
    probabilities = confidence.get('probabilities', {})
    calibrated = (confidence.get('status') == 'calibrated'
                  and policy.prior_calibrator is not None and policy.confidence_calibrator is not None
                  and len(probabilities) == 7
                  and confidence.get('target') == 'morphology_7class'
                  and confidence.get('decision_policy_sha256') == policy.fingerprint
                  and confidence.get('prior_calibration', {}).get('sha256') == policy.prior_calibrator.sha256
                  and confidence.get('confidence_calibration', {}).get('sha256') == policy.confidence_calibrator.sha256
                  and confidence.get('evidence_scores') == {row.hypothesis_id: row.evidence_score for row in hypotheses}
                  and set(probabilities) == {row.hypothesis_id for row in hypotheses}
                  and all(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1 for value in probabilities.values())
                  and abs(sum(probabilities.values()) - 1) <= 1e-6)
    global_top = min(probabilities, key=lambda key: (-probabilities[key], key)) if calibrated else None
    value = probabilities.get(leading) if calibrated else None
    condition1 = {'satisfied': bool(calibrated and leading == global_top and value >= policy.threshold),
                  'status': 'calibrated' if calibrated else 'unavailable', 'hypothesis_id': leading,
                  'confidence': value, 'threshold': policy.threshold, 'target': 'morphology_7class',
                  'global_top_hypothesis_id': global_top,
                  'calibration_errors': confidence.get('errors', []) or ([] if calibrated else ['Confidence source is unavailable or incompatible with the current policy/assessments'])}
    condition2 = evaluate_queue(state, hypotheses, queue, policy.minimum_task_value,
                                policy.acquisition_policy_id, confidence.get('ranking_fingerprint'))
    if global_top and global_top not in candidate_ids:
        condition2['blockers'].append({'reason': 'calibrated_top_outside_active_candidates', 'reference': global_top})
        condition2.update(satisfied=False, status='blocked')
    ready = condition1['satisfied'] and condition2['satisfied']
    if ready:
        next_action = {'type': 'chief_review', 'references': []}
    elif condition2['high_value_tasks']:
        next_action = {'type': 'acquire_evidence', 'references': condition2['high_value_tasks']}
    elif condition2['satisfied']:
        next_action = {'type': 'uncertain', 'reason': 'confidence_below_threshold' if calibrated else 'confidence_calibration_unavailable'}
    elif condition2['blockers']:
        next_action = {'type': 'resolve_critical_questions', 'references': condition2['blockers']}
    else:
        next_action = {'type': 'evaluate_evidence_queue', 'references': condition2['unknown_reasons']}
    questions = [item['reason'] for item in condition2['blockers']] + condition2['unknown_reasons']
    if not calibrated:
        questions.append('Validated diagnostic confidence is unavailable')
    elif not condition1['satisfied']:
        questions.append('Calibrated leading confidence is below the stopping threshold or outside the active scope')
    return {'version': 'two_condition_v1', 'leading_hypothesis_id': leading,
            'condition1': condition1, 'condition2': condition2, 'diagnostic_ready': ready,
            'evidence_sufficient': condition1['satisfied'],
            'hypotheses': {row.hypothesis_id: {'confidence_sufficient': calibrated and probabilities.get(row.hypothesis_id, 0) >= policy.threshold,
                         'evidence_sufficient': calibrated and probabilities.get(row.hypothesis_id, 0) >= policy.threshold}
                         for row in hypotheses},
            'unresolved_questions': questions, 'planning_questions': [], 'next_action': next_action}


def validated_decision(state, fusion=None, **unused):
    """Only calibrated confidence and the existing stopping conditions authorize a decision."""
    blockers=[]
    if state.diagnostic_confidence.get('status')!='calibrated':blockers.append('diagnostic_calibration_unavailable')
    if not state.diagnostic_readiness.get('diagnostic_ready'):blockers.append('diagnostic_readiness_not_satisfied')
    return dict(status='unavailable' if blockers else 'available',validated=not blockers,
        final_label=None if blockers else (fusion or {}).get('final_label'),blockers=blockers)
