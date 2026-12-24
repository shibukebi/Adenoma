"""5.5 Required assessment sufficiency, unresolved questions and next action."""
from collections import defaultdict
from adenoma_agent.agentflow.contracts.evidence_groups import SUBTYPE_EVIDENCE, evidence_group


def evaluate_readiness(state, hypotheses, assessments, effects, relations, minimum_quality=0.5, evidence_margin_threshold=0.5):
    by_id = {assessment.assessment_id: assessment for assessment in assessments}
    reports = {}
    for hypothesis in hypotheses:
        own_effects = [effect for effect in effects if effect.hypothesis_id == hypothesis.hypothesis_id]
        scope_groups, supported_groups = defaultdict(set), defaultdict(set)
        for effect in own_effects:
            if effect.metadata.get('diagnostic_valid') and effect.quality >= minimum_quality:
                scope_id = effect.metadata.get('lesion_id', 'unspecified')
                scope_groups[scope_id].add(effect.metadata['assessment_key'])
                if effect.direction == 'support' and effect.contribution > 0:
                    supported_groups[scope_id].add(effect.metadata['assessment_key'])
        # A diagnostic definition cannot be assembled from different lesions.
        scope_id = min(scope_groups, key=lambda key: (-len(scope_groups[key].intersection(hypothesis.required_assessments)),
                                                     -len(supported_groups[key].intersection(hypothesis.required_assessments)), key), default=None)
        completed = sorted(scope_groups[scope_id]) if scope_id is not None else []
        missing = sorted(set(hypothesis.required_assessments) - set(completed))
        unsatisfied = sorted(set(hypothesis.required_assessments).intersection(completed) - supported_groups.get(scope_id, set()))
        conflicts = sorted({identifier for effect in own_effects
                            for identifier in by_id[effect.evidence_id].metadata.get('conflict_ids', ())})
        composition_conflicts = [assessment.assessment_id for assessment in assessments
                                if assessment.assessment_status == 'conflicting'
                                and assessment.metadata['assessment_key'] in hypothesis.required_assessments]
        sufficiency = bool(hypothesis.required_assessments) and not missing and not unsatisfied and not conflicts and not composition_conflicts and hypothesis.evidence_score > 0
        reports[hypothesis.hypothesis_id] = {
            'required_assessments': list(hypothesis.required_assessments), 'completed_assessments': completed,
            'missing_required_assessments': missing, 'conflicts': conflicts + composition_conflicts,
            'unsatisfied_required_assessments': unsatisfied,
            'evidence_sufficient': sufficiency,
            'assessment_scope_id': scope_id,
        }
        task = state.dysplasia_assessment
        interpretation = task.interpretation(hypothesis.hypothesis_id) if task else None
        reports[hypothesis.hypothesis_id].update(
            mandatory_ready=bool(task and task.ready_for(hypothesis.hypothesis_id)),
            mandatory_context_consistency=interpretation.context_consistency if interpretation else 'unassessed',
        )
    candidate_ids = set(state.candidate_hypothesis_ids)
    candidates = sorted((hypothesis for hypothesis in hypotheses if hypothesis.hypothesis_id in candidate_ids and hypothesis.status != 'rejected'), key=lambda value: (-value.ranking_score, value.hypothesis_id))
    leading = candidates[0] if candidates else None
    leading_report = reports.get(leading.hypothesis_id, {}) if leading else {}
    pending = [row['observation_id'] for row in state.observed_evidence
               if row.get('review_status') == 'pending' and row.get('observation_id')
               and evidence_group(row, row.get('feature')) == SUBTYPE_EVIDENCE]
    questions = ['Required assessment not satisfied: ' + key for key in leading_report.get('missing_required_assessments', ())]
    questions.extend('Completed assessment does not support the leading hypothesis: ' + key for key in leading_report.get('unsatisfied_required_assessments', ()))
    questions.extend('Review observation: ' + item for item in sorted(set(pending)))
    planning_questions = ['Review observation: ' + item for item in sorted(set(pending))]
    for assessment in assessments:
        if assessment.assessment_type == 'COMPOSITIONAL_RATIO' and not assessment.metadata.get('diagnostic_valid'):
            questions.append('Validate composition assessment ' + assessment.assessment_id + ': ' + ', '.join(assessment.metadata.get('validity_failures', ())))
            planning_questions.append('Composition observation ' + assessment.assessment_id + ' has unresolved measurement or sampling validity')
        elif assessment.assessment_status in ('unresolved', 'conflicting'):
            planning_questions.append('Clarify observed morphology in assessment ' + assessment.assessment_id)
    mandatory_ready = bool(leading and state.dysplasia_assessment and state.dysplasia_assessment.ready_for(leading.hypothesis_id))
    mandatory_conflict = leading_report.get('mandatory_context_consistency') == 'conflicting'
    policy_blocked = [assessment.assessment_id for assessment in assessments
                      if assessment.metadata['assessment_key'] in leading_report.get('required_assessments', ())
                      and 'classification_policy_missing' in assessment.metadata.get('validity_failures', ())]
    if not mandatory_ready:
        questions.append('Independent epithelial assessment conflicts with the leading subtype' if mandatory_conflict
                         else 'Complete and review independent dysplasia assessment')
    if leading_report.get('conflicts'):
        next_action = {'type': 'adjudicate_conflict', 'references': leading_report['conflicts']}
    elif pending:
        next_action = {'type': 'review_observations', 'references': sorted(set(pending))}
    elif leading_report.get('unsatisfied_required_assessments'):
        next_action = {'type': 'reconsider_hypotheses', 'references': leading_report['unsatisfied_required_assessments']}
    elif mandatory_conflict:
        next_action = {'type': 'reconsider_hypotheses', 'references': [state.dysplasia_assessment.task_id]}
    elif policy_blocked:
        next_action = {'type': 'configure_classification_policy', 'references': policy_blocked, 'automatable': False}
    elif leading_report.get('missing_required_assessments'):
        next_action = {'type': 'complete_required_assessments', 'references': leading_report['missing_required_assessments']}
    elif not mandatory_ready:
        next_action = {'type': 'complete_mandatory_assessment', 'references': ['dysplasia_screening']}
    else:
        next_action = {'type': 'chief_review', 'references': []}
    evidence_sufficient = bool(leading_report.get('evidence_sufficient'))
    ranking_margin = leading.evidence_score - candidates[1].evidence_score if leading and len(candidates) > 1 else leading.evidence_score if leading else 0
    if evidence_sufficient and mandatory_ready and ranking_margin < evidence_margin_threshold:
        next_action = {'type': 'resolve_differential', 'references': [item.hypothesis_id for item in candidates[:2]]}
        questions.append('Leading candidates need more discriminative assessment evidence')
    return {
        'version': 'assessment_readiness_v1', 'leading_hypothesis_id': leading.hypothesis_id if leading else None,
        'hypotheses': reports, 'evidence_sufficient': evidence_sufficient,
        'mandatory_ready': mandatory_ready, 'diagnostic_ready': evidence_sufficient and mandatory_ready and ranking_margin >= evidence_margin_threshold,
        'ranking_margin': ranking_margin,
        'unresolved_questions': list(dict.fromkeys(questions)), 'next_action': next_action,
        'planning_questions': list(dict.fromkeys(planning_questions)),
    }
