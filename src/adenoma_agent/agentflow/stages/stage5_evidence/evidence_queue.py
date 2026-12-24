"""Condition 2: a reviewed acquisition queue, not a checklist of all possible clues."""
import math
from adenoma_agent.agentflow.contracts.decision import EvidenceQueueSnapshot
from .confidence import digest

DONE = {'completed', 'accepted', 'superseded', 'not_required'}
STATUS = DONE | {'pending', 'retrieved', 'observed', 'pending_review', 'blocked', 'failed'}


def assessment_context_hash(state):
    return digest({'history': state.review_history, 'observations': state.observed_evidence,
                   'mandatory': state.dysplasia_assessment.to_dict() if state.dysplasia_assessment else None})


def context_fingerprints(state, candidates, availability):
    ids = tuple(state.candidate_hypothesis_ids)
    ranked = sorted((state.hypothesis(key) for key in ids), key=lambda row: (-row.ranking_score, row.hypothesis_id))
    return {
        'case_id': state.case_id, 'evidence_snapshot_id': state.ledger_snapshot_id,
        'leading_hypothesis_id': ranked[0].hypothesis_id if ranked else '',
        'ranking_fingerprint': state.diagnostic_confidence.get('ranking_fingerprint', digest({row.hypothesis_id: row.ranking_score for row in state.hypotheses})),
        'roi_index_sha256': digest([row.to_dict() for row in candidates]),
        'capability_sha256': digest(dict(availability)),
        'assessment_context_sha256': assessment_context_hash(state),
    }


def validate_queue(value, *, context, planning_result, candidates, value_policy_id, state=None):
    queue = value if isinstance(value, EvidenceQueueSnapshot) else EvidenceQueueSnapshot.from_dict(value)
    for key, expected in context.items():
        if getattr(queue, key) != expected:
            raise ValueError('Stale/mismatched evidence queue: ' + key)
    if queue.planning_invocation_id != planning_result.invocation_id or not value_policy_id or queue.value_policy_id != value_policy_id:
        raise ValueError('Evidence queue planning/value-policy binding mismatch')
    if not queue.provenance.get('evaluator_version') or not queue.provenance.get('rationale'):
        raise ValueError('Evidence queue requires evaluator version and acquisition rationale')
    clues = {row['clue_id'] for row in planning_result.parsed_plan['morphology_clues']}
    if set(queue.evaluated_clue_ids) != clues or len(set(queue.evaluated_clue_ids)) != len(queue.evaluated_clue_ids):
        raise ValueError('Evidence queue must account for every current clue')
    roi_ids, task_ids, task_clues = {row.roi_id for row in candidates}, set(), set()
    for task in queue.tasks:
        if not task.get('task_id') or task['task_id'] in task_ids or task.get('status') not in STATUS:
            raise ValueError('Invalid/duplicate evidence acquisition task')
        task_ids.add(task['task_id'])
        if type(task.get('actionable')) is not bool or type(task.get('critical', False)) is not bool:
            raise ValueError('Queue actionability/critical flags must be booleans')
        value = task.get('expected_value')
        if value is not None and (type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError('Task value must be an explicit finite ordinal value in [0,1]')
        if task.get('status') == 'not_required' and (value is None or task.get('critical')):
            raise ValueError('A valuable/critical task cannot be silently marked not required')
        if task.get('status') == 'superseded' and not task.get('superseded_by_task_id'):
            raise ValueError('Superseded tasks require a replacement task identity')
        if not task.get('value_rationale'):
            raise ValueError('Evidence task value needs a traceable rationale')
        if not set(task.get('roi_ids', ())).issubset(roi_ids):
            raise ValueError('Queue task references an unknown ROI')
        if task.get('origin', 'llm_plan') == 'llm_plan':
            historical = state is not None and (any(old.get('task_id') == task['task_id'] and old.get('clue_id') == task.get('clue_id') for old in state.evidence_queue.get('tasks', ())) or any(row.get('action_id') == task.get('action_id') and row.get('clue_id') == task.get('clue_id') for row in state.review_history if task.get('action_id')))
            if task.get('clue_id') not in clues and not historical:
                raise ValueError('Queue task references an unknown clue')
            if task.get('clue_id') in clues:
                task_clues.add(task['clue_id'])
        elif state is None or state.dysplasia_assessment is None or task['task_id'] != state.dysplasia_assessment.task_id:
            raise ValueError('System queue task must reference the actual mandatory assessment')
    if state is not None:
        # A new plan cannot silently erase an unfinished earlier acquisition.
        retained = {task['task_id'] for task in queue.tasks}
        for old in state.evidence_queue.get('tasks', ()):
            if old.get('status') not in DONE and old.get('task_id') not in retained:
                raise ValueError('An unfinished previous acquisition task disappeared from the queue')
        action_ids = {task.get('action_id') for task in queue.tasks if task.get('action_id')}
        for row in state.review_history:
            if row.get('review_status') == 'pending' and row.get('action_id') not in action_ids:
                raise ValueError('An unreviewed actual observation disappeared from the queue')
    if clues != task_clues:
        raise ValueError('Evaluated clues require task/exclusion records, including low-value clues')
    replacements = {task['task_id']: task.get('superseded_by_task_id')
                    for task in queue.tasks if task['status'] == 'superseded'}
    for identifier in replacements:
        seen = set()
        while identifier in replacements:
            if identifier in seen:
                raise ValueError('Evidence queue task supersession is cyclic')
            seen.add(identifier)
            identifier = replacements[identifier]
        if identifier not in task_ids:
            raise ValueError('Evidence queue replacement task is missing')
    for question in queue.critical_questions:
        if not question.get('question_id') or not question.get('question') or question.get('status') not in ('open', 'resolved') or not question.get('source'):
            raise ValueError('Critical questions require identity, status and provenance')
    return queue.to_dict()


def evaluate_queue(state, hypotheses, queue, minimum_task_value, value_policy_id, ranking_fingerprint):
    candidate_ids = tuple(state.candidate_hypothesis_ids)
    ranked = sorted((hypothesis for hypothesis in hypotheses if hypothesis.hypothesis_id in candidate_ids), key=lambda row: (-row.ranking_score, row.hypothesis_id))
    leading = ranked[0].hypothesis_id if ranked else None
    blockers, high_value, unknown = [], [], []
    if state.diagnostic_scope_status == 'out_of_scope_suspected':
        blockers.append({'reason': 'diagnostic_scope_unresolved'})
    for relation in state.evidence_relations:
        if relation.relation_type in ('true_contradiction', 'quality_disagreement'):
            blockers.append({'reason': relation.relation_type, 'reference': relation.relation_id})
    for assessment in state.assessment_results:
        if assessment.assessment_status == 'conflicting':
            blockers.append({'reason': 'assessment_conflict', 'reference': assessment.assessment_id})
    mandatory = state.dysplasia_assessment
    dysplasia_pending = bool(mandatory is not None and (not leading or not mandatory.ready_for(leading)))
    # In the split-budget runtime, Pipeline B remains an independent final
    # reporting gate and does not consume or block Pipeline A's acquisition
    # queue. Legacy states without split budget fields retain the old gate.
    if dysplasia_pending and 'morphology_max_actions' not in getattr(state, 'budget', {}):
        blockers.append({'reason': 'mandatory_assessment_unresolved', 'reference': mandatory.task_id})
    try:
        saved = EvidenceQueueSnapshot.from_dict(queue) if queue else None
    except (ValueError, TypeError, KeyError):
        saved = None
    if saved is None:
        unknown.append('evidence_queue_not_evaluated')
        if not value_policy_id:
            unknown.append('acquisition_policy_not_configured')
    else:
        if saved.case_id != state.case_id or saved.evidence_snapshot_id != state.ledger_snapshot_id or saved.leading_hypothesis_id != leading or saved.ranking_fingerprint != ranking_fingerprint or saved.assessment_context_sha256 != assessment_context_hash(state):
            unknown.append('evidence_queue_stale')
        if not saved.provenance.get('evaluator_version') or not saved.provenance.get('rationale'):
            unknown.append('acquisition_provenance_missing')
        if not value_policy_id or saved.value_policy_id != value_policy_id:
            unknown.append('value_policy_unbound')
        if not all((saved.complete, saved.planning_evaluated, saved.roi_novelty_evaluated, saved.capabilities_evaluated)):
            unknown.append('acquisition_coverage_incomplete')
        for question in saved.critical_questions:
            if question.get('status') != 'resolved':
                blockers.append({'reason': 'critical_question', 'reference': question.get('question_id')})
        history = {row.get('action_id'): row for row in state.review_history}
        for task in saved.tasks:
            status = task.get('status')
            action = history.get(task.get('action_id'))
            if action:
                if action.get('review_status') in ('accepted', 'accepted_automated', 'accepted_unmapped'):
                    status = 'accepted'
                elif action.get('review_status') == 'pending':
                    status = 'pending_review'
                elif action.get('status') == 'invocation_failure':
                    status = 'failed'
            # A completed model task requires an actual accepted observation;
            # optional low-value exclusions are separately marked not_required.
            if status in ('completed', 'accepted') and task.get('origin', 'llm_plan') == 'llm_plan':
                if not action or action.get('review_status') not in ('accepted', 'accepted_automated', 'accepted_unmapped'):
                    unknown.append('completion_without_reviewed_observation:' + task.get('task_id', '?'))
            if status == 'not_required' and (task.get('critical') or task.get('expected_value') is None or task.get('expected_value') >= minimum_task_value):
                blockers.append({'reason': 'valuable_task_excluded', 'reference': task.get('task_id')})
            if status == 'superseded' and not any(row.get('task_id') == task.get('superseded_by_task_id') for row in saved.tasks):
                unknown.append('superseding_task_missing:' + task.get('task_id', '?'))
            if status in DONE:
                continue
            expected = task.get('expected_value')
            if expected is None:
                unknown.append('task_value_unknown:' + task.get('task_id', '?'))
            elif expected >= minimum_task_value:
                if task.get('actionable') and status in ('pending', 'retrieved'):
                    high_value.append(task.get('task_id'))
                elif status in ('blocked', 'failed', 'observed', 'pending_review') or task.get('unavailable_reason'):
                    blockers.append({'reason': 'valuable_task_blocked_or_unreviewed', 'reference': task.get('task_id')})
                else:
                    unknown.append('valuable_task_has_no_execution_path:' + task.get('task_id', '?'))
            if task.get('critical'):
                blockers.append({'reason': 'critical_task_unresolved', 'reference': task.get('task_id')})
    satisfied = not blockers and not high_value and not unknown
    return {'satisfied': satisfied, 'status': 'satisfied' if satisfied else 'more_evidence' if high_value else 'blocked' if blockers else 'unknown',
            'high_value_tasks': high_value, 'blockers': blockers, 'unknown_reasons': sorted(set(unknown)),
            'minimum_task_value': minimum_task_value}
