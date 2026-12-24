"""System mandatory policy and scheduling, sharing Stage 3–5 execution services."""
import hashlib
import json
from dataclasses import replace
from typing import Mapping
from types import SimpleNamespace

from adenoma_agent.agentflow.contracts.tasks import MandatoryAssessmentTask
from adenoma_agent.agentflow.storage.assessments import DysplasiaAssessmentStore

TASK_POLICY = {
    'enabled': True,
    'mandatory': True, 'independent_of_top3': True,
    'execution_stage': 'stage_3', 'requires_vlm_observation': True,
}


def validate_task_registry(registry=None,validation_mode='strict'):
    registry = {} if registry is None else registry
    if not isinstance(registry, Mapping):
        raise ValueError('task_registry must be an object')
    entry = registry.get('dysplasia_screening', {})
    if not isinstance(entry, Mapping):
        raise ValueError('dysplasia_screening policy must be an object')
    policy = dict(TASK_POLICY, **dict(entry))
    if type(policy.get('enabled')) is not bool:
        raise ValueError('dysplasia_screening.enabled must be a boolean')
    for key, expected in TASK_POLICY.items():
        if key == 'enabled' or validation_mode=='research' and key=='mandatory':
            continue
        if policy.get(key) != expected or type(policy.get(key)) is not type(expected):
            raise ValueError('dysplasia_screening.{0} must be {1!r}'.format(key, expected))
    return policy


def commit_task(store, task, reason):
    allowed = {
        'registered': {'registered', 'scheduled', 'blocked', 'failed'},
        'scheduled': {'scheduled', 'running', 'blocked', 'failed'},
        'running': {'running', 'completed', 'blocked', 'failed'},
        'completed': {'completed', 'scheduled', 'blocked', 'failed'},
        'blocked': {'blocked', 'scheduled', 'failed'},
        'failed': {'failed', 'scheduled', 'blocked'},
    }
    if task.workflow_status not in allowed[store.task.workflow_status]:
        raise ValueError('Illegal mandatory task transition')
    return store.save(task, reason)


def attach_task_intent_suggestions(store, task, suggestions):
    """Persist Stage 2 intent proposals on the existing mandatory task.

    This is deliberately a proposal-only update: it does not add VLM attempts,
    change the mandatory screening contract, or mark any observation complete.
    """
    if store is None or task is None or not suggestions:
        return task
    return store.add_supplemental_observation_suggestions(
        suggestions, reason="stage2_task_intent_suggestions",
    )


def register_mandatory_tasks(case_id, output_dir=None, assessment_profile="standard_colorectal_dysplasia_v1"):
    case_id = str(case_id).strip()
    if not case_id:
        raise ValueError('case_id is required')
    identity = case_id if assessment_profile == 'standard_colorectal_dysplasia_v1' else case_id + '|' + assessment_profile
    task = MandatoryAssessmentTask('DYS_' + hashlib.sha256(identity.encode('utf-8')).hexdigest()[:20], case_id, assessment_profile=assessment_profile)
    store = DysplasiaAssessmentStore(case_id, output_dir, initial_task=task)
    if store.task.workflow_status in ('scheduled', 'running'):
        commit_task(store, replace(store.task, workflow_status='failed', failure_reason='interrupted_invocation'), 'interrupted_invocation')
    return store


def run_mandatory_screening(store, candidates, prepare_roi, backend, registry,
                            schema_validator, max_actions, reviewer_available=True,
                            *, stage3=None, stage4=None, stage5=None, retrieval_handoff=None, validation_mode='strict'):
    # Compatibility callers can still inject the old crop callback; the Runtime
    # itself supplies its shared stage instances for both execution branches.
    if stage3 is None:
        from adenoma_agent.agentflow.stages.stage3_retrieval.service import PatchRetrievalStage
        stage3 = PatchRetrievalStage(registry, None)
        stage3.preparer = SimpleNamespace(prepare=prepare_roi)
    if stage4 is None:
        from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.service import MorphologyDescriptionStage
        stage4 = MorphologyDescriptionStage(backend, registry, schema_validator)
    if stage5 is None:
        from adenoma_agent.agentflow.stages.stage5_evidence.service import EvidenceUpdateStage
        stage5 = EvidenceUpdateStage(None)
    if validation_mode=='research' and (not candidates or getattr(backend,'observation_mode',None)=='independent_patch_classified_chief_v1'):
        return commit_task(store,replace(store.task,workflow_status='blocked',failure_reason='auxiliary_skipped: empty or unavailable single-image context'),'auxiliary_skipped'),0
    if getattr(backend,'observation_mode',None)=='independent_patch_classified_chief_v1':
        # This legacy task explicitly requires a 20x child plus 10x parent.
        # The independent single-image contract cannot fulfill that protocol.
        return commit_task(store, replace(store.task, workflow_status='blocked',
            failure_reason='missing_required_context: legacy mandatory 20x+10x protocol cannot be fulfilled by independent single-image samples'),
            'independent_mode_required_context_unavailable'), 0
    if store.task.observations:
        task = stage5.interpret_assessment(store.task)
        if task.assessment_status in ('pending_review', 'resolved', 'conflicting'):
            return commit_task(store, task, 'reused_existing_observations'), 0
    if max_actions <= 0 or not reviewer_available:
        reason = 'budget_exhausted' if max_actions <= 0 else 'reviewer_unavailable'
        return commit_task(store, replace(store.task, workflow_status='blocked', failure_reason=reason), reason), 0
    eligible = stage3.mandatory_candidates(candidates)
    if retrieval_handoff is not None:
        from adenoma_agent.agentflow.contracts.domain import ReviewerAction
        query = retrieval_handoff.get('retrieval_descriptions', ())
        action = ReviewerAction('DYS_RETRIEVAL', 'Q_DYS', 'DysplasiaReviewer', store.task.task_profile,
            'placeholder', 20, store.task.target_features, 'Independent presence observation', 0., {})
        winner, audit = stage3.rank_focal_candidates(action, stage3._augment_image_qc(candidates),
            description=query[0] if len(query) == 1 else None, scales=(20.,),
            contexts=({'view_role': 'parent_architecture', 'allowed_magnifications': [10.]},))
        audit.update(source_pointer='/dysplasia_assessment', evidence_purpose='dysplasia_evidence')
        if store.root:
            (store.root / 'focal_retrieval.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2))
        eligible = [(r, p) for r, p in eligible if winner is not None and r.roi_id == winner.roi_id]
        if winner is None:
            return commit_task(store, replace(store.task, workflow_status='failed',
                failure_reason='focal_retrieval_failed:' + audit['reason']), 'retrieval_failure'), 0
    if not eligible:
        return commit_task(store, replace(store.task, workflow_status='blocked', failure_reason='no_evaluable_20x_roi_with_10x_context'), 'no_roi'), 0
    used = 0
    for roi, parent in eligible:
        if used >= min(2, max_actions):
            break
        if roi.roi_id in store.task.attempted_roi_ids:
            continue
        attempt_id = '{0}_ATTEMPT_{1:06d}'.format(store.task.task_id, len(store.task.vlm_attempt_ids) + 1)
        artifact_dir = store.root / attempt_id if store.root else None
        commit_task(store, replace(store.task, workflow_status='scheduled', failure_reason=None), 'scheduled_independently_of_planning')
        try:
            retrieval = stage3.prepare_mandatory(store.task, roi, parent, attempt_id, artifact_dir)
            request = stage4.prepare_request(retrieval.tasks[0])
            commit_task(store, replace(
                store.task, workflow_status='running', vlm_attempt_ids=store.task.vlm_attempt_ids + (attempt_id,),
                attempted_roi_ids=store.task.attempted_roi_ids + (roi.roi_id,),
            ), 'vlm_invocation_started')
            used += 1
            result = stage4.run(retrieval, requests={attempt_id: request}, max_attempts=1).results[0]
            if result.failure:
                commit_task(store, replace(store.task, workflow_status='failed', failure_reason=result.failure['error']), 'screening_failure')
                if result.failure['model_unavailable']:
                    break
                continue
            task = stage5.complete_assessment(store.task, result)
            saved = commit_task(store, task, 'vlm_observation_accepted_by_contract')
            if result.observation.quality.get('overall_evaluability') == 'not_evaluable' and used < min(2, max_actions):
                continue
            return saved, used
        except OSError:
            commit_task(store, replace(store.task, workflow_status='failed', failure_reason='storage_or_crop_failure'), 'storage_or_crop_failure')
            raise
        except Exception as exc:
            commit_task(store, replace(store.task, workflow_status='failed', failure_reason=str(exc)), 'screening_failure')
    return store.task, used
