"""Execution compatibility and deduplication, separate from medical priorities.

Candidate ``candidate_features`` are routing hints produced upstream. They do
not constitute observations and are intentionally advisory for the current
Reviewer path: a real Reviewer may determine a requested morphology feature
from the image even when that feature was not pre-labelled on the candidate.
"""


def roi_supports_question(question, roi, target_features, *, strict_feature_match=False):
    """Return whether an ROI can carry a Reviewer question.

    Scale and Reviewer authorization remain hard constraints. Feature labels
    on an ROI are only hints by default; callers that intentionally implement
    a legacy pre-labelled route can opt into the old all-features check.
    """
    compatible = (
        float(roi.scale) in question.allowed_scales
        and (not roi.allowed_reviewers or question.reviewer_id in roi.allowed_reviewers)
    )
    if not compatible or not strict_feature_match:
        return compatible
    return set(target_features).issubset(set(roi.candidate_features))


def validate_selection(action, roi, registry, history=(), *, single_image=False):
    if single_image:
        from adenoma_agent.agentflow.contracts.validation import L1ValidationError
        if action.roi_id!=roi.roi_id:raise L1ValidationError("Action/image identity mismatch")
        return
    registry.validate_action(action, roi)
    if any(row.get('action_id') == action.action_id for row in history):
        raise ValueError('Stage 3 reused a previously executed action identity')


def already_pending(action, history):
    return any(
        row.get('roi_id') == action.roi_id and row.get('reviewer') == action.reviewer_id
        and row.get('task_profile') == action.task_profile
        and set(row.get('target_features', ())) == set(action.target_features)
        and row.get('review_status') == 'pending'
        for row in history
    )


def observed_review_status(action, history):
    for row in history:
        if (row.get('roi_id') == action.roi_id and row.get('reviewer') == action.reviewer_id
                and row.get('task_profile') == action.task_profile
                and set(row.get('target_features', ())) == set(action.target_features)
                and row.get('review_status') in ('pending', 'pending_manual_review', 'accepted', 'accepted_automated', 'accepted_unmapped')):
            return row.get('review_status')
    return None
