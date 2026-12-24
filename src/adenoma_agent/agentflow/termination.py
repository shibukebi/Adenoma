"""Shared evidence/behavior stop policies, independent of Stage 2."""
from dataclasses import replace


class RuntimeTerminationPolicy:
    """Common explicit exits for stage failures and exhausted execution."""

    def __init__(self, evidence_policy, decision_policy=None):
        self.evidence_policy = evidence_policy
        self.decision_policy = decision_policy

    def evidence_ready(self, state, ranked, view):
        if state.decision_policy_version == 'two_condition_v1':
            if self.decision_policy is None:
                return False
            from .stages.stage5_evidence.decision import evaluate_two_conditions
            report = evaluate_two_conditions(state, state.hypotheses, state.diagnostic_confidence,
                                             state.evidence_queue, self.decision_policy)
            return report['diagnostic_ready']
        return self.evidence_policy.diagnostic_ready(state, ranked, view)

    @staticmethod
    def no_progress(plan, unexecuted=()):
        return replace(
            plan, decision="stop", selected_action=None, selected_actions=(), selected_question=None,
            stop=True, stop_reason="no_useful_action", termination_status="unresolved_stop",
            priority_trace=dict(plan.priority_trace, reason="no_progress", unexecuted=list(unexecuted)),
        )

    @staticmethod
    def failure(plan, reason, error=None):
        trace = dict(plan.priority_trace, reason=reason)
        if error is not None:
            trace["error"] = error
        return replace(
            plan, decision="stop", selected_action=None, selected_actions=(), selected_question=None,
            stop=True, stop_reason="no_useful_action", termination_status="failure_stop",
            priority_trace=trace,
        )

class StopPolicy(object):
    def __init__(self, margin_threshold=0.10):
        self.margin_threshold = float(margin_threshold)

    def diagnostic_ready(self, ranked_hypotheses, view):
        if not ranked_hypotheses:
            return False
        top = ranked_hypotheses[0]
        second_score = ranked_hypotheses[1].plausibility_score if len(ranked_hypotheses) > 1 else 0.0
        if not top.decision_ready or top.plausibility_score - second_score < self.margin_threshold:
            return False
        if view.conflicts:
            return False
        dysplasia_required = any(
            item.dysplasia_applicability == "class_defining"
            and item.plausibility_score >= max(0.45, top.plausibility_score - 0.15)
            for item in ranked_hypotheses
        )
        if dysplasia_required and top.dysplasia_state in ("unassessed", "not_evaluable", "conflicting"):
            return False
        if top.dysplasia_applicability != "class_defining" and top.dysplasia_state == "supported":
            return False
        return True

    def stop_reason(self, ranked_hypotheses, view, actions, round_index, max_actions, roi_candidates):
        if self.diagnostic_ready(ranked_hypotheses, view):
            return "diagnostic_ready"
        if round_index >= max_actions:
            return "budget_exhausted"
        if not actions:
            if not roi_candidates or all(candidate.suitability < 0.25 for candidate in roi_candidates):
                return "non_diagnostic_or_quality_limited"
            return "no_useful_action"
        return None

class BehavioralStopPolicy(object):
    """Stop policy for uncalibrated evidence scores and structured state."""

    def __init__(self, evidence_margin_threshold=0.50, minimum_evidence_quality=0.50):
        self.evidence_margin_threshold = float(evidence_margin_threshold)
        self.minimum_evidence_quality = float(minimum_evidence_quality)

    def diagnostic_ready(self, state, ranked_hypotheses, view):
        if not ranked_hypotheses or state.diagnostic_scope_status != "adequate":
            return False
        top = ranked_hypotheses[0]
        top_state = state.hypothesis(top.hypothesis_id)
        second_score = (
            state.hypothesis(ranked_hypotheses[1].hypothesis_id).evidence_score
            if len(ranked_hypotheses) > 1
            else 0.0
        )
        assessment_mode = getattr(state, 'evidence_processing_version', 'legacy_feature_v1') == 'assessment_v1'
        missing = top_state.missing_required_assessments if assessment_mode else top_state.missing_required_features
        if assessment_mode and not state.diagnostic_readiness.get('hypotheses', {}).get(top.hypothesis_id, {}).get('evidence_sufficient'):
            return False
        if missing or top_state.evidence_score <= 0.0:
            return False
        if top_state.evidence_score - second_score < self.evidence_margin_threshold:
            return False
        if any(
            relation.relation_type in ("true_contradiction", "quality_disagreement")
            for relation in state.evidence_relations
        ):
            return False
        supporting_effects = [
            effect
            for effect in state.evidence_effects
            if effect.active
            and effect.hypothesis_id == top_state.hypothesis_id
            and effect.direction == "support"
        ]
        if not supporting_effects or max(effect.quality for effect in supporting_effects) < self.minimum_evidence_quality:
            return False
        required_quality = {
            feature_id: max(
                (
                    effect.quality
                    for effect in supporting_effects
                    if (effect.metadata.get('assessment_key') if assessment_mode else effect.feature_id) == feature_id
                    and effect.direction == "support" and (not assessment_mode or effect.metadata.get('diagnostic_valid'))
                ),
                default=0.0,
            )
            for feature_id in (top_state.required_assessments if assessment_mode else top_state.required_features)
        }
        if any(
            quality < self.minimum_evidence_quality
            for quality in required_quality.values()
        ):
            return False
        if state.dysplasia_assessment is not None:
            return state.dysplasia_assessment.ready_for(top.hypothesis_id)
        if assessment_mode:
            return False  # The independent mandatory task cannot be inferred from feature names.
        if top.dysplasia_state not in ("supported", "not_supported"):
            return False
        if top.dysplasia_applicability != "class_defining" and top.dysplasia_state == "supported":
            return False
        return True

    def decide(self, state, ranked, view, actions, round_index, max_actions, roi_candidates):
        if state.diagnostic_scope_status == "out_of_scope_suspected":
            return "unresolved_stop", "non_diagnostic_or_quality_limited"
        if self.diagnostic_ready(state, ranked, view):
            return "sufficient_evidence_stop", "diagnostic_ready"
        if int(round_index) >= int(max_actions):
            return "budget_stop", "budget_exhausted"
        if not actions:
            if state.tool_reviewer_failures:
                return "failure_stop", "no_useful_action"
            if not roi_candidates or all(candidate.suitability < 0.25 for candidate in roi_candidates):
                return "unresolved_stop", "non_diagnostic_or_quality_limited"
            return "unresolved_stop", "no_useful_action"
        return "continue", None
