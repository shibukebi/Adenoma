from adenoma_agent.agentflow.stages.stage3_retrieval.selection import roi_supports_question
from adenoma_agent.agentflow.stages.stage5_evidence.assessment import assess_state, candidate_ids
from adenoma_agent.agentflow.stages.stage5_evidence.reducer import EvidenceReducer, dysplasia_state_from_view
from adenoma_agent.agentflow.termination import StopPolicy, BehavioralStopPolicy

from collections import Counter, defaultdict
from dataclasses import replace
import math
from typing import Mapping, Optional, Sequence, Tuple

from adenoma_agent.agentflow.contracts.domain import DiscriminativeQuestion, EvidenceView, HypothesisAssessment, PlanDecision, ReducedFeature, ReviewerAction
from adenoma_agent.agentflow.knowledge import KnowledgeBase, default_knowledge_base
from adenoma_agent.agentflow.stages.stage5_evidence.engine import bbox_iou, softmax_uncalibrated
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import ReviewerContractError, ReviewerRegistry, default_reviewer_registry
from adenoma_agent.agentflow.contracts.state import AgentState

QUESTION_FEATURE_BUNDLES = {
    "Q_SSL_HP_CRYPT_BASE": (
        "serration_to_crypt_base",
        "basal_crypt_dilation",
        "surface_limited_serration",
        "straight_crypt_bases",
    ),
    "Q_TSA_SIGNATURE": ("ectopic_crypt_formation", "slit_like_serration"),
    "Q_CONVENTIONAL_VILLOUS": (
        "villous_component_present",
        "tubular_villous_mixing",
        "crowded_adenomatous_glands",
    ),
    "Q_INFLAMMATORY_MIMIC": (
        "reactive_regenerative_change",
        "adenomatous_architecture_absent",
        "serrated_architecture_absent",
    ),
    "Q_DYSPLASIA": ("high_grade_or_definite_dysplasia",),
    "Q_QUALITY": ("reviewable_mucosa",),
}


def _clamp(value):
    return max(0.0, min(1.0, float(value)))


# Literature-informed starting strengths.  These are ranking weights only;
# they are deliberately kept in code as a backward-compatible fallback until
# the knowledge-base feature profile is fully populated and calibrated on
# expert cases.
DEFAULT_FEATURE_STRENGTHS = {
    "serration_to_crypt_base": 1.00,
    "basal_crypt_dilation": 1.00,
    "crypt_architectural_distortion": 1.00,
    "horizontal_crypt_growth": 1.00,
    "surface_limited_serration": 0.80,
    "straight_crypt_bases": 0.80,
    "slit_like_serration": 1.00,
    "ectopic_crypt_formation": 0.55,
    "eosinophilic_cytoplasm": 0.55,
    "pencillate_nuclei": 0.55,
    "villiform_pinecone_architecture": 0.55,
    "villous_component_present": 1.00,
    "tubular_villous_mixing": 1.00,
    "villous_component_extent_estimate": 0.80,
    "reactive_regenerative_change": 0.55,
    "adenomatous_architecture_absent": 0.55,
    "serrated_architecture_absent": 0.55,
}


def _safe_feature_strength(knowledge_base, feature_id):
    getter = getattr(knowledge_base, "feature_strength", None)
    if callable(getter):
        try:
            value = getter(feature_id)
            if value is not None:
                return max(0.0, float(value))
        except (TypeError, ValueError, KeyError):
            pass
    value = DEFAULT_FEATURE_STRENGTHS.get(feature_id, 0.50)
    return max(0.0, float(value))


def _direction_sign(direction):
    return {"support": 1.0, "oppose": -1.0}.get(str(direction), 0.0)






class HypothesisEngine(object):
    def __init__(self, knowledge_base, min_plausibility=0.55, max_conflict=0.45):
        self.knowledge_base = knowledge_base
        self.min_plausibility = float(min_plausibility)
        self.max_conflict = float(max_conflict)

    def rank(self, view):
        dysplasia_state = dysplasia_state_from_view(view)
        preliminary = []
        for order, template in enumerate(self.knowledge_base.hypotheses):
            support_ids = []
            conflict_ids = []
            support_strength = 0.0
            conflict_strength = 0.0
            for rule in self.knowledge_base.feature_rules(template.hypothesis_id):
                feature = view.features.get(rule.feature_id)
                if feature is None:
                    continue
                if feature.resolved_status == "present":
                    if rule.present_effect == "support":
                        support_ids.extend(feature.present_evidence_ids)
                        support_strength += rule.diagnostic_weight * feature.strength
                    elif rule.present_effect == "oppose":
                        conflict_ids.extend(feature.present_evidence_ids)
                        conflict_strength += rule.diagnostic_weight * feature.strength
                elif feature.resolved_status == "absent":
                    if rule.adequate_absent_effect == "support":
                        support_ids.extend(feature.absent_evidence_ids)
                        support_strength += rule.diagnostic_weight * feature.strength
                    elif rule.adequate_absent_effect == "oppose":
                        conflict_ids.extend(feature.absent_evidence_ids)
                        conflict_strength += rule.diagnostic_weight * feature.strength
                elif feature.resolved_status == "conflicting":
                    conflict_ids.extend(feature.present_evidence_ids + feature.absent_evidence_ids)
                    conflict_strength += rule.diagnostic_weight * feature.strength
            missing_required = []
            observed_required = 0
            for feature_name in template.required_evidence:
                feature = view.features.get(feature_name)
                if feature is not None and feature.resolved_status in ("present", "absent", "conflicting"):
                    observed_required += 1
                if feature is None or feature.resolved_status != "present":
                    missing_required.append(feature_name)
            coverage = observed_required / float(max(1, len(template.required_evidence)))
            conflict_denominator = sum(
                rule.diagnostic_weight
                for rule in self.knowledge_base.feature_rules(template.hypothesis_id)
                if "contradictory" in rule.roles or "required" in rule.roles
            )
            conflict_score = _clamp(conflict_strength / max(1.0, conflict_denominator))
            raw_score = support_strength - conflict_strength
            decision_ready = (
                not missing_required
                and raw_score > 0.0
                and conflict_score <= self.max_conflict
            )
            preliminary.append(
                (
                    order,
                    raw_score,
                    HypothesisAssessment(
                        hypothesis_id=template.hypothesis_id,
                        pathway=template.pathway,
                        subtype=template.subtype,
                        dysplasia_state=dysplasia_state,
                        dysplasia_applicability=template.dysplasia_applicability,
                        observed_supporting_evidence=tuple(sorted(set(support_ids))),
                        observed_conflict_evidence=tuple(sorted(set(conflict_ids))),
                        missing_required_evidence=tuple(missing_required),
                        plausibility_score=0.0,
                        required_evidence_coverage=_clamp(coverage),
                        conflict_score=conflict_score,
                        decision_ready=decision_ready,
                    ),
                )
            )
        ranking_values = softmax_uncalibrated([item[1] for item in preliminary])
        ranked = [
            (item[0], replace(item[2], plausibility_score=ranking_values[index]))
            for index, item in enumerate(preliminary)
        ]
        ranked.sort(key=lambda item: (-item[1].plausibility_score, item[0]))
        return tuple(item[1] for item in ranked)


class DiscriminativeQuestionGenerator(object):
    def __init__(self, knowledge_base):
        self.knowledge_base = knowledge_base

    def generate(self, ranked_hypotheses, view):
        if not ranked_hypotheses:
            return tuple()
        top = ranked_hypotheses[0]
        if self._dysplasia_required(ranked_hypotheses) and top.decision_ready:
            question = self._question("Q_DYSPLASIA")
            if self._question_unresolved(question, view):
                return (question,)
        top_subtypes = {item.subtype for item in ranked_hypotheses[:2]}
        candidates = []
        for question in self.knowledge_base.questions:
            if question.question_id in ("Q_DYSPLASIA", "Q_QUALITY"):
                continue
            unresolved = self._question_unresolved(question, view)
            if not unresolved:
                continue
            overlap = len(top_subtypes.intersection(set(question.discriminates)))
            missing_overlap = len(
                set(QUESTION_FEATURE_BUNDLES.get(question.question_id, (question.target_feature,))).intersection(
                    set(top.missing_required_evidence)
                )
            )
            if overlap or missing_overlap:
                score = question.priority + 0.25 * overlap + 0.20 * missing_overlap
                candidates.append((score, question.question_id, question))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        return tuple(item[2] for item in candidates)

    @staticmethod
    def _dysplasia_required(ranked_hypotheses):
        top_score = ranked_hypotheses[0].plausibility_score
        competitive_d_capable = any(
            item.dysplasia_applicability == "class_defining"
            and item.plausibility_score >= max(0.45, top_score - 0.15)
            for item in ranked_hypotheses
        )
        state = ranked_hypotheses[0].dysplasia_state
        return competitive_d_capable and state not in ("supported", "not_supported")

    @staticmethod
    def _question_unresolved(question, view):
        features = QUESTION_FEATURE_BUNDLES.get(question.question_id, (question.target_feature,))
        for feature_name in features:
            feature = view.features.get(feature_name)
            if feature is None or feature.resolved_status not in ("present", "absent"):
                return True
        return False

    def _question(self, question_id):
        for question in self.knowledge_base.questions:
            if question.question_id == question_id:
                return question
        raise KeyError(question_id)


class ActionBinder(object):
    def __init__(self, registry, weights=None):
        self.registry = registry
        self.weights = dict(
            weights
            or {
                "discriminative_value": 0.35,
                "roi_suitability": 0.25,
                "spatial_coverage": 0.20,
                "normalized_cost": 0.10,
                "evidence_redundancy": 0.10,
            }
        )

    def bind(
        self,
        question,
        roi_candidates,
        snapshot,
        plan_id,
        allow_recheck=False,
        discriminative_value=None,
        priority_components=None,
    ):
        target_features = QUESTION_FEATURE_BUNDLES.get(question.question_id, (question.target_feature,))
        actions = []
        for roi in roi_candidates:
            if not roi_supports_question(question, roi, target_features, strict_feature_match=True):
                continue
            redundancy = self._redundancy(
                snapshot,
                question.reviewer_id,
                roi,
                target_features,
            )
            if allow_recheck:
                redundancy = min(redundancy, 0.50)
            if redundancy >= 1.0:
                continue
            action_id = "ACTION_{0}_{1}_{2}".format(
                plan_id.replace("PLAN_", ""),
                question.question_id,
                roi.roi_id,
            )
            components = {
                "discriminative_value": _clamp(
                    question.priority if discriminative_value is None else discriminative_value
                ),
                "roi_suitability": roi.suitability,
                "spatial_coverage": roi.spatial_coverage,
                "normalized_cost": roi.estimated_cost,
                "evidence_redundancy": redundancy,
            }
            if priority_components:
                components.update(
                    {
                        str(key): float(value)
                        for key, value in dict(priority_components).items()
                    }
                )
            score = (
                self.weights["discriminative_value"] * components["discriminative_value"]
                + self.weights["roi_suitability"] * components["roi_suitability"]
                + self.weights["spatial_coverage"] * components["spatial_coverage"]
                - self.weights["normalized_cost"] * components["normalized_cost"]
                - self.weights["evidence_redundancy"] * components["evidence_redundancy"]
            )
            action = ReviewerAction(
                action_id=action_id,
                question_id=question.question_id,
                reviewer_id=question.reviewer_id,
                task_profile=question.task_profile,
                roi_id=roi.roi_id,
                scale=roi.scale,
                target_features=tuple(target_features),
                goal=question.question,
                score=_clamp(score),
                score_components=components,
            )
            try:
                self.registry.validate_action(action, roi)
            except ReviewerContractError:
                continue
            actions.append(action)
        actions.sort(key=lambda item: (-item.score, item.roi_id, item.action_id))
        return tuple(actions)

    @staticmethod
    def _redundancy(snapshot, reviewer_id, roi, target_features):
        feature_redundancy = {feature: 0.0 for feature in target_features}
        for record in snapshot.records:
            if record.source == reviewer_id and record.feature in target_features:
                redundancy = 0.0
                if record.roi_id == roi.roi_id:
                    redundancy = 1.0
                elif record.cluster_id and record.cluster_id == roi.source_cluster_id:
                    redundancy = 0.75
                else:
                    redundancy = bbox_iou(record.level0_bbox, roi.level0_bbox)
                feature_redundancy[record.feature] = max(
                    feature_redundancy[record.feature], redundancy
                )
            if (
                record.evidence_type == "reviewer_invocation_failure"
                and record.roi_id == roi.roi_id
            ):
                for feature in target_features:
                    feature_redundancy[feature] = 1.0
        return sum(feature_redundancy.values()) / float(max(1, len(target_features)))






class LegacyPlanningAgent(object):
    """Explicit legacy rule/action kernel; not the LLM-only Stage 2."""

    def __init__(
        self,
        knowledge_base=None,
        registry=None,
        action_weights=None,
        priority_weights=None,
        margin_threshold=0.10,
        evidence_margin_threshold=0.50,
        minimum_evidence_quality=0.50,
    ):
        self.knowledge_base = knowledge_base or default_knowledge_base()
        self.registry = registry or default_reviewer_registry()
        self.reducer = EvidenceReducer()
        self.hypothesis_engine = HypothesisEngine(self.knowledge_base)
        self.question_generator = DiscriminativeQuestionGenerator(self.knowledge_base)
        self.action_binder = ActionBinder(self.registry, action_weights)
        self.priority_weights = {
            "morphology_information_gain": 0.45,
            "unresolved_required": 0.20,
            "roi_quality": 0.15,
            "spatial_novelty": 0.10,
            "dysplasia_information_value": 0.10,
            "reviewer_availability": 0.10,
            "redundancy_penalty": 0.15,
            "cost_penalty": 0.05,
        }
        if priority_weights:
            aliases = {
                "morphology_information_gain_weight": "morphology_information_gain",
                "unresolved_required_weight": "unresolved_required",
                "roi_quality_weight": "roi_quality",
                "spatial_novelty_weight": "spatial_novelty",
                "dysplasia_information_value_weight": "dysplasia_information_value",
                "reviewer_availability_weight": "reviewer_availability",
            }
            for key, value in dict(priority_weights).items():
                canonical = aliases.get(str(key), str(key))
                if canonical in self.priority_weights:
                    self.priority_weights[canonical] = float(value)
        self.stop_policy = StopPolicy(margin_threshold=margin_threshold)
        self.behavioral_stop_policy = BehavioralStopPolicy(
            evidence_margin_threshold=evidence_margin_threshold,
            minimum_evidence_quality=minimum_evidence_quality,
        )

    def plan(
        self,
        snapshot,
        roi_candidates,
        round_index=0,
        max_actions=8,
        agent_state=None,
        reviewer_availability=None,
    ):
        if agent_state is not None:
            return self._plan_from_state(
                snapshot,
                roi_candidates,
                agent_state,
                round_index=round_index,
                max_actions=max_actions,
                reviewer_availability=reviewer_availability,
            )
        return self._plan_legacy(snapshot, roi_candidates, round_index, max_actions)

    def _plan_legacy(self, snapshot, roi_candidates, round_index=0, max_actions=8):
        view = self.reducer.reduce(snapshot)
        ranked = self.hypothesis_engine.rank(view)
        plan_id = "PLAN_{0}_{1:03d}".format(snapshot.snapshot_id, int(round_index))
        if self.stop_policy.diagnostic_ready(ranked, view):
            return PlanDecision(
                plan_id=plan_id,
                snapshot_id=snapshot.snapshot_id,
                decision="stop",
                ranked_hypotheses=ranked,
                selected_question=None,
                selected_action=None,
                stop=True,
                stop_reason="diagnostic_ready",
                unresolved_questions=tuple(),
            )
        questions = self.question_generator.generate(ranked, view)
        selected_question = questions[0] if questions else None
        actions = tuple()
        for question in questions:
            candidate_actions = self.action_binder.bind(
                question,
                roi_candidates,
                snapshot,
                plan_id,
            )
            if candidate_actions:
                selected_question = question
                actions = candidate_actions
                break
        if not actions and self._needs_quality_review(snapshot):
            quality_question = self.question_generator._question("Q_QUALITY")
            quality_actions = self.action_binder.bind(
                quality_question,
                roi_candidates,
                snapshot,
                plan_id,
            )
            if quality_actions:
                selected_question = quality_question
                actions = quality_actions
        reason = self.stop_policy.stop_reason(
            ranked,
            view,
            actions,
            int(round_index),
            int(max_actions),
            roi_candidates,
        )
        unresolved = []
        if ranked:
            unresolved.extend(ranked[0].missing_required_evidence)
            if ranked[0].dysplasia_state in ("unassessed", "not_evaluable", "conflicting"):
                unresolved.append("high_grade_or_definite_dysplasia")
        unresolved.extend(view.conflicts)
        if reason is not None:
            return PlanDecision(
                plan_id=plan_id,
                snapshot_id=snapshot.snapshot_id,
                decision="stop",
                ranked_hypotheses=ranked,
                selected_question=selected_question,
                selected_action=None,
                stop=True,
                stop_reason=reason,
                unresolved_questions=tuple(sorted(set(unresolved))),
            )
        return PlanDecision(
            plan_id=plan_id,
            snapshot_id=snapshot.snapshot_id,
            decision="invoke_reviewer",
            ranked_hypotheses=ranked,
            selected_question=selected_question,
            selected_action=actions[0],
            stop=False,
            stop_reason=None,
            unresolved_questions=tuple(sorted(set(unresolved))),
        )

    def _plan_from_state(
        self,
        snapshot,
        roi_candidates,
        agent_state,
        round_index=0,
        max_actions=8,
        reviewer_availability=None,
    ):
        state = agent_state if isinstance(agent_state, AgentState) else AgentState.from_dict(agent_state)
        if state.ledger_snapshot_id != snapshot.snapshot_id:
            raise ValueError("Planning AgentState does not reference the current Ledger snapshot")
        availability = defaultdict(lambda: True)
        availability.update(dict(reviewer_availability or {}))
        view = self.reducer.reduce(snapshot, active_evidence_ids=state.active_evidence_ids)
        ranked = self._assess_state(state, view)
        plan_id = "PLAN_{0}_{1:03d}".format(snapshot.snapshot_id, int(round_index))
        caused_by = (
            tuple(state.belief_history[-1].new_evidence_ids)
            if state.belief_history
            else tuple()
        )
        active_relations = tuple(
            relation.relation_id
            for relation in state.evidence_relations
            if relation.relation_type
            in ("true_contradiction", "quality_disagreement", "spatial_heterogeneity")
        )
        if (
            str(getattr(state, "hypothesis_seed_status", "")) == "model_unavailable"
            and not self._candidate_ids(state)
        ):
            return PlanDecision(
                plan_id=plan_id,
                snapshot_id=snapshot.snapshot_id,
                decision="stop",
                ranked_hypotheses=ranked,
                selected_question=None,
                selected_action=None,
                stop=True,
                stop_reason="top3_unavailable",
                unresolved_questions=("top3_unavailable",),
                input_state_id=state.state_id,
                termination_status="unresolved_stop",
                selected_discriminator_id=None,
                priority_trace={
                    "reason": "dsmil_top3_unavailable",
                    "hypothesis_seed_status": state.hypothesis_seed_status,
                },
                caused_by_evidence_ids=caused_by,
                active_relation_ids=active_relations,
            )
        coverage_status = str(getattr(state, "top3_coverage_status", "unavailable"))
        if coverage_status in ("insufficient", "all_contradicted"):
            return PlanDecision(
                plan_id=plan_id,
                snapshot_id=snapshot.snapshot_id,
                decision="stop",
                ranked_hypotheses=ranked,
                selected_question=None,
                selected_action=None,
                stop=True,
                stop_reason="top3_coverage_insufficient",
                unresolved_questions=("top3_coverage_insufficient",),
                input_state_id=state.state_id,
                termination_status="unresolved_stop",
                selected_discriminator_id=None,
                priority_trace={
                    "reason": "fixed_top3_contradicted",
                    "top3_coverage_status": coverage_status,
                    "candidate_hypothesis_ids": list(self._candidate_ids(state)),
                },
                caused_by_evidence_ids=caused_by,
                active_relation_ids=active_relations,
            )
        if self.behavioral_stop_policy.diagnostic_ready(state, ranked, view):
            top_state = state.hypothesis(ranked[0].hypothesis_id)
            second_score = (
                state.hypothesis(ranked[1].hypothesis_id).evidence_score
                if len(ranked) > 1
                else 0.0
            )
            return PlanDecision(
                plan_id=plan_id,
                snapshot_id=snapshot.snapshot_id,
                decision="stop",
                ranked_hypotheses=ranked,
                selected_question=None,
                selected_action=None,
                stop=True,
                stop_reason="diagnostic_ready",
                unresolved_questions=tuple(),
                input_state_id=state.state_id,
                termination_status="sufficient_evidence_stop",
                selected_discriminator_id=None,
                priority_trace={
                    "reason": "critical_discriminator_coverage_and_margin",
                    "top_hypothesis_id": top_state.hypothesis_id,
                    "evidence_score_margin": top_state.evidence_score - second_score,
                    "diagnostic_scope_status": state.diagnostic_scope_status,
                },
                caused_by_evidence_ids=caused_by,
                active_relation_ids=active_relations,
            )

        question_rows = self._state_questions(
            state,
            ranked,
            view,
            roi_candidates,
            availability,
        )
        selected_question = None
        selected_discriminator = None
        selected_actions = tuple()
        selected_trace = {}
        for priority_tuple, discriminator, question, trace, allow_recheck in question_rows:
            if not availability[question.reviewer_id]:
                continue
            candidate_pool = (
                self._conflict_recheck_candidates(
                    snapshot,
                    state,
                    question,
                    roi_candidates,
                )
                if allow_recheck
                else roi_candidates
            )
            candidate_actions = self.action_binder.bind(
                question,
                candidate_pool,
                snapshot,
                plan_id,
                allow_recheck=allow_recheck,
                discriminative_value=_clamp(
                    0.50 * float(question.priority)
                    + 0.50 * float(trace.get("morphology_information_gain", 0.0))
                ),
                priority_components={
                    "morphology_information_gain": float(
                        trace.get("morphology_information_gain", 0.0)
                    ),
                    "priority": float(trace.get("priority", 0.0)),
                },
            )
            if not candidate_actions:
                continue
            selected_question = question
            selected_discriminator = discriminator
            selected_actions = candidate_actions
            selected_trace = dict(trace)
            selected_trace["action_score"] = candidate_actions[0].score
            selected_trace["chosen_roi_id"] = candidate_actions[0].roi_id
            selected_trace["chosen_scale"] = candidate_actions[0].scale
            break

        if not selected_actions and self._needs_quality_review(snapshot):
            question = self.question_generator._question("Q_QUALITY")
            if availability[question.reviewer_id]:
                quality_actions = self.action_binder.bind(
                    question,
                    roi_candidates,
                    snapshot,
                    plan_id,
                )
                if quality_actions:
                    selected_question = question
                    selected_discriminator = next(
                        (
                            item
                            for item in state.discriminators
                            if item.discriminator_id == question.question_id
                        ),
                        None,
                    )
                    selected_actions = quality_actions
                    selected_trace = {
                        "reason": "quality_recovery",
                        "chosen_roi_id": quality_actions[0].roi_id,
                        "chosen_scale": quality_actions[0].scale,
                    }

        termination_status, legacy_reason = self.behavioral_stop_policy.decide(
            state,
            ranked,
            view,
            selected_actions,
            int(round_index),
            int(max_actions),
            roi_candidates,
        )
        unresolved = tuple(
            sorted(
                set(
                    feature
                    for discriminator in state.discriminators
                    if discriminator.status != "resolved"
                    for feature in discriminator.feature_ids
                )
            )
        )
        if termination_status != "continue":
            return PlanDecision(
                plan_id=plan_id,
                snapshot_id=snapshot.snapshot_id,
                decision="stop",
                ranked_hypotheses=ranked,
                selected_question=selected_question,
                selected_action=None,
                stop=True,
                stop_reason=legacy_reason,
                unresolved_questions=unresolved,
                input_state_id=state.state_id,
                termination_status=termination_status,
                selected_discriminator_id=(
                    selected_discriminator.discriminator_id if selected_discriminator else None
                ),
                priority_trace=selected_trace,
                caused_by_evidence_ids=caused_by,
                active_relation_ids=active_relations,
            )
        return PlanDecision(
            plan_id=plan_id,
            snapshot_id=snapshot.snapshot_id,
            decision="invoke_reviewer",
            ranked_hypotheses=ranked,
            selected_question=selected_question,
            selected_action=selected_actions[0],
            stop=False,
            stop_reason=None,
            unresolved_questions=unresolved,
            input_state_id=state.state_id,
            termination_status="continue",
            selected_discriminator_id=(
                selected_discriminator.discriminator_id if selected_discriminator else None
            ),
            priority_trace=selected_trace,
            caused_by_evidence_ids=caused_by,
            active_relation_ids=active_relations,
        )

    def _assess_state(self, state, view):
        return assess_state(self.knowledge_base, state, view)

    @staticmethod
    def _candidate_ids(state):
        return candidate_ids(state)

    def _pairwise_effect(
        self,
        feature_id,
        hypothesis_id,
        question,
        outcome="present",
        peer_hypothesis_id=None,
    ):
        pairwise_getter = getattr(self.knowledge_base, "pairwise_effect", None)
        if callable(pairwise_getter) and peer_hypothesis_id is not None:
            # A pairwise profile is optional.  The fallback below derives a
            # signed effect from the existing FeatureRule API.
            try:
                value = pairwise_getter(
                    feature_id,
                    hypothesis_id,
                    peer_hypothesis_id,
                    outcome,
                )
                if value is not None:
                    return float(value)
            except (TypeError, ValueError, KeyError):
                pass
        rules = {
            rule.feature_id: rule
            for rule in self.knowledge_base.feature_rules(hypothesis_id)
        }
        rule = rules.get(feature_id)
        if rule is None:
            return 0.0
        direction = (
            rule.present_effect
            if outcome == "present"
            else rule.adequate_absent_effect
        )
        return _direction_sign(direction) * _safe_feature_strength(
            self.knowledge_base, feature_id
        ) * float(rule.diagnostic_weight)

    def _observability(self, roi_candidates, question):
        compatible = [
            roi
            for roi in roi_candidates
            if float(roi.scale) in question.allowed_scales
            and (
                not roi.allowed_reviewers
                or question.reviewer_id in roi.allowed_reviewers
            )
            and set(
                QUESTION_FEATURE_BUNDLES.get(
                    question.question_id, (question.target_feature,)
                )
            ).issubset(set(roi.candidate_features))
        ]
        if not compatible:
            return 0.0
        values = []
        features = QUESTION_FEATURE_BUNDLES.get(
            question.question_id, (question.target_feature,)
        )
        for roi in compatible:
            profile_weights = []
            scale_matches = []
            for feature_id in features:
                profile_getter = getattr(self.knowledge_base, "feature_profile", None)
                profile = profile_getter(feature_id) if callable(profile_getter) else None
                if profile is None:
                    profile_weights.append(1.0)
                    scale_matches.append(1.0)
                else:
                    profile_weights.append(float(getattr(profile, "observability_weight", 1.0)))
                    preferred = tuple(getattr(profile, "preferred_scales", ()) or ())
                    scale_matches.append(
                        1.0
                        if not preferred or any(abs(float(roi.scale) - value) <= 1e-6 for value in preferred)
                        else 0.50
                    )
            profile_observability = sum(profile_weights) / float(max(1, len(profile_weights)))
            scale_match = sum(scale_matches) / float(max(1, len(scale_matches)))
            values.append(
                _clamp(
                    0.30 * float(roi.suitability)
                    + 0.20 * float(roi.spatial_coverage)
                    + 0.20 * (1.0 - float(getattr(roi, "estimated_cost", 0.0)))
                    + 0.15 * profile_observability
                    + 0.15 * scale_match
                )
            )
        return max(values) if values else 0.0

    def _morphology_information_gain(self, state, ranked, question, roi_candidates):
        if not ranked or question.question_id in ("Q_DYSPLASIA", "Q_QUALITY"):
            return 0.0, {"pairwise_gain": 0.0, "observability": 0.0}
        candidate_ids = {item.hypothesis_id for item in ranked}
        total = sum(max(0.0, item.plausibility_score) for item in ranked)
        beliefs = {
            item.hypothesis_id: (
                item.plausibility_score / total if total > 0.0 else 1.0 / len(ranked)
            )
            for item in ranked
        }
        features = QUESTION_FEATURE_BUNDLES.get(
            question.question_id, (question.target_feature,)
        )
        target_hypotheses = [item.hypothesis_id for item in ranked]
        pairwise_gain = 0.0
        pairwise_deltas = {}
        for index, first_id in enumerate(target_hypotheses):
            for second_id in target_hypotheses[index + 1 :]:
                first_delta = sum(
                    self._pairwise_effect(
                        feature_id,
                        first_id,
                        question,
                        "present",
                        peer_hypothesis_id=second_id,
                    )
                    for feature_id in features
                )
                second_delta = sum(
                    self._pairwise_effect(
                        feature_id,
                        second_id,
                        question,
                        "present",
                        peer_hypothesis_id=first_id,
                    )
                    for feature_id in features
                )
                pairwise_deltas["{0}|{1}".format(first_id, second_id)] = {
                    first_id: first_delta,
                    second_id: second_delta,
                }
                pairwise_gain += (
                    beliefs[first_id]
                    * beliefs[second_id]
                    * abs(first_delta - second_delta)
                )
        # Pairwise tables already carry the literature-informed magnitude.  If
        # a pair is not configured, _pairwise_effect falls back to the regular
        # FeatureRule multiplied by feature strength.  Multiplying here again
        # would double-count that strength.
        strength = 1.0
        observability = self._observability(roi_candidates, question)
        gain = _clamp(pairwise_gain * strength * observability)
        return gain, {
            "pairwise_gain": pairwise_gain,
            "feature_strength": max(
                (_safe_feature_strength(self.knowledge_base, feature_id) for feature_id in features),
                default=0.0,
            ),
            "observability": observability,
            "pairwise_hypothesis_deltas": pairwise_deltas,
            "candidate_hypothesis_ids": sorted(candidate_ids),
        }

    def _state_questions(self, state, ranked, view, roi_candidates, reviewer_availability):
        if not ranked:
            return tuple()
        top = ranked[0]
        top_pair_ids = {item.hypothesis_id for item in ranked[:2]}
        candidate_ids = {item.hypothesis_id for item in ranked}
        top_state = state.hypothesis(top.hypothesis_id)
        question_by_id = {item.question_id: item for item in self.knowledge_base.questions}
        active_conflict_features = {
            relation.feature_id
            for relation in state.evidence_relations
            if relation.relation_type in ("true_contradiction", "quality_disagreement")
        }
        rows = []
        for discriminator in state.discriminators:
            question = question_by_id.get(discriminator.discriminator_id)
            if question is None or question.question_id == "Q_QUALITY":
                continue
            is_dysplasia = question.question_id == "Q_DYSPLASIA"
            if is_dysplasia:
                if state.dysplasia_assessment is not None:
                    # The Orchestrator owns this task and has already reserved
                    # its execution budget, independently of this Planner.
                    continue
                if not (
                    top.decision_ready
                    and top.dysplasia_state not in ("supported", "not_supported")
                ):
                    continue
            elif not (
                top_pair_ids.intersection(
                    set(discriminator.target_hypothesis_ids).intersection(candidate_ids)
                )
                or set(discriminator.feature_ids).intersection(
                    set(top_state.missing_required_features)
                )
            ):
                continue
            conflict_recheck = bool(
                set(
                    QUESTION_FEATURE_BUNDLES.get(
                        question.question_id,
                        tuple(discriminator.feature_ids),
                    )
                ).intersection(active_conflict_features)
            )
            if discriminator.status == "resolved" and not conflict_recheck:
                continue
            target_scores = [
                state.hypothesis(hypothesis_id).evidence_score
                for hypothesis_id in discriminator.target_hypothesis_ids
                if hypothesis_id in candidate_ids
            ]
            ambiguity = (
                1.0 / (1.0 + abs(max(target_scores) - min(target_scores)))
                if len(target_scores) >= 2
                else 0.5
            )
            evidence_gap = {
                "unresolved": 1.0,
                "conflicting": 1.0,
                "spatially_heterogeneous": 0.60,
                "blocked": 0.0,
                "unavailable": 0.0,
                "resolved": 0.0,
            }[discriminator.status]
            target_features = QUESTION_FEATURE_BUNDLES.get(
                question.question_id,
                (question.target_feature,),
            )
            compatible_rois = [
                roi
                for roi in roi_candidates
                if float(roi.scale) in question.allowed_scales
                and (
                    not roi.allowed_reviewers
                    or question.reviewer_id in roi.allowed_reviewers
                )
                and set(target_features).issubset(set(roi.candidate_features))
            ]
            expected_quality = max(
                (
                    roi.suitability * max(0.25, roi.spatial_coverage)
                    for roi in compatible_rois
                ),
                default=0.0,
            )
            reviewer_available = bool(reviewer_availability[question.reviewer_id])
            morphology_gain, morphology_trace = self._morphology_information_gain(
                state,
                ranked,
                question,
                roi_candidates,
            )
            required_bonus = 1.0 if set(target_features).intersection(
                set(top_state.missing_required_features)
            ) else 0.0
            spatial_novelty = _clamp(1.0 - self._question_redundancy(
                view,
                question,
            ))
            dysplasia_value = 0.0
            if is_dysplasia and top.dysplasia_applicability == "class_defining":
                dysplasia_value = 1.0
            components = {
                "diagnostic_ambiguity": _clamp(ambiguity),
                "discriminator_weight": discriminator.importance,
                "evidence_gap": evidence_gap,
                "reviewer_availability": 1.0 if reviewer_available else 0.0,
                "expected_evidence_quality": expected_quality,
                "morphology_information_gain": morphology_gain,
                "unresolved_required_bonus": required_bonus,
                "roi_quality": expected_quality,
                "spatial_novelty": spatial_novelty,
                "dysplasia_information_value": dysplasia_value,
            }
            priority = (
                self.priority_weights["morphology_information_gain"]
                * components["morphology_information_gain"]
                + self.priority_weights["unresolved_required"]
                * components["unresolved_required_bonus"]
                + self.priority_weights["roi_quality"]
                * components["roi_quality"]
                + self.priority_weights["spatial_novelty"]
                * components["spatial_novelty"]
                + self.priority_weights["dysplasia_information_value"]
                * components["dysplasia_information_value"]
                + self.priority_weights["reviewer_availability"]
                * components["reviewer_availability"]
            )
            if conflict_recheck:
                priority += 0.50
            priority *= components["evidence_gap"]
            # Once morphology is decision-ready, unresolved dysplasia is a
            # hard gate for Chief projection.  Give the dedicated 20x review
            # a floor so another morphology discriminator cannot indefinitely
            # postpone it.
            if is_dysplasia and top.decision_ready:
                priority = max(priority, 0.75)
            trace = dict(components)
            trace.update(morphology_trace)
            trace.update(
                {
                    "priority": priority,
                    "reason": "true_contradiction_recheck" if conflict_recheck else "unresolved_discriminator",
                    "discriminator_id": discriminator.discriminator_id,
                    "reviewer": discriminator.preferred_reviewer,
                    "task_profile": discriminator.task_profile,
                    "preferred_scales": list(discriminator.preferred_scales),
                    "target_hypothesis_ids": list(discriminator.target_hypothesis_ids),
                    "candidate_hypothesis_ids": sorted(candidate_ids),
                }
            )
            if (
                state.hypothesis_seed_status == "available"
                and state.hypothesis_seeds
                and not state.belief_history
            ):
                trace.update(
                    {
                        "reason": "dsmil_seeded_discriminator",
                        "hypothesis_seed_ids": [
                            str(item.get("seed_id", ""))
                            for item in state.hypothesis_seeds
                        ],
                        "initial_ranking_source": "external_dsmil_hypothesis_seed",
                    }
                )
            rows.append(
                (
                    (-priority, question.question_id),
                    discriminator,
                    question,
                    trace,
                    conflict_recheck,
                )
            )
        rows.sort(key=lambda item: item[0])
        return tuple(rows)

    @staticmethod
    def _question_redundancy(view, question):
        features = QUESTION_FEATURE_BUNDLES.get(
            question.question_id, (question.target_feature,)
        )
        values = []
        for feature_id in features:
            feature = view.features.get(feature_id)
            if feature is None:
                values.append(0.0)
            else:
                values.append(
                    max(
                        0.0,
                        min(
                            1.0,
                            0.5 * float(feature.spatial_coverage)
                            + 0.5 * float(feature.quality),
                        ),
                    )
                )
        return sum(values) / float(max(1, len(values)))

    @staticmethod
    def _conflict_recheck_candidates(snapshot, state, question, roi_candidates):
        target_features = set(
            QUESTION_FEATURE_BUNDLES.get(question.question_id, (question.target_feature,))
        )
        active_ids = set(state.active_evidence_ids)
        records = {record.evidence_id: record for record in snapshot.records}
        related_records = []
        for relation in state.evidence_relations:
            if relation.relation_type not in ("true_contradiction", "quality_disagreement"):
                continue
            if relation.feature_id not in target_features:
                continue
            for evidence_id in relation.evidence_ids:
                record = records.get(evidence_id)
                if record is not None and evidence_id in active_ids:
                    related_records.append(record)
        if not related_records:
            return tuple()
        output = []
        for candidate in roi_candidates:
            for record in related_records:
                same_roi = bool(record.roi_id and record.roi_id == candidate.roi_id)
                overlap = bbox_iou(record.level0_bbox, candidate.level0_bbox)
                scale_compatible = bool(
                    record.scale is None
                    or max(float(record.scale), float(candidate.scale))
                    / min(float(record.scale), float(candidate.scale))
                    <= 2.0 + 1e-9
                )
                if scale_compatible and (same_roi or overlap >= 0.80):
                    output.append(candidate)
                    break
        return tuple(output)

    @staticmethod
    def _needs_quality_review(snapshot):
        return any(
            record.evidence_type == "reviewer_evidence"
            and record.status == "not_evaluable"
            for record in snapshot.records
        )


