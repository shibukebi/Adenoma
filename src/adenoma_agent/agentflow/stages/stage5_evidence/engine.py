from adenoma_agent.agentflow.contracts.validation import L1ValidationError
import hashlib
import json
import math
import re
from pathlib import Path
from collections import defaultdict
from dataclasses import replace
from typing import Mapping, Optional, Sequence, Tuple

from adenoma_agent.agentflow.contracts.domain import EvidenceEffect, EvidenceRecord, EvidenceRelation, LedgerSnapshot
from adenoma_agent.agentflow.knowledge import FeatureRule, KnowledgeBase, default_knowledge_base
from adenoma_agent.agentflow.contracts.state import AgentState, BeliefUpdate, ContradictionState, DiscriminatorState, HypothesisState, TerminationState
from .hypothesis_update import update_hypothesis_states
from .consistency import DiagnosticConsistencyChecker
from .normalization import EvidenceNormalizer
from .confidence import DiagnosticConfidencePolicy
from .groups import partition_evidence, project_evidence_groups
from adenoma_agent.agentflow.contracts.evidence_groups import EVIDENCE_GROUP_POLICY, evidence_group


def softmax_uncalibrated(scores):
    """Return deterministic ranking weights; these are not clinical probabilities."""

    values = [float(value) for value in scores]
    if not values:
        return tuple()
    offset = max(values)
    exponentials = [math.exp(value - offset) for value in values]
    denominator = sum(exponentials)
    return tuple(value / denominator for value in exponentials)


def bbox_iou(first, second):
    first = tuple(first or ())
    second = tuple(second or ())
    if len(first) != 4 or len(second) != 4:
        return 0.0
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = first_area + second_area - intersection
    return float(intersection) / float(union) if union > 0 else 0.0


def _safe_token(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def _stable_id(prefix, values):
    body = "\x1f".join(str(value) for value in values)
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
    return "{0}_{1}".format(prefix, digest)


class EvidenceEngine(object):
    """Recompute hypothesis-relative belief state from active immutable evidence.

    Current Stage 1 states use the five-operation assessment pipeline. Explicit
    legacy states retain their feature-record scoring contract for replay.
    Observations and classifier seeds remain separate from diagnostic effects.
    """

    def __init__(self, knowledge_base=None, policy=None, decision_policy=None):
        self.knowledge_base = knowledge_base or default_knowledge_base()
        configured = dict(self.knowledge_base.evidence_scoring or {})
        configured.update(dict(policy or {}))
        from .chief_assessment import RESEARCH_POLICY, digest, SYSTEM_PROMPT
        configured["chief_evidence_research_policy"] = dict(RESEARCH_POLICY, prompt_hash=digest(SYSTEM_PROMPT))
        configured["consistency_policy_version"] = "scope_aware_consistency_v2"
        from ..stage2_planning.transport import DEEPSEEK_GENERATION_POLICY
        configured["deepseek_generation_policy"] = DEEPSEEK_GENERATION_POLICY
        from adenoma_agent.agentflow.contracts.independent import ASSESSMENT_VERSION,CONSUMPTION_POLICY
        configured['chief_target_relation_contract'] = dict(schema=ASSESSMENT_VERSION,consumption=CONSUMPTION_POLICY,prompt_hash=hashlib.sha256((Path(__file__).resolve().parents[5]/'projects/agentflow/prompts/independent_target_relations_v2.md').read_bytes()).hexdigest(),fusion_prompt_hash=hashlib.sha256((Path(__file__).resolve().parents[5]/'projects/agentflow/prompts/neutral_target_fusion_relations_v2.md').read_bytes()).hexdigest())
        self.policy = configured
        self.decision_policy = decision_policy if isinstance(decision_policy, DiagnosticConfidencePolicy) else DiagnosticConfidencePolicy(decision_policy)
        self.overlap_correlation_iou = float(configured.get("overlap_correlation_iou", 0.50))
        self.true_contradiction_iou = float(configured.get("true_contradiction_iou", 0.80))
        self.minimum_correlated_independence = float(
            configured.get("minimum_correlated_independence", 0.10)
        )
        self.relation_quality_threshold = float(configured.get("relation_quality_threshold", 0.50))
        for name, value in (
            ("overlap_correlation_iou", self.overlap_correlation_iou),
            ("true_contradiction_iou", self.true_contradiction_iou),
            ("minimum_correlated_independence", self.minimum_correlated_independence),
            ("relation_quality_threshold", self.relation_quality_threshold),
        ):
            if not math.isfinite(value) or value < 0.0 or value > 1.0:
                raise ValueError("{0} must be in [0, 1]".format(name))
        self._rules = {
            hypothesis.hypothesis_id: {
                rule.feature_id: rule
                for rule in self.knowledge_base.feature_rules(hypothesis.hypothesis_id)
            }
            for hypothesis in self.knowledge_base.hypotheses
        }
        self.consistency = DiagnosticConsistencyChecker()
        self.normalizer = EvidenceNormalizer(self.overlap_correlation_iou, self.minimum_correlated_independence)

    @property
    def policy_fingerprint(self):
        payload = {
            'evidence_group_policy': EVIDENCE_GROUP_POLICY,
            'knowledge_version': self.knowledge_base.version, 'policy': self.policy,
            'feature_rules': {key: {feature: rule.to_dict() for feature, rule in rules.items()} for key, rules in self._rules.items()},
            'assessment_rules': self.knowledge_base.assessment_rules,
            'required_assessments': {hypothesis.hypothesis_id: hypothesis.required_assessments for hypothesis in self.knowledge_base.hypotheses},
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode('utf-8')).hexdigest()

    def initialize_state(self, case_id, *args, include_legacy_discriminators=True, **kwargs):
        from adenoma_agent.agentflow.contracts.state import initialize_agent_state
        decision_version = kwargs.pop('decision_policy_version', 'assessment_readiness_v1' if include_legacy_discriminators else self.decision_policy.version)
        return initialize_agent_state(
            case_id, *args, templates=self.knowledge_base.hypotheses,
            questions=self.knowledge_base.questions if include_legacy_discriminators else (),
            evidence_processing_version='legacy_feature_v1' if include_legacy_discriminators else 'assessment_v1',
            decision_policy_version=decision_version, **kwargs,
        )

    def update(self, state, snapshot, round_id=None):
        if not isinstance(state, AgentState):
            state = AgentState.from_dict(state)
        if not isinstance(snapshot, LedgerSnapshot):
            snapshot = LedgerSnapshot(
                snapshot_id=snapshot["snapshot_id"],
                case_id=snapshot["case_id"],
                records=tuple(
                    value if isinstance(value, EvidenceRecord) else EvidenceRecord.from_dict(value)
                    for value in snapshot.get("records", ())
                ),
                created_after_action_id=snapshot.get("created_after_action_id"),
            )
        if state.case_id != snapshot.case_id:
            raise L1ValidationError("AgentState and LedgerSnapshot case_id mismatch")
        if state.termination_state.stopped:
            raise ValueError("Cannot update a terminated AgentState")
        current_round = int(state.round_id + 1 if round_id is None else round_id)
        if current_round <= state.round_id:
            raise ValueError("round_id must increase across AgentState transitions")

        if state.evidence_processing_version == 'assessment_v1':
            from .pipeline import update_assessments
            return update_assessments(self, state, snapshot, current_round, softmax_uncalibrated)

        normalized = self.normalizer.normalize(snapshot.records)
        active_records, dysplasia_records = partition_evidence(normalized.records, legacy=True)
        superseded_ids, independence_by_id = normalized.superseded_ids, normalized.independence
        subtype_ids = {record.evidence_id for record in partition_evidence(snapshot.records, legacy=True)[0]}
        relations = [relation for relation in normalized.relations if set(relation.evidence_ids).issubset(subtype_ids)]
        relations.extend(self._evidence_disagreement_relations(active_records))
        effects = self._effects(active_records, independence_by_id)
        effects, saturation_relations = self._apply_cluster_saturation(effects)
        relations.extend(saturation_relations)
        relations = self._unique_relations(relations)

        scores_after = {item.hypothesis_id: 0.0 for item in state.hypotheses}
        for effect in effects:
            if effect.active:
                scores_after[effect.hypothesis_id] += effect.contribution
        ordered_ids = [item.hypothesis_id for item in state.hypotheses]
        evidence_ranking_values = softmax_uncalibrated([scores_after[item] for item in ordered_ids])
        evidence_ranking = dict(zip(ordered_ids, evidence_ranking_values))
        # Keep the external top-3 prior visible while Reviewer evidence takes
        # the dominant share of the ranking.  This is a ranking mixture, not a
        # calibrated clinical posterior.
        ranking_after = {
            item: 0.30 * state.hypothesis(item).prior_score
            + 0.70 * evidence_ranking[item]
            for item in ordered_ids
        }
        ranking_total = sum(ranking_after.values())
        if ranking_total > 0.0:
            ranking_after = {
                item: value / ranking_total for item, value in ranking_after.items()
            }
        update_id = "UPDATE_{0}_{1:03d}".format(_safe_token(snapshot.snapshot_id), current_round)
        hypotheses = update_hypothesis_states(
            state, active_records, effects, scores_after, ranking_after, update_id,
            rejection_score=self.policy.get("rejection_score", -2.0),
        )
        scope_status = (state.diagnostic_scope_status if state.hypothesis_seed_status == 'available'
                        else self.consistency.scope_status(hypotheses, state.diagnostic_scope_status))
        discriminators = self._discriminator_states(state.discriminators, active_records, relations)
        contradictions = self._contradiction_states(active_records, relations, current_round)
        resolved_ids = tuple(item.discriminator_id for item in discriminators if item.status == "resolved")
        remaining_ids = tuple(item.discriminator_id for item in discriminators if item.status != "resolved")
        previous_evidence_ids = set(state.evidence_history)
        new_evidence_ids = tuple(
            record.evidence_id for record in snapshot.records if record.evidence_id not in previous_evidence_ids
        )
        update = BeliefUpdate(
            update_id=update_id,
            round_id=current_round,
            input_snapshot_id=snapshot.snapshot_id,
            evidence_score_before={item.hypothesis_id: item.evidence_score for item in state.hypotheses},
            evidence_score_after=scores_after,
            belief_before={item.hypothesis_id: item.ranking_score for item in state.hypotheses},
            belief_after=ranking_after,
            new_evidence_ids=new_evidence_ids,
            active_evidence_ids=tuple(record.evidence_id for record in normalized.records),
            effects=effects,
            relations=relations,
            resolved_discriminator_ids=resolved_ids,
            remaining_discriminator_ids=remaining_ids,
        )
        state_id = "STATE_{0}_{1:06d}_{2}".format(
            _safe_token(state.case_id),
            state.state_version + 1,
            _safe_token(snapshot.snapshot_id),
        )
        updated = AgentState(
            state_id=state_id,
            case_id=state.case_id,
            state_version=state.state_version + 1,
            round_id=current_round,
            ledger_snapshot_id=snapshot.snapshot_id,
            case_context=state.case_context,
            hypotheses=hypotheses,
            discriminators=discriminators,
            hypothesis_seeds=state.hypothesis_seeds,
            hypothesis_seed_status=state.hypothesis_seed_status,
            candidate_hypothesis_ids=state.candidate_hypothesis_ids,
            top3_coverage_status=self._top3_coverage_status(
                state,
                hypotheses,
                relations,
            ),
            candidate_transition_history=state.candidate_transition_history,
            observation_history=tuple(
                dict.fromkeys(
                    str(dict(record.metadata or {}).get("observation_id"))
                    for record in snapshot.records
                    if dict(record.metadata or {}).get("observation_id")
                )
            ),
            evidence_history=tuple(record.evidence_id for record in snapshot.records),
            evidence_effects=effects,
            evidence_relations=relations,
            contradictions=contradictions,
            belief_history=tuple(state.belief_history) + (update,),
            reviewer_plan=state.reviewer_plan,
            review_history=state.review_history,
            chief_target_assessments=state.chief_target_assessments,
            tool_reviewer_failures=state.tool_reviewer_failures,
            budget=state.budget,
            diagnostic_scope_status=scope_status,
            termination_state=state.termination_state,
            active_evidence_ids=tuple(record.evidence_id for record in normalized.records),
            superseded_evidence_ids=tuple(sorted(superseded_ids)),
            previous_state_id=state.state_id,
            schema_version=state.schema_version,
            dysplasia_assessment=state.dysplasia_assessment,
            observed_evidence=state.observed_evidence,
            global_morphology=state.global_morphology,
        )
        return project_evidence_groups(updated, dysplasia_records)

    @staticmethod
    def _top3_coverage_status(state, hypotheses, relations):
        candidate_ids = tuple(getattr(state, "candidate_hypothesis_ids", ()) or ())
        if not candidate_ids:
            return "unavailable"
        candidate_states = {
            item.hypothesis_id: item for item in hypotheses
            if item.hypothesis_id in set(candidate_ids)
        }
        if candidate_states and all(item.status == "rejected" for item in candidate_states.values()):
            return "all_contradicted"
        if any(
            relation.relation_type in ("true_contradiction", "quality_disagreement")
            and set(relation.hypothesis_ids).intersection(candidate_ids)
            for relation in relations
        ):
            return "insufficient"
        return "adequate"

    def _initial_discriminator(self, question):
        from adenoma_agent.agentflow.contracts.state import initial_discriminator
        return initial_discriminator(question, self.knowledge_base.hypotheses)

    def _active_records(self, records):
        return self.normalizer._active_records(records)

    def _effects(self, records, independence_by_id):
        output = []
        for record in records:
            cluster_id = self._cluster_id(record)
            for hypothesis in self.knowledge_base.hypotheses:
                rule = self._rules[hypothesis.hypothesis_id].get(record.feature)
                if rule is None:
                    direction = "neutral"
                    diagnostic_weight = 0.0
                    profile_strength = 0.0
                    roles = tuple()
                    kb_rule_id = "{0}:no_relation:{1}:{2}".format(
                        self.knowledge_base.version,
                        hypothesis.hypothesis_id,
                        record.feature,
                    )
                else:
                    direction = self._direction(record, rule)
                    profile_strength = float(getattr(rule, "feature_strength", 1.0))
                    diagnostic_weight = rule.diagnostic_weight * profile_strength
                    roles = rule.roles
                    kb_rule_id = "{0}:feature_rule:{1}:{2}".format(
                        self.knowledge_base.version,
                        hypothesis.hypothesis_id,
                        record.feature,
                    )
                sign = {"support": 1, "oppose": -1, "neutral": 0, "uncertain": 0}[direction]
                output.append(
                    EvidenceEffect(
                        effect_id="EFFECT_{0}_{1}".format(
                            _safe_token(hypothesis.hypothesis_id),
                            _safe_token(record.evidence_id),
                        ),
                        evidence_id=record.evidence_id,
                        hypothesis_id=hypothesis.hypothesis_id,
                        feature_id=record.feature,
                        direction=direction,
                        sign=sign,
                        diagnostic_weight=diagnostic_weight,
                        confidence=record.confidence,
                        quality=(0.0 if record.feature_evaluability == "not_evaluable" else record.quality),
                        independence=independence_by_id.get(record.evidence_id, 1.0),
                        kb_rule_id=kb_rule_id,
                        cluster_id=cluster_id,
                        metadata={
                            "roles": list(roles),
                            "source": record.source,
                            "status": record.status,
                            "feature_evaluability": record.feature_evaluability,
                            "ranking_is_uncalibrated": True,
                            "feature_strength": profile_strength,
                        },
                    )
                )
        return tuple(output)

    @staticmethod
    def _direction(record, rule):
        if record.status == "present":
            return rule.present_effect if rule.present_effect in ("support", "oppose", "neutral") else "uncertain"
        if record.status == "absent" and record.feature_evaluability == "adequate":
            return (
                rule.adequate_absent_effect
                if rule.adequate_absent_effect in ("support", "oppose", "neutral")
                else "uncertain"
            )
        if record.status == "uncertain":
            return "uncertain"
        if record.status in ("not_evaluable", "invocation_failure"):
            return "neutral"
        return "neutral"

    def _apply_cluster_saturation(self, effects):
        output = list(effects)
        positions = defaultdict(list)
        for index, effect in enumerate(output):
            if effect.direction not in ("support", "oppose"):
                continue
            cluster = effect.cluster_id or "evidence:{0}".format(effect.evidence_id)
            key = (effect.hypothesis_id, effect.feature_id, cluster, effect.direction)
            positions[key].append(index)
        relations = []
        for key, indices in sorted(positions.items()):
            if len(indices) <= 1:
                continue
            winner_index = sorted(
                indices,
                key=lambda index: (-abs(output[index].contribution), output[index].effect_id),
            )[0]
            winner = output[winner_index]
            suppressed = []
            for index in indices:
                if index == winner_index:
                    continue
                suppressed.append(output[index].evidence_id)
                output[index] = replace(
                    output[index],
                    active=False,
                    suppressed_by_effect_id=winner.effect_id,
                    contribution=None,
                )
            evidence_ids = tuple(dict.fromkeys((winner.evidence_id,) + tuple(suppressed)))
            if len(evidence_ids) > 1:
                relations.append(
                    EvidenceRelation(
                        relation_id=_stable_id("REL_SATURATION", key + evidence_ids),
                        relation_type="cluster_saturation",
                        evidence_ids=evidence_ids,
                        feature_id=winner.feature_id,
                        hypothesis_ids=(winner.hypothesis_id,),
                        metadata={
                            "cluster_id": winner.cluster_id,
                            "direction": winner.direction,
                            "policy": "max_contribution_per_hypothesis_feature_cluster_direction",
                            "retained_effect_id": winner.effect_id,
                        },
                    )
                )
        return tuple(output), tuple(relations)

    def _discriminator_states(self, previous, records, relations):
        """Compatibility adapter for legacy planner state projections."""
        feature_evidence = defaultdict(list)
        for record in records:
            if record.status in ("present", "absent") and record.feature_evaluability == "adequate":
                feature_evidence[record.feature].append(record.evidence_id)
        feature_relations = defaultdict(list)
        for relation in relations:
            if relation.feature_id:
                feature_relations[relation.feature_id].append(relation)
        output = []
        for item in previous:
            relevant = [
                relation for feature in item.feature_ids
                for relation in feature_relations.get(feature, ())
                if relation.relation_type in (
                    "true_contradiction", "quality_disagreement", "spatial_heterogeneity",
                )
            ]
            if any(relation.relation_type in ("true_contradiction", "quality_disagreement") for relation in relevant):
                status = "conflicting"
            elif any(relation.relation_type == "spatial_heterogeneity" for relation in relevant):
                status = "spatially_heterogeneous"
            elif all(feature_evidence.get(feature) for feature in item.feature_ids):
                status = "resolved"
            else:
                status = "unresolved"
            evidence_ids = tuple(sorted(set(
                evidence_id for feature in item.feature_ids
                for evidence_id in feature_evidence.get(feature, ())
            )))
            output.append(replace(
                item, status=status, resolution_evidence_ids=evidence_ids,
                relation_ids=tuple(sorted(set(relation.relation_id for relation in relevant))),
            ))
        return tuple(output)

    def _evidence_disagreement_relations(self, records):
        return self.consistency.evidence_disagreement_relations(
            records, self.relation_quality_threshold, self.true_contradiction_iou,
        )

    @staticmethod
    def _scales_compatible(first_scale, second_scale):
        return DiagnosticConsistencyChecker._scales_compatible(first_scale, second_scale)

    def _contradiction_states(self, records, relations, round_id):
        return self.consistency.contradiction_states(records, relations, round_id, self._rules)

    @staticmethod
    def _cluster_id(record):
        metadata = dict(record.metadata or {})
        return (
            record.cluster_id
            or metadata.get("evidence_cluster_id")
            or metadata.get("source_cluster_id")
            or record.roi_id
        )

    @staticmethod
    def _record_independence(record):
        return EvidenceNormalizer._record_independence(record)

    @staticmethod
    def _exact_key(record):
        return EvidenceNormalizer._exact_key(record)

    @staticmethod
    def _unique_relations(relations):
        output = []
        seen = set()
        for relation in relations:
            if relation.relation_id in seen:
                continue
            seen.add(relation.relation_id)
            output.append(relation)
        output.sort(key=lambda item: item.relation_id)
        return tuple(output)


def reviewer_observation_to_evidence(
    case_id,
    request,
    observation,
    adjudicated_evidence_ids_by_feature=None,
):
    if observation.schema_version == 'reviewer_observation_v2':
        return []  # Source-bound description is stored separately, never given numeric defaults.
    if observation.quality.get('status_confidence') is None or any(f.status_confidence is None for f in observation.findings):
        raise ValueError('Observation confidence unavailable; numeric evidence conversion forbidden')
    quality_reviewability = str(observation.quality.get("overall_evaluability", "limited"))
    quality_value = 1.0 if quality_reviewability == "adequate" else (0.5 if quality_reviewability == "limited" else 0.0)
    records = []
    adjudication_targets = {
        str(feature_id): tuple(evidence_ids)
        for feature_id, evidence_ids in dict(
            adjudicated_evidence_ids_by_feature or {}
        ).items()
    }
    for finding_group, findings in (
        ("target", observation.findings),
        ("incidental", observation.incidental_findings),
    ):
        for finding in findings:
            evidence_id = (
                "REV_{0}_{1}".format(request.request_id, finding.feature_id)
                if finding_group == "target"
                else "REV_{0}_INCIDENTAL_{1}".format(request.request_id, finding.feature_id)
            )
            superseded_ids = (
                adjudication_targets.get(finding.feature_id, tuple())
                if finding_group == "target"
                and finding.status in ("present", "absent")
                and finding.feature_evaluability == "adequate"
                else tuple()
            )
            records.append(EvidenceRecord(
                evidence_id=evidence_id,
                case_id=case_id,
                evidence_type="reviewer_evidence",
                feature=finding.feature_id,
                status=finding.status,
                confidence=finding.status_confidence,
                source=observation.reviewer,
                source_version=observation.model_version or "unspecified",
                quality=quality_value,
                feature_evaluability=finding.feature_evaluability,
                roi_id=request.primary_roi.roi_id,
                scale=request.primary_roi.scale,
                level0_bbox=request.primary_roi.level0_bbox,
                patch_id=(
                    request.primary_roi.source_patch_ids[0]
                    if len(request.primary_roi.source_patch_ids) == 1
                    else None
                ),
                cluster_id=request.primary_roi.source_cluster_id,
                planner_action_id=request.planner_action_id,
                input_snapshot_id=request.snapshot_id,
                model_version=observation.model_version,
                prompt_version=observation.prompt_version,
                limitations=tuple(finding.limitations) + tuple(observation.limitations),
                metadata={
                    "evidence_group": evidence_group({'task_profile': request.task_profile, 'pipeline_id': request.pipeline_id}, finding.feature_id),
                    "request_id": request.request_id,
                    "observation_id": observation.observation_id,
                    "reviewer_ledger_record_id": "RLR_{0}".format(observation.observation_id),
                    "task_profile": request.task_profile,
                    "assessment_profile": ("standard_colorectal_dysplasia_presence_v1" if request.task_profile == "dysplasia_presence_screening" else "standard_colorectal_dysplasia_v1" if request.task_profile == "mandatory_dysplasia_screening" else None),
                    "pipeline_id": request.pipeline_id,
                    "assessment_id": request.assessment_id,
                    "task_id": request.task_id,
                    "reviewer_id": request.reviewer_id,
                    "scope": finding.scope,
                    "evidence_text": finding.evidence_text,
                    "registry_version": request.registry_version,
                    "image_ref": request.model_input["primary_roi"]["image_ref"],
                    "image_sha256": request.model_input["primary_roi"]["image_sha256"],
                    "pixel_dimensions": request.model_input["primary_roi"]["pixel_dimensions"],
                    "source_patch_ids": list(request.primary_roi.source_patch_ids),
                    "source_cluster_id": request.primary_roi.source_cluster_id,
                    "roi_metadata": dict(request.primary_roi.metadata),
                    "finding_group": finding_group,
                    "observation_mode": request.model_input.get("observation_mode", "registered_feature"),
                    "mapping_status": (
                        "pending"
                    ),
                    "evidence_kind": (
                        "descriptive_morphology"
                    ),
                    "morphological_definition": request.model_input.get("morphological_definition"),
                    "adjudicates_feature_disagreement": bool(superseded_ids),
                },
                supersedes_evidence_ids=superseded_ids,
            ))
    return records

def invocation_failure_evidence(case_id, request, error, attempt_count):
    return EvidenceRecord(
        evidence_id="FAIL_{0}".format(request.request_id),
        case_id=case_id,
        evidence_type="reviewer_invocation_failure",
        feature="reviewer_invocation:{0}".format(request.reviewer),
        status="invocation_failure",
        confidence=1.0,
        source="AgentFlowOrchestrator",
        source_version="v1",
        quality=0.0,
        feature_evaluability="not_evaluable",
        roi_id=request.primary_roi.roi_id,
        scale=request.primary_roi.scale,
        level0_bbox=request.primary_roi.level0_bbox,
        patch_id=(
            request.primary_roi.source_patch_ids[0]
            if len(request.primary_roi.source_patch_ids) == 1
            else None
        ),
        cluster_id=request.primary_roi.source_cluster_id,
        planner_action_id=request.planner_action_id,
        input_snapshot_id=request.snapshot_id,
        limitations=(str(error),),
        metadata={
            "evidence_group": evidence_group({'task_profile': request.task_profile, 'pipeline_id': request.pipeline_id}),
            "task_profile": request.task_profile,
                    "assessment_profile": ("standard_colorectal_dysplasia_presence_v1" if request.task_profile == "dysplasia_presence_screening" else "standard_colorectal_dysplasia_v1" if request.task_profile == "mandatory_dysplasia_screening" else None),
            "pipeline_id": request.pipeline_id,
            "assessment_id": request.assessment_id,
            "task_id": request.task_id,
            "reviewer_id": request.reviewer_id,
            "request_id": request.request_id,
            "reviewer_ledger_record_id": "RLR_FAIL_{0}".format(request.request_id),
            "attempt_count": int(attempt_count),
            "review_status": "rejected_contract",
            "acceptance_status": "rejected_contract",
            "rejection_reason": str(error),
        },
    )
