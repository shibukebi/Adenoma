import math
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence, Tuple

from adenoma_agent.agentflow.contracts.domain import AssessmentResult, DictMixin, EvidenceEffect, EvidenceRelation
from adenoma_agent.agentflow.contracts.tasks import MandatoryAssessmentTask


HYPOTHESIS_STATUSES = (
    "active",
    "strengthened",
    "weakened",
    "rejected",
    "resolved",
    "uncertain",
)
DISCRIMINATOR_STATUSES = (
    "unresolved",
    "resolved",
    "blocked",
    "conflicting",
    "spatially_heterogeneous",
    "unavailable",
)
TERMINATION_DECISIONS = (
    "continue",
    "sufficient_evidence_stop",
    "single_pass_completed",
    "budget_stop",
    "unresolved_stop",
    "failure_stop",
)
DIAGNOSTIC_SCOPE_STATUSES = (
    "adequate",
    "incomplete",
    "out_of_scope_suspected",
)
CONTRADICTION_RESOLUTION_STATUSES = (
    "active",
    "recheck_planned",
    "resolved",
    "blocked",
)
HYPOTHESIS_SEED_STATUSES = (
    "not_provided",
    "available",
    "model_unavailable",
)
TOP3_COVERAGE_STATUSES = (
    "unavailable",
    "adequate",
    "insufficient",
    "all_contradicted",
)


def _bounded(value, name):
    value = float(value)
    if value < 0.0 or value > 1.0:
        raise ValueError("{0} must be in [0, 1]".format(name))
    return value


@dataclass(frozen=True)
class HypothesisState(DictMixin):
    hypothesis_id: str
    pathway: str
    subtype: str
    evidence_score: float = 0.0
    # DSMIL (or uniform) prior is kept separate from Reviewer evidence.  Both
    # are non-clinical ranking quantities.
    prior_score: float = 0.0
    ranking_score: float = 0.0
    status: str = "uncertain"
    supporting_evidence_ids: Tuple[str, ...] = field(default_factory=tuple)
    contradicting_evidence_ids: Tuple[str, ...] = field(default_factory=tuple)
    required_features: Tuple[str, ...] = field(default_factory=tuple)
    observed_required_features: Tuple[str, ...] = field(default_factory=tuple)
    missing_required_features: Tuple[str, ...] = field(default_factory=tuple)
    update_ids: Tuple[str, ...] = field(default_factory=tuple)
    calibrated_prior: Optional[float] = None
    fusion_score: Optional[float] = None
    diagnostic_confidence: Optional[float] = None
    initial_evidence_score: float = 0.0
    required_assessments: Tuple[str, ...] = field(default_factory=tuple)
    completed_assessments: Tuple[str, ...] = field(default_factory=tuple)
    missing_required_assessments: Tuple[str, ...] = field(default_factory=tuple)
    unsatisfied_required_assessments: Tuple[str, ...] = field(default_factory=tuple)
    subtype_evidence: Mapping[str, Any] = field(default_factory=dict)
    dysplasia_evidence: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.hypothesis_id:
            raise ValueError("hypothesis_id is required")
        if self.status not in HYPOTHESIS_STATUSES:
            raise ValueError("Unsupported hypothesis status: {0}".format(self.status))
        if not math.isfinite(float(self.initial_evidence_score)):
            raise ValueError('initial_evidence_score must be finite')
        object.__setattr__(self, 'initial_evidence_score', float(self.initial_evidence_score))
        object.__setattr__(self, 'subtype_evidence', dict(self.subtype_evidence))
        object.__setattr__(self, 'dysplasia_evidence', dict(self.dysplasia_evidence))
        object.__setattr__(self, "evidence_score", float(self.evidence_score))
        object.__setattr__(self, "prior_score", _bounded(self.prior_score, "prior_score"))
        object.__setattr__(self, "ranking_score", _bounded(self.ranking_score, "ranking_score"))
        for name in ('calibrated_prior', 'diagnostic_confidence'):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, _bounded(getattr(self, name), name))
        if self.fusion_score is not None and not math.isfinite(float(self.fusion_score)):
            raise ValueError('fusion_score must be finite')
        for name in (
            "supporting_evidence_ids",
            "contradicting_evidence_ids",
            "required_features",
            "observed_required_features",
            "missing_required_features",
            "update_ids", "required_assessments", "completed_assessments", "missing_required_assessments", "unsatisfied_required_assessments",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))

    @classmethod
    def from_dict(cls, payload):
        return cls(**payload)


@dataclass(frozen=True)
class DiscriminatorState(DictMixin):
    discriminator_id: str
    target_hypothesis_ids: Tuple[str, ...]
    feature_ids: Tuple[str, ...]
    preferred_reviewer: str
    task_profile: str
    preferred_scales: Tuple[float, ...]
    importance: float
    status: str = "unresolved"
    resolution_evidence_ids: Tuple[str, ...] = field(default_factory=tuple)
    relation_ids: Tuple[str, ...] = field(default_factory=tuple)
    last_action_id: Optional[str] = None

    def __post_init__(self):
        if not self.discriminator_id or not self.feature_ids:
            raise ValueError("discriminator_id and feature_ids are required")
        if self.status not in DISCRIMINATOR_STATUSES:
            raise ValueError("Unsupported discriminator status: {0}".format(self.status))
        object.__setattr__(self, "target_hypothesis_ids", tuple(self.target_hypothesis_ids))
        object.__setattr__(self, "feature_ids", tuple(self.feature_ids))
        object.__setattr__(self, "preferred_scales", tuple(float(value) for value in self.preferred_scales))
        object.__setattr__(self, "importance", _bounded(self.importance, "importance"))
        object.__setattr__(self, "resolution_evidence_ids", tuple(self.resolution_evidence_ids))
        object.__setattr__(self, "relation_ids", tuple(self.relation_ids))

    @classmethod
    def from_dict(cls, payload):
        return cls(**payload)


@dataclass(frozen=True)
class ContradictionState(DictMixin):
    contradiction_id: str
    feature_id: str
    target_roi_ids: Tuple[str, ...]
    evidence_ids: Tuple[str, ...]
    affected_hypothesis_ids: Tuple[str, ...]
    severity: float
    resolution_status: str = "active"
    relation_type: str = "true_contradiction"
    round_created: int = 0

    def __post_init__(self):
        if not self.contradiction_id or not self.feature_id:
            raise ValueError("contradiction_id and feature_id are required")
        if self.resolution_status not in CONTRADICTION_RESOLUTION_STATUSES:
            raise ValueError("Unsupported contradiction resolution status")
        object.__setattr__(self, "target_roi_ids", tuple(self.target_roi_ids))
        object.__setattr__(self, "evidence_ids", tuple(self.evidence_ids))
        object.__setattr__(self, "affected_hypothesis_ids", tuple(self.affected_hypothesis_ids))
        object.__setattr__(self, "severity", _bounded(self.severity, "severity"))
        object.__setattr__(self, "round_created", int(self.round_created))

    @classmethod
    def from_dict(cls, payload):
        return cls(**payload)


@dataclass(frozen=True)
class BeliefUpdate(DictMixin):
    update_id: str
    round_id: int
    input_snapshot_id: str
    evidence_score_before: Mapping[str, float]
    evidence_score_after: Mapping[str, float]
    belief_before: Mapping[str, float]
    belief_after: Mapping[str, float]
    new_evidence_ids: Tuple[str, ...]
    active_evidence_ids: Tuple[str, ...]
    effects: Tuple[EvidenceEffect, ...]
    relations: Tuple[EvidenceRelation, ...]
    assessment_results: Tuple[AssessmentResult, ...] = field(default_factory=tuple)
    resolved_discriminator_ids: Tuple[str, ...] = field(default_factory=tuple)
    remaining_discriminator_ids: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self):
        if not self.update_id or not self.input_snapshot_id:
            raise ValueError("update_id and input_snapshot_id are required")
        if int(self.round_id) < 0:
            raise ValueError("round_id must be non-negative")
        object.__setattr__(self, "round_id", int(self.round_id))
        for name in ("evidence_score_before", "evidence_score_after", "belief_before", "belief_after"):
            object.__setattr__(self, name, {str(key): float(value) for key, value in dict(getattr(self, name)).items()})
        for name in (
            "new_evidence_ids",
            "active_evidence_ids",
            "resolved_discriminator_ids",
            "remaining_discriminator_ids",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "effects", tuple(self.effects))
        object.__setattr__(self, "relations", tuple(self.relations))
        object.__setattr__(
            self,
            "assessment_results",
            tuple(
                value if isinstance(value, AssessmentResult) else AssessmentResult(**value)
                for value in self.assessment_results
            ),
        )

    @classmethod
    def from_dict(cls, payload):
        item = dict(payload)
        item["effects"] = tuple(
            value if isinstance(value, EvidenceEffect) else EvidenceEffect.from_dict(value)
            for value in item.get("effects", ())
        )
        item["relations"] = tuple(
            value if isinstance(value, EvidenceRelation) else EvidenceRelation.from_dict(value)
            for value in item.get("relations", ())
        )
        item["assessment_results"] = tuple(
            value if isinstance(value, AssessmentResult) else AssessmentResult(**value)
            for value in item.get("assessment_results", ())
        )
        return cls(**item)


@dataclass(frozen=True)
class TerminationState(DictMixin):
    decision: str = "continue"
    reason: Optional[str] = None
    round_id: int = 0
    criteria: Mapping[str, Any] = field(default_factory=dict)
    unresolved_discriminator_ids: Tuple[str, ...] = field(default_factory=tuple)
    blocking_relation_ids: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self):
        if self.decision not in TERMINATION_DECISIONS:
            raise ValueError("Unsupported termination decision: {0}".format(self.decision))
        if int(self.round_id) < 0:
            raise ValueError("round_id must be non-negative")
        if self.decision == "continue" and self.reason is not None:
            raise ValueError("continue termination state must not have a stop reason")
        if self.decision != "continue" and not self.reason:
            raise ValueError("stop termination state requires a reason")
        object.__setattr__(self, "round_id", int(self.round_id))
        object.__setattr__(self, "criteria", dict(self.criteria or {}))
        object.__setattr__(self, "unresolved_discriminator_ids", tuple(self.unresolved_discriminator_ids))
        object.__setattr__(self, "blocking_relation_ids", tuple(self.blocking_relation_ids))

    @property
    def stopped(self):
        return self.decision != "continue"

    @classmethod
    def from_dict(cls, payload):
        return cls(**payload)


@dataclass(frozen=True)
class AgentState(DictMixin):
    state_id: str
    case_id: str
    state_version: int
    round_id: int
    ledger_snapshot_id: Optional[str]
    case_context: Mapping[str, Any]
    hypotheses: Tuple[HypothesisState, ...]
    discriminators: Tuple[DiscriminatorState, ...]
    hypothesis_seeds: Tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    hypothesis_seed_status: str = "not_provided"
    # When DSMIL is available this is the immutable candidate boundary used by
    # the current Planner.  The full seven-hypothesis state is retained for
    # provenance and backward-compatible replay.
    candidate_hypothesis_ids: Tuple[str, ...] = field(default_factory=tuple)
    top3_coverage_status: str = "unavailable"
    candidate_transition_history: Tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    observation_history: Tuple[str, ...] = field(default_factory=tuple)
    evidence_history: Tuple[str, ...] = field(default_factory=tuple)
    evidence_effects: Tuple[EvidenceEffect, ...] = field(default_factory=tuple)
    evidence_relations: Tuple[EvidenceRelation, ...] = field(default_factory=tuple)
    assessment_results: Tuple[AssessmentResult, ...] = field(default_factory=tuple)
    contradictions: Tuple[ContradictionState, ...] = field(default_factory=tuple)
    belief_history: Tuple[BeliefUpdate, ...] = field(default_factory=tuple)
    reviewer_plan: Optional[Mapping[str, Any]] = None
    review_history: Tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    chief_target_assessments: Tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    tool_reviewer_failures: Tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    budget: Mapping[str, Any] = field(default_factory=dict)
    diagnostic_scope_status: str = "incomplete"
    termination_state: TerminationState = field(default_factory=TerminationState)
    active_evidence_ids: Tuple[str, ...] = field(default_factory=tuple)
    superseded_evidence_ids: Tuple[str, ...] = field(default_factory=tuple)
    previous_state_id: Optional[str] = None
    schema_version: str = "agent_state_v1"
    dysplasia_assessment: Optional[MandatoryAssessmentTask] = None
    evidence_processing_version: str = "legacy_feature_v1"
    observed_evidence: Tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    # Stage 1 global morphology observations are immutable references/summaries;
    # they are projected into Stage 2 context without copying model scores.
    global_morphology: Tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    diagnostic_readiness: Mapping[str, Any] = field(default_factory=dict)
    decision_policy_version: str = 'assessment_readiness_v1'
    diagnostic_confidence: Mapping[str, Any] = field(default_factory=dict)
    evidence_queue: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.decision_policy_version not in ('assessment_readiness_v1', 'two_condition_v1'):
            raise ValueError('Unsupported decision policy version')
        object.__setattr__(self, 'diagnostic_confidence', dict(self.diagnostic_confidence))
        object.__setattr__(self, 'evidence_queue', dict(self.evidence_queue))
        if self.evidence_processing_version not in ('legacy_feature_v1', 'assessment_v1'):
            raise ValueError('Unsupported evidence processing version')

        if self.dysplasia_assessment is not None:
            task = self.dysplasia_assessment
            if not isinstance(task, MandatoryAssessmentTask):
                task = MandatoryAssessmentTask.from_dict(task)
            if task.case_id != self.case_id:
                raise ValueError("Dysplasia task case_id does not match AgentState")
            object.__setattr__(self, "dysplasia_assessment", task)
        if not self.state_id or not self.case_id:
            raise ValueError("state_id and case_id are required")
        if int(self.state_version) < 0 or int(self.round_id) < 0:
            raise ValueError("state_version and round_id must be non-negative")
        if self.diagnostic_scope_status not in DIAGNOSTIC_SCOPE_STATUSES:
            raise ValueError(
                "Unsupported diagnostic_scope_status: {0}".format(
                    self.diagnostic_scope_status
                )
            )
        if self.hypothesis_seed_status not in HYPOTHESIS_SEED_STATUSES:
            raise ValueError(
                "Unsupported hypothesis_seed_status: {0}".format(
                    self.hypothesis_seed_status
                )
            )
        if self.top3_coverage_status not in TOP3_COVERAGE_STATUSES:
            raise ValueError(
                "Unsupported top3_coverage_status: {0}".format(
                    self.top3_coverage_status
                )
            )
        hypotheses = tuple(self.hypotheses)
        if len({item.hypothesis_id for item in hypotheses}) != len(hypotheses):
            raise ValueError("AgentState hypothesis ids must be unique")
        candidate_ids = tuple(str(value) for value in self.candidate_hypothesis_ids)
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("candidate_hypothesis_ids must be unique")
        hypothesis_ids = {item.hypothesis_id for item in hypotheses}
        if not set(candidate_ids).issubset(hypothesis_ids):
            raise ValueError("candidate_hypothesis_ids must reference known hypotheses")
        ranking_total = sum(item.ranking_score for item in hypotheses)
        if hypotheses and abs(ranking_total - 1.0) > 1e-6:
            raise ValueError("Hypothesis ranking_score values must sum to 1")
        object.__setattr__(self, "state_version", int(self.state_version))
        object.__setattr__(self, "round_id", int(self.round_id))
        object.__setattr__(self, "case_context", dict(self.case_context or {}))
        object.__setattr__(self, "hypotheses", hypotheses)
        object.__setattr__(self, "discriminators", tuple(self.discriminators))
        object.__setattr__(
            self,
            "hypothesis_seeds",
            tuple(dict(value) for value in self.hypothesis_seeds),
        )
        object.__setattr__(self, "candidate_hypothesis_ids", candidate_ids)
        object.__setattr__(self, "candidate_transition_history", tuple(
            dict(value) for value in self.candidate_transition_history
        ))
        object.__setattr__(self, "observation_history", tuple(self.observation_history))
        object.__setattr__(self, "evidence_history", tuple(self.evidence_history))
        object.__setattr__(self, "evidence_effects", tuple(self.evidence_effects))
        object.__setattr__(self, "evidence_relations", tuple(self.evidence_relations))
        object.__setattr__(
            self,
            "assessment_results",
            tuple(
                value if isinstance(value, AssessmentResult) else AssessmentResult(**value)
                for value in self.assessment_results
            ),
        )
        object.__setattr__(self, "contradictions", tuple(self.contradictions))
        object.__setattr__(self, "belief_history", tuple(self.belief_history))
        object.__setattr__(self, "reviewer_plan", dict(self.reviewer_plan) if self.reviewer_plan else None)
        object.__setattr__(self, "chief_target_assessments", tuple(dict(row) for row in self.chief_target_assessments))
        object.__setattr__(self, "review_history", tuple(dict(value) for value in self.review_history))
        object.__setattr__(self, "tool_reviewer_failures", tuple(dict(value) for value in self.tool_reviewer_failures))
        object.__setattr__(self, "budget", dict(self.budget or {}))
        object.__setattr__(self, "active_evidence_ids", tuple(self.active_evidence_ids))
        object.__setattr__(self, "superseded_evidence_ids", tuple(self.superseded_evidence_ids))
        object.__setattr__(self, "observed_evidence", tuple(dict(row) for row in self.observed_evidence))
        object.__setattr__(self, "global_morphology", tuple(dict(row) for row in self.global_morphology))
        object.__setattr__(self, "diagnostic_readiness", dict(self.diagnostic_readiness or {}))

    def hypothesis(self, hypothesis_id):
        for item in self.hypotheses:
            if item.hypothesis_id == hypothesis_id:
                return item
        raise KeyError(hypothesis_id)

    @classmethod
    def from_dict(cls, payload):
        item = dict(payload)
        item["hypotheses"] = tuple(
            value if isinstance(value, HypothesisState) else HypothesisState.from_dict(value)
            for value in item.get("hypotheses", ())
        )
        item["discriminators"] = tuple(
            value if isinstance(value, DiscriminatorState) else DiscriminatorState.from_dict(value)
            for value in item.get("discriminators", ())
        )
        item["evidence_effects"] = tuple(
            value if isinstance(value, EvidenceEffect) else EvidenceEffect.from_dict(value)
            for value in item.get("evidence_effects", ())
        )
        item["evidence_relations"] = tuple(
            value if isinstance(value, EvidenceRelation) else EvidenceRelation.from_dict(value)
            for value in item.get("evidence_relations", ())
        )
        item["contradictions"] = tuple(
            value if isinstance(value, ContradictionState) else ContradictionState.from_dict(value)
            for value in item.get("contradictions", ())
        )
        item["belief_history"] = tuple(
            value if isinstance(value, BeliefUpdate) else BeliefUpdate.from_dict(value)
            for value in item.get("belief_history", ())
        )
        termination = item.get("termination_state", {})
        item["termination_state"] = (
            termination if isinstance(termination, TerminationState) else TerminationState.from_dict(termination)
        )
        return cls(**item)




def _safe_token(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))

def initial_discriminator(question, templates):
    target_ids = [item.hypothesis_id for item in templates if item.subtype in question.discriminates]
    if not target_ids and question.question_id == 'Q_DYSPLASIA':
        target_ids = [item.hypothesis_id for item in templates if item.dysplasia_applicability == 'class_defining']
    if not target_ids:
        target_ids = [item.hypothesis_id for item in templates]
    return DiscriminatorState(
        discriminator_id=question.question_id, target_hypothesis_ids=tuple(target_ids),
        feature_ids=(question.target_feature,), preferred_reviewer=question.reviewer_id,
        task_profile=question.task_profile, preferred_scales=tuple(question.allowed_scales), importance=question.priority,
    )

def initialize_agent_state(
    case_id,
    case_context=None,
    budget=None,
    hypothesis_seed_scores=None,
    hypothesis_seeds=(),
    hypothesis_seed_status="not_provided",
    ledger_snapshot_id=None,
    initial_evidence_ids=(),
    schema_version="agent_state_v1",
    *, templates, questions=(), evidence_processing_version="legacy_feature_v1", decision_policy_version="assessment_readiness_v1",
    global_morphology=(),
):
    hypothesis_ids = tuple(template.hypothesis_id for template in templates)
    seed_scores = {
        str(key): float(value)
        for key, value in dict(hypothesis_seed_scores or {}).items()
    }
    unknown_ids = sorted(set(seed_scores) - set(hypothesis_ids))
    if unknown_ids:
        raise ValueError(
            "Unknown hypothesis ids in hypothesis_seed_scores: {0}".format(
                unknown_ids
            )
        )
    if any(not math.isfinite(value) or value < 0.0 for value in seed_scores.values()):
        raise ValueError("hypothesis_seed_scores must be finite and non-negative")
    score_total = sum(seed_scores.values())
    if seed_scores and score_total <= 0.0:
        raise ValueError("hypothesis_seed_scores must contain positive mass")
    uniform_ranking = 1.0 / float(len(templates)) if templates else 0.0

    serialized_seeds = []
    for seed in hypothesis_seeds or ():
        payload = seed.to_dict() if hasattr(seed, "to_dict") else dict(seed)
        hypothesis_id = str(payload.get("hypothesis_id", ""))
        if hypothesis_id not in set(hypothesis_ids):
            raise ValueError(
                "Unknown hypothesis_id in hypothesis seed: {0}".format(
                    hypothesis_id
                )
            )
        serialized_seeds.append(payload)
    seed_status = str(hypothesis_seed_status)
    if seed_status == "available":
        if set(seed_scores) != set(hypothesis_ids):
            raise ValueError(
                "available hypothesis seeds require scores for all seven hypotheses"
            )
        if not serialized_seeds:
            raise ValueError(
                "available hypothesis seeds require structured top-ranked seed metadata"
            )
    elif seed_status in ("model_unavailable", "not_provided"):
        if seed_scores or serialized_seeds:
            raise ValueError(
                "{0} hypothesis seed status cannot carry seed scores or metadata".format(
                    seed_status
                )
            )
    hypotheses = tuple(
        HypothesisState(
            hypothesis_id=template.hypothesis_id,
            pathway=template.pathway,
            subtype=template.subtype,
            evidence_score=0.0,
            prior_score=(
                seed_scores.get(template.hypothesis_id, 0.0) / score_total
                if seed_scores
                else uniform_ranking
            ),
            ranking_score=(
                seed_scores.get(template.hypothesis_id, 0.0) / score_total
                if seed_scores
                else uniform_ranking
            ),
            status="uncertain",
            required_features=tuple(template.required_evidence),
            missing_required_features=tuple(template.required_evidence),
            required_assessments=tuple(getattr(template, 'required_assessments', ())),
            missing_required_assessments=tuple(getattr(template, 'required_assessments', ())),
        )
        for template in templates
    )
    candidate_ids = tuple(
        str(payload.get("hypothesis_id"))
        for payload in sorted(
            serialized_seeds,
            key=lambda item: (int(item.get("rank", 99)), str(item.get("hypothesis_id", ""))),
        )[:3]
    ) if seed_status == "available" else tuple()
    discriminators = tuple(initial_discriminator(question, templates) for question in questions)
    return AgentState(
        state_id="STATE_{0}_000000".format(_safe_token(case_id)),
        case_id=str(case_id),
        state_version=0,
        round_id=0,
        ledger_snapshot_id=(
            str(ledger_snapshot_id) if ledger_snapshot_id is not None else None
        ),
        case_context=dict(case_context or {}),
        hypotheses=hypotheses,
        discriminators=discriminators,
        hypothesis_seeds=tuple(serialized_seeds),
        hypothesis_seed_status=seed_status,
        candidate_hypothesis_ids=candidate_ids,
        top3_coverage_status=("adequate" if candidate_ids else "unavailable"),
        evidence_history=tuple(str(value) for value in initial_evidence_ids),
        active_evidence_ids=tuple(str(value) for value in initial_evidence_ids),
        budget=dict(budget or {}),
        diagnostic_scope_status=str(
            dict(case_context or {}).get("diagnostic_scope_status", "incomplete")
        ),
        termination_state=TerminationState(),
        schema_version=str(schema_version),
        evidence_processing_version=evidence_processing_version,
        decision_policy_version=decision_policy_version,
        global_morphology=tuple(dict(row) for row in global_morphology),
    )
