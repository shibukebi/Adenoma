"""Stage boundaries reuse domain objects and immutable artifact references."""
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Tuple
from adenoma_agent.agentflow.contracts.domain import DictMixin, ROICandidate
from adenoma_agent.agentflow.contracts.pipeline import PIPELINE_MORPHOLOGY, pipeline_id_for

PreparedROI = ROICandidate


@dataclass(frozen=True)
class PlanningContext(DictMixin):
    """Stage 2 input projection made of references and observation records.

    ``observed_evidence`` remains an input compatibility alias in the
    validator, but new callers should use ``verified_observations``.
    """

    planning_mode: str
    hypotheses: Tuple[Mapping[str, Any], ...]
    global_morphology: Tuple[Mapping[str, Any], ...]
    verified_observations: Tuple[Mapping[str, Any], ...]
    previous_plans: Tuple[Mapping[str, Any], ...]
    pairwise_coverage: Tuple[Mapping[str, Any], ...]
    unresolved_questions: Tuple[str, ...]

    def __post_init__(self):
        if self.planning_mode not in ("full", "incremental"):
            raise ValueError("planning_mode must be full or incremental")
        for name in ("hypotheses", "global_morphology", "verified_observations",
                     "previous_plans", "pairwise_coverage", "unresolved_questions"):
            object.__setattr__(self, name, tuple(getattr(self, name)))

    def to_dict(self):
        return {
            "planning_mode": self.planning_mode,
            "hypotheses": [dict(row) for row in self.hypotheses],
            "global_morphology": [dict(row) for row in self.global_morphology],
            "verified_observations": [dict(row) for row in self.verified_observations],
            "previous_plans": [dict(row) for row in self.previous_plans],
            "pairwise_coverage": [dict(row) for row in self.pairwise_coverage],
            "unresolved_questions": list(self.unresolved_questions),
        }

    @classmethod
    def from_dict(cls, payload):
        value = dict(payload)
        return cls(**value)


@dataclass(frozen=True)
class ObservationTask:
    task_id: str
    case_id: str
    round_id: int
    origin: str
    plan_id: str
    snapshot_id: str
    action: Any
    primary_roi: PreparedROI
    context_views: Tuple[Any, ...] = field(default_factory=tuple)
    question: Any = None
    feature_disagreements: Tuple[Mapping, ...] = field(default_factory=tuple)
    provenance: Mapping = field(default_factory=dict)
    artifact_dir: Optional[str] = None
    assessment_route: str = "roi_retrieval_vlm"
    assessment_spec: Optional[Mapping[str, Any]] = None
    task_profile: Optional[str] = None
    pipeline_id: str = PIPELINE_MORPHOLOGY
    assessment_id: Optional[str] = None
    selected_patches: Tuple[Any, ...] = field(default_factory=tuple)
    group_context_views: Tuple[Any, ...] = field(default_factory=tuple)

    def __post_init__(self):
        if self.origin not in ('llm_plan', 'system_mandatory', 'legacy'):
            raise ValueError('Unknown observation task origin')
        if not self.task_id or not self.case_id or self.round_id < 0:
            raise ValueError('Observation task identity is required')
        if self.primary_roi.roi_id != self.action.roi_id:
            raise ValueError('Observation task ROI does not match action')
        if self.assessment_route not in ("roi_retrieval_vlm", "conch_zero_shot_all_patches"):
            raise ValueError("Unsupported assessment route: {0}".format(self.assessment_route))
        object.__setattr__(self, "provenance", dict(self.provenance or {}))
        object.__setattr__(self, "assessment_spec", dict(self.assessment_spec) if self.assessment_spec else None)
        task_profile = str(self.task_profile or self.action.task_profile)
        if task_profile != self.action.task_profile:
            raise ValueError("ObservationTask task_profile does not match ReviewerAction")
        resolved_pipeline = str(
            self.provenance.get("pipeline_id")
            or pipeline_id_for(task_profile, self.origin)
        )
        if resolved_pipeline not in ("MORPHOLOGY", "DYSPLASIA"):
            raise ValueError("Unsupported ObservationTask pipeline_id")
        assessment_id = self.assessment_id or self.provenance.get("assessment_id")
        if assessment_id is None and self.origin == "system_mandatory":
            assessment_id = self.task_id
        if assessment_id is None and self.assessment_spec:
            assessment_id = self.assessment_spec.get("assessment_task_id")
        object.__setattr__(self, "task_profile", task_profile)
        object.__setattr__(self, "pipeline_id", resolved_pipeline)
        object.__setattr__(self, "assessment_id", str(assessment_id) if assessment_id else None)
        provenance = dict(self.provenance,
                          pipeline_id=resolved_pipeline,
                          assessment_id=self.assessment_id,
                          task_profile=task_profile,
                          reviewer_id=self.action.reviewer_id)
        object.__setattr__(self, "provenance", provenance)


@dataclass(frozen=True)
class RetrievalBatch:
    tasks: Tuple[ObservationTask, ...] = field(default_factory=tuple)
    unexecuted: Tuple[Mapping, ...] = field(default_factory=tuple)
    trace: Mapping = field(default_factory=dict)


@dataclass(frozen=True)
class MorphologyEvidenceRequest(DictMixin):
    """A request for image evidence, without a retrieval decision."""

    request_id: str
    case_id: str
    origin: str
    objective: str
    source_pointer: str
    clue_id: Optional[str] = None
    task_id: Optional[str] = None
    feature_name: Optional[str] = None
    retrieval_description: Optional[str] = None
    supports_if_present: Tuple[str, ...] = field(default_factory=tuple)
    opposes_if_present: Tuple[str, ...] = field(default_factory=tuple)
    observation_requirements: Mapping[str, Any] = field(default_factory=dict)
    assessment_spec: Optional[Mapping[str, Any]] = None
    priority: Optional[str] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    pipeline_id: str = PIPELINE_MORPHOLOGY
    assessment_id: Optional[str] = None

    def __post_init__(self):
        if not self.request_id or not self.case_id or not self.objective:
            raise ValueError("MorphologyEvidenceRequest identity and objective are required")
        if self.origin not in ("stage2_clue", "system_mandatory"):
            raise ValueError("Unsupported morphology evidence request origin")
        if not self.source_pointer:
            raise ValueError("MorphologyEvidenceRequest.source_pointer is required")
        object.__setattr__(self, "supports_if_present", tuple(self.supports_if_present))
        object.__setattr__(self, "opposes_if_present", tuple(self.opposes_if_present))
        object.__setattr__(self, "observation_requirements", dict(self.observation_requirements or {}))
        object.__setattr__(self, "assessment_spec", dict(self.assessment_spec) if self.assessment_spec else None)
        object.__setattr__(self, "metadata", dict(self.metadata or {}))


@dataclass(frozen=True)
class RetrievalOperation(DictMixin):
    """One declarative, registry-resolved retrieval operation."""

    operation_id: str
    tool_name: str
    request_id: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    depends_on: Tuple[str, ...] = field(default_factory=tuple)
    priority: float = 0.5
    expected_artifacts: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self):
        if not self.operation_id or not self.tool_name or not self.request_id:
            raise ValueError("RetrievalOperation identity is required")
        if not 0.0 <= float(self.priority) <= 1.0:
            raise ValueError("RetrievalOperation.priority must be in [0, 1]")
        object.__setattr__(self, "parameters", dict(self.parameters or {}))
        object.__setattr__(self, "depends_on", tuple(self.depends_on))
        object.__setattr__(self, "expected_artifacts", tuple(self.expected_artifacts))


@dataclass(frozen=True)
class RetrievalPlan(DictMixin):
    """Validated declarative retrieval plan produced by Stage 3 compilation."""

    plan_id: str
    case_id: str
    round_id: int
    status: str
    request_ids: Tuple[str, ...]
    operations: Tuple[RetrievalOperation, ...]
    compiler_invocation_id: Optional[str] = None
    source_plan_ref: Optional[str] = None
    rationale: Optional[str] = None
    limitations: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self):
        if not self.plan_id or not self.case_id or int(self.round_id) < 0:
            raise ValueError("RetrievalPlan identity is invalid")
        if self.status not in ("ready_for_execution", "failed", "unavailable"):
            raise ValueError("Unsupported RetrievalPlan status")
        object.__setattr__(self, "round_id", int(self.round_id))
        object.__setattr__(self, "request_ids", tuple(self.request_ids))
        object.__setattr__(self, "operations", tuple(
            item if isinstance(item, RetrievalOperation) else RetrievalOperation(**item)
            for item in self.operations
        ))
        object.__setattr__(self, "limitations", tuple(self.limitations))


@dataclass(frozen=True)
class RetrievalCompilationResult(DictMixin):
    plan: RetrievalPlan
    attempts: Tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    raw_output_ref: Optional[str] = None
    validation: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "attempts", tuple(dict(item) for item in self.attempts))
        object.__setattr__(self, "validation", dict(self.validation or {}))


@dataclass(frozen=True)
class RetrievalOperationResult(DictMixin):
    operation_id: str
    tool_name: str
    request_id: str
    status: str
    artifacts: Tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    error: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None


@dataclass(frozen=True)
class RetrievalExecutionBatch(DictMixin):
    plan_id: str
    status: str
    results: Tuple[RetrievalOperationResult, ...] = field(default_factory=tuple)
    remaining_budget: Mapping[str, Any] = field(default_factory=dict)
    trace_ref: Optional[str] = None

    def __post_init__(self):
        if self.status not in ("completed", "partial", "blocked", "failed"):
            raise ValueError("Unsupported RetrievalExecutionBatch status")
        object.__setattr__(self, "results", tuple(
            item if isinstance(item, RetrievalOperationResult) else RetrievalOperationResult(**item)
            for item in self.results
        ))
        object.__setattr__(self, "remaining_budget", dict(self.remaining_budget or {}))


@dataclass(frozen=True)
class DescriptionResult:
    task: ObservationTask
    request: Any = None
    observation: Any = None
    failure: Optional[Mapping] = None
    attempt_count: int = 0
    repair_attempted: bool = False
    latency_ms: int = 0
    review_status: str = 'pending'
    artifacts: Mapping = field(default_factory=dict)
    patch_group: Any = None
    neutral_description: Any = None


@dataclass(frozen=True)
class DescriptionBatch:
    results: Tuple[DescriptionResult, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class EvidenceUpdateResult:
    state: Any
    snapshot: Any
    evidence: Tuple[Any, ...] = field(default_factory=tuple)
    observation_ids: Tuple[str, ...] = field(default_factory=tuple)
    task_update: Any = None
    unresolved_questions: Tuple[str, ...] = field(default_factory=tuple)
    progress: bool = False

def _as_payload(value):
    return value.to_dict() if hasattr(value, 'to_dict') else value

@dataclass(frozen=True)
class HypothesisGenerationResult:
    case_id: str
    status: str
    state: Optional[Any] = None
    mil_result: Optional[Mapping[str, Any]] = None
    failure_reason: Optional[str] = None
    global_morphology: Tuple[Mapping[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self):
        return {
            'schema_version': 'hypothesis_initialization_v1',
            'case_id': self.case_id, 'status': self.status,
            'state': self.state.to_dict() if self.state is not None else None,
            'mil_result': dict(self.mil_result) if self.mil_result is not None else None,
            'top3_morphology_hypotheses': (
                [dict(seed) for seed in self.state.hypothesis_seeds] if self.state is not None else []
            ),
            'failure_reason': self.failure_reason,
            'global_morphology': [dict(row) for row in self.global_morphology],
        }


HypothesisInitializationResult = HypothesisGenerationResult

@dataclass(frozen=True)
class Stage2PlanningResult:
    case_id: str
    round_id: int
    input_state_id: Optional[str]
    invocation_id: str
    status: str
    parsed_plan: Optional[Mapping]
    validation: Mapping
    attempts: Tuple[Mapping, ...] = field(default_factory=tuple)
    # Current-round H1/H2/H3 references mapped back to stable taxonomy IDs.
    hypothesis_mapping: Mapping = field(default_factory=dict)
    clue_assessment_specs: Tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    clue_assessment_tasks: Tuple[Mapping[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self):
        from dataclasses import asdict
        return asdict(self)


@dataclass(frozen=True)
class AgentFlowV2Result(object):
    """Public v2 result contract; Architecture/Spatial fields are intentionally absent."""

    case_id: str
    final_snapshot_id: str
    plans: Tuple[Any, ...]
    chief_decision: Any
    dsmil_hypothesis_seed: Mapping[str, Any]
    roi_candidates: Tuple[Any, ...]
    ledger_path: Optional[str]
    final_state_id: str
    state_path: Optional[str]
    trace_path: Optional[str]
    neutral_workflow: Mapping = field(default_factory=dict)

    def to_dict(self):
        return {
            "case_id": self.case_id,
            "final_snapshot_id": self.final_snapshot_id,
            "plans": [_as_payload(item) for item in self.plans],
            "chief_decision": _as_payload(self.chief_decision),
            "dsmil_hypothesis_seed": dict(self.dsmil_hypothesis_seed),
            "roi_candidates": [_as_payload(item) for item in self.roi_candidates],
            "ledger_path": self.ledger_path,
            "final_state_id": self.final_state_id,
            "state_path": self.state_path,
            "trace_path": self.trace_path,
            "neutral_workflow": dict(self.neutral_workflow),
        }
