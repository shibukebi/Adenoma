import hashlib
import json
from dataclasses import dataclass, field
from typing import Mapping, Optional, Tuple
from adenoma_agent.agentflow.contracts.domain import DictMixin
from .evidence_groups import DYSPLASIA_EVIDENCE

SCREENING_FEATURES = (
    "dysplastic_epithelial_morphology",
    "low_grade_dysplastic_morphology",
    "high_grade_focus",
    "reactive_regenerative_change",
)
PRESENCE_FEATURES = ("dysplasia_presence",)
REQUIREMENTS = {
    "H_SSL": "optional_component",
    "H_HP": "not_expected",
    "H_TSA": "intrinsic",
    "H_USA": "required_for_classification",
    "H_TA": "intrinsic",
    "H_TVA": "intrinsic",
    "H_INFLAMMATORY": "not_defining",
}



def payload_hash(payload):
    return hashlib.sha256(json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")).hexdigest()

@dataclass(frozen=True)
class SubtypeDysplasiaInterpretation(DictMixin):
    hypothesis_id: str
    requirement: str
    neoplastic_dysplasia: str
    reactive_regenerative_changes: str
    dysplasia_role: str
    grade: str
    grading_applicability: str
    superimposed_high_grade: str
    classification_requirement_status: str
    context_consistency: str
    evidence_ids: Tuple[str, ...] = field(default_factory=tuple)
    limitations: Tuple[str, ...] = field(default_factory=tuple)
    scope: str = 'reviewed_tissue'
    reviewed_roi_ids: Tuple[str, ...] = field(default_factory=tuple)
    extent_status: str = 'not_quantified'

    def __post_init__(self):
        if self.hypothesis_id not in REQUIREMENTS or self.requirement != REQUIREMENTS[self.hypothesis_id]:
            raise ValueError("Subtype requirement does not match the interpretation contract")
        object.__setattr__(self, "evidence_ids", tuple(self.evidence_ids))
        object.__setattr__(self, "limitations", tuple(self.limitations))
        object.__setattr__(self, 'reviewed_roi_ids', tuple(self.reviewed_roi_ids))

@dataclass(frozen=True)
class MandatoryAssessmentTask(DictMixin):
    task_id: str
    case_id: str
    task_type: str = "dysplasia_screening"
    registered_by: str = "orchestrator"
    mandatory: bool = True
    independent_of_top3: bool = True
    requires_vlm_observation: bool = True
    workflow_status: str = "registered"
    assessment_status: str = "unassessed"
    vlm_attempt_ids: Tuple[str, ...] = field(default_factory=tuple)
    attempted_roi_ids: Tuple[str, ...] = field(default_factory=tuple)
    observation_ids: Tuple[str, ...] = field(default_factory=tuple)
    observations: Tuple[Mapping, ...] = field(default_factory=tuple)
    subtype_interpretations: Tuple[SubtypeDysplasiaInterpretation, ...] = field(default_factory=tuple)
    failure_reason: Optional[str] = None
    schema_version: str = "dysplasia_assessment_v1"
    evidence_group: str = DYSPLASIA_EVIDENCE
    supplemental_observation_suggestions: Tuple[Mapping, ...] = field(default_factory=tuple)
    source_pointer: Optional[str] = None
    assessment_profile: str = "standard_colorectal_dysplasia_v1"
    dysplasia_presence: str = "unassessed"
    reviewed_roi_ids: Tuple[str, ...] = field(default_factory=tuple)
    scope: str = "reviewed_tissue"
    grade_status: str = "not_assessed"
    extent_status: str = "not_quantified"

    @property
    def target_features(self):
        return PRESENCE_FEATURES if self.assessment_profile == "standard_colorectal_dysplasia_presence_v1" else SCREENING_FEATURES

    @property
    def task_profile(self):
        return "dysplasia_presence_screening" if self.assessment_profile == "standard_colorectal_dysplasia_presence_v1" else "mandatory_dysplasia_screening"


    def __post_init__(self):
        if self.assessment_profile not in ("standard_colorectal_dysplasia_v1", "standard_colorectal_dysplasia_presence_v1"):
            raise ValueError("Unknown Dysplasia protocol")
        if self.scope != 'reviewed_tissue' or self.grade_status != 'not_assessed' or self.extent_status != 'not_quantified':
            raise ValueError("Invalid presence scope/grade/extent")
        object.__setattr__(self, 'reviewed_roi_ids', tuple(self.reviewed_roi_ids))
        if not self.case_id or not self.task_id or self.schema_version != "dysplasia_assessment_v1":
            raise ValueError("Invalid mandatory dysplasia task identity/version")
        if self.task_type != "dysplasia_screening" or self.registered_by != "orchestrator":
            raise ValueError("Mandatory assessment must be registered by orchestrator")
        if self.evidence_group != DYSPLASIA_EVIDENCE:
            raise ValueError('Mandatory dysplasia task requires dysplasia_evidence')
        if any(value is not True for value in (
            self.mandatory, self.independent_of_top3, self.requires_vlm_observation,
        )):
            raise ValueError("Mandatory dysplasia policy cannot be disabled")
        if self.workflow_status not in ("registered", "scheduled", "running", "completed", "blocked", "failed"):
            raise ValueError("Invalid mandatory task workflow status")
        if self.assessment_status not in ("unassessed", "pending_review", "resolved", "indeterminate", "not_evaluable", "conflicting"):
            raise ValueError("Invalid dysplasia assessment status")
        for name in ("vlm_attempt_ids", "attempted_roi_ids", "observation_ids", "observations"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        suggestions = tuple(dict(row) for row in self.supplemental_observation_suggestions)
        suggestion_ids = []
        for row in suggestions:
            required = {"suggestion_id", "clue_id", "intent", "task_purpose", "pipeline",
                        "rationale", "source_pointer", "attached_to_task_id", "status",
                        "review_status", "clue"}
            if set(row) != required:
                raise ValueError("Invalid supplemental dysplasia observation suggestion fields")
            if row["intent"] not in ("DYSPLASIA_ASSESSMENT", "SHARED_MORPHOLOGY"):
                raise ValueError("Supplemental suggestion must target Dysplasia or shared morphology")
            if row["attached_to_task_id"] != self.task_id or row["status"] != "proposed" or row["review_status"] != "pending":
                raise ValueError("Supplemental suggestion must remain a pending proposal on the mandatory task")
            suggestion_ids.append(row["suggestion_id"])
        if len(suggestion_ids) != len(set(suggestion_ids)):
            raise ValueError("Duplicate supplemental observation suggestion identity")
        object.__setattr__(self, "supplemental_observation_suggestions", suggestions)
        observed_ids = []
        for row in self.observations:
            observed_ids.append(row["observation"]["observation_id"])
            if row["sha256"] != payload_hash(row["observation"]):
                raise ValueError("Mandatory observation payload hash mismatch")
            if row["attempt_id"] not in self.vlm_attempt_ids:
                raise ValueError("Mandatory observation lacks an invocation")
            if row["review_status"] not in ("pending", "pending_manual_review", "accepted", "accepted_automated", "accepted_unmapped", "rejected", "rejected_contract"):
                raise ValueError("Invalid observation review status")
            if row["review_status"] != "pending" and not row.get("reviewed_by"):
                raise ValueError("Reviewed observation lacks reviewer identity")
        if tuple(observed_ids) != self.observation_ids or len(set(observed_ids)) != len(observed_ids):
            raise ValueError("Mandatory observation identities do not match task")
        interpretations = tuple(
            item if isinstance(item, SubtypeDysplasiaInterpretation)
            else SubtypeDysplasiaInterpretation(**item)
            for item in self.subtype_interpretations
        )
        object.__setattr__(self, "subtype_interpretations", interpretations)
        if self.workflow_status == "completed" and not (self.vlm_attempt_ids and self.observation_ids):
            raise ValueError("A completed task requires actual VLM observations")

    @classmethod
    def from_dict(cls, value):
        return cls(**dict(value))

    def interpretation(self, hypothesis_id):
        return next((x for x in self.subtype_interpretations if x.hypothesis_id == hypothesis_id), None)

    def ready_for(self, hypothesis_id):
        interpretation = self.interpretation(hypothesis_id)
        return bool(
            self.workflow_status == "completed" and self.assessment_status == "resolved"
            and interpretation and interpretation.context_consistency == "compatible"
            and interpretation.classification_requirement_status in ("satisfied", "not_defining")
        )
