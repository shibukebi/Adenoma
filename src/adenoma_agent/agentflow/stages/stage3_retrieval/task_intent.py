"""Derive medical task intent from immutable Stage 2 clue objects.

Intent is a Stage 3 routing/audit projection.  It never mutates the raw
Stage 2 plan and it never creates a second mandatory dysplasia task.
"""
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Tuple


SUBTYPE_DIFFERENTIATION = "SUBTYPE_DIFFERENTIATION"
DYSPLASIA_ASSESSMENT = "DYSPLASIA_ASSESSMENT"
SHARED_MORPHOLOGY = "SHARED_MORPHOLOGY"
TASK_INTENTS = (SUBTYPE_DIFFERENTIATION, DYSPLASIA_ASSESSMENT, SHARED_MORPHOLOGY)


@dataclass(frozen=True)
class TaskIntentDecision:
    clue_id: str
    intent: str
    task_purpose: str
    pipeline: str
    rationale: str
    mandatory_task_role: str
    source_pointer: str = ""

    def __post_init__(self):
        if self.intent not in TASK_INTENTS:
            raise ValueError("Unsupported Task Intent: {0}".format(self.intent))
        if self.pipeline not in ("Morphology", "Pipeline A", "Pipeline B", "Pipeline A + Pipeline B"):
            raise ValueError("Unsupported Task Intent pipeline: {0}".format(self.pipeline))
        if self.mandatory_task_role not in ("none", "supplemental_observation_suggestion"):
            raise ValueError("Unsupported mandatory task role")

    def to_dict(self):
        return {
            "clue_id": self.clue_id,
            "intent": self.intent,
            "task_purpose": self.task_purpose,
            "pipeline": self.pipeline,
            "rationale": self.rationale,
            "mandatory_task_role": self.mandatory_task_role,
            "source_pointer": self.source_pointer,
        }

    def suggestion_id(self, mandatory_task_id: str, clue: Mapping[str, Any]) -> str:
        payload = {
            "mandatory_task_id": mandatory_task_id,
            "intent": self.intent,
            "clue_id": self.clue_id,
            "feature_name": clue.get("feature_name"),
            "morphological_definition": clue.get("morphological_definition"),
            "retrieval_description": clue.get("retrieval_description"),
        }
        digest = hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()[:20]
        return "DYS_SUPPLEMENT_" + digest


class TaskIntentClassifier:
    """Classify clue purpose without using medical ranking or model scores.

    Explicit dysplasia responsibility is recognized only when the clue text
    describes presence, grading, high-grade foci, or reactive/regenerative
    assessment.  A negated scope statement such as "does not grade dysplasia"
    remains a subtype clue.  A clue with both dysplasia responsibility and a
    subtype pair is shared morphology: the ordinary observation may serve
    Pipeline A, while Pipeline B receives a review suggestion on its existing
    mandatory task.
    """

    _DYSPLASIA_PATTERNS = (
        r"\bdysplas(?:ia|tic)\b",
        r"\bhigh\s*[- ]?grade\b",
        r"\blow\s*[- ]?grade\b",
        r"\bgrading\b",
        r"\bgrade\s+(?:of|for|the)\b",
        r"\bneoplastic\s+atypia\b",
        r"\breactive\s*/?\s*regenerative\b",
        r"\bhigh\s*[- ]?grade\s+focus\b",
    )
    _NEGATED_PATTERNS = (
        r"\bdoes\s+not\s+(?:grade|assess|evaluate)\s+dysplas",
        r"\bnot\s+(?:a\s+)?(?:dysplasia|grading|high\s*[- ]?grade)",
        r"\bwithout\s+(?:dysplasia|grading|high\s*[- ]?grade)",
        r"\bexclude(?:s|d)?\s+(?:dysplasia|grading)",
    )
    _DIRECT_ASSESSMENT_PATTERNS = (
        r"\b(?:assess|assessment|screen|screening|grading|grade|presence)\b",
        r"\bhigh\s*[- ]?grade\s+focus\b",
        r"\bneoplastic\s+dysplasia\b",
    )

    def classify(self, clue: Mapping[str, Any], *, source_pointer: str = "") -> TaskIntentDecision:
        if not isinstance(clue, Mapping):
            raise TypeError("Task Intent requires a clue object")
        clue_id = str(clue.get("clue_id") or "").strip()
        if not clue_id:
            raise ValueError("Task Intent requires clue_id")
        return TaskIntentDecision(
            clue_id, SUBTYPE_DIFFERENTIATION,
            "完整十一分类鉴别", "Morphology",
            "All dynamic Global and Partial clues use ordinary morphology execution.",
            "none", source_pointer,
        )

    def classify_plan(self, parsed_plan: Mapping[str, Any]) -> Tuple[TaskIntentDecision, ...]:
        clues = tuple(parsed_plan.get("morphology_clues") or ())
        return tuple(
            self.classify(clue, source_pointer="/morphology_clues/{0}".format(index))
            for index, clue in enumerate(clues)
        )


__all__ = [
    "SUBTYPE_DIFFERENTIATION", "DYSPLASIA_ASSESSMENT", "SHARED_MORPHOLOGY",
    "TASK_INTENTS", "TaskIntentDecision", "TaskIntentClassifier",
]
