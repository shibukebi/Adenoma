"""Neutral, schema-independent context objects for AgentFlow retrieval sidecars."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

from .provenance import MorphologyRetrievalProvenance, MorphologySourceProvenance


CONTEXT_SCHEMA_VERSION = "morphology_reviewer_context_v1"


@dataclass(frozen=True)
class MorphologyContextItem:
    """One reviewer-facing, diagnosis-redacted retrieval result.

    The private SQLite payload is deliberately not stored here.  It remains in
    the library for audit, while this object contains only neutral wording,
    traceable source coordinates, and optional local image references.
    """

    context_id: str
    record_type: str
    record_id: str
    document_id: str
    score: float
    public_context: Mapping[str, Any]
    source: MorphologySourceProvenance
    image_ref: Optional[str] = None
    image_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.context_id or not self.record_type or not self.record_id:
            raise ValueError("context_id, record_type, and record_id are required")
        if not self.document_id:
            raise ValueError("document_id is required")
        object.__setattr__(self, "score", float(self.score))
        object.__setattr__(self, "public_context", dict(self.public_context or {}))

    def to_dict(self, *, include_image: bool = True):
        payload = {
            "context_id": self.context_id,
            "record_type": self.record_type,
            "record_id": self.record_id,
            "document_id": self.document_id,
            "score": self.score,
            "public_context": dict(self.public_context),
            "source": self.source.to_dict(),
        }
        if include_image and self.image_ref:
            payload["image_ref"] = self.image_ref
            if self.image_sha256:
                payload["image_sha256"] = self.image_sha256
        return payload

    def to_reviewer_item(self):
        """Return the small neutral shape a sidecar-aware Reviewer can consume."""

        context = dict(self.public_context)
        item = {
            "context_id": self.context_id,
            "record_type": self.record_type,
            "record_id": self.record_id,
            "score": self.score,
            "morphology_summary": context.get("morphology_summary", ""),
            "feature_ids": list(context.get("feature_ids", [])),
            "adequacy_requirements": list(context.get("adequacy_requirements", [])),
            "scale_requirements": list(context.get("scale_requirements", [])),
            "source_refs": list(context.get("source_refs", [])),
            "organ_scope": context.get("organ_scope", "unknown"),
            "task_axis": context.get("task_axis", "morphology"),
            "dysplasia_axis": context.get("dysplasia_axis", "none"),
            "source": self.source.to_dict(),
        }
        if self.image_ref:
            item["image_ref"] = self.image_ref
            if self.image_sha256:
                item["image_sha256"] = self.image_sha256
        return item


@dataclass(frozen=True)
class MorphologyContextBundle:
    """Retrieval output that is intentionally separate from AgentFlow V1/V2 contracts."""

    query: str
    items: Tuple[MorphologyContextItem, ...]
    provenance: MorphologyRetrievalProvenance
    schema_version: str = CONTEXT_SCHEMA_VERSION
    limitations: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "items", tuple(self.items))
        object.__setattr__(self, "limitations", tuple(str(item) for item in self.limitations))

    @property
    def empty(self) -> bool:
        return not self.items

    def to_dict(self):
        return {
            "schema_version": self.schema_version,
            "query": self.query,
            "items": [item.to_dict() for item in self.items],
            "provenance": self.provenance.to_dict(),
            "limitations": list(self.limitations),
        }

    def to_reviewer_sidecar(self, *, request_id: Optional[str] = None):
        """Serialize a neutral sidecar without changing ReviewerTaskRequestV1.

        A sidecar-aware backend may route this object alongside the ordinary
        request.  Existing backends continue to receive the unchanged request
        envelope and therefore remain schema-compatible.
        """

        payload = {
            "schema_version": self.schema_version,
            "items": [item.to_reviewer_item() for item in self.items],
            "provenance": self.provenance.to_dict(),
            "limitations": list(self.limitations),
        }
        if request_id:
            payload["request_id"] = str(request_id)
        return payload

    def write_reviewer_sidecar(self, path: Path, *, request_id: Optional[str] = None) -> Path:
        """Persist a deterministic sidecar artifact for replay/audit."""

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                self.to_reviewer_sidecar(request_id=request_id),
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return target
