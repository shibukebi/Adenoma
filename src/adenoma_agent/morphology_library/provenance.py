"""Stable provenance helpers for morphology-library retrieval.

The AgentFlow reviewer contracts are intentionally closed schemas.  Retrieval
provenance therefore lives in a separate, append-only sidecar instead of being
added to ``ReviewerTaskRequestV1`` or ``ReviewerObservationV1``.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple


PROVENANCE_SCHEMA_VERSION = "morphology_retrieval_provenance_v1"
ADAPTER_VERSION = "morphology_agentflow_adapter_v1"


def _stable_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return a content hash without loading a library database into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(int(chunk_size))
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class MorphologySourceProvenance:
    """A traceable source location for one retrieved card or asset."""

    document_id: str
    pdf_page: Optional[int] = None
    printed_page: Optional[int] = None
    chapter: str = ""
    figure_label: str = ""
    panel_label: Optional[str] = None
    source_refs: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.document_id:
            raise ValueError("document_id is required for morphology provenance")
        if self.pdf_page is not None and int(self.pdf_page) < 1:
            raise ValueError("pdf_page must be >= 1 when provided")
        if self.printed_page is not None and int(self.printed_page) < 0:
            raise ValueError("printed_page must be non-negative when provided")
        object.__setattr__(self, "source_refs", tuple(str(item) for item in self.source_refs))

    def to_dict(self):
        payload = asdict(self)
        payload["source_refs"] = list(self.source_refs)
        return payload


@dataclass(frozen=True)
class MorphologyRetrievalProvenance:
    """Run-level identity for a deterministic text/image retrieval call."""

    retrieval_id: str
    query_hash: str
    library_db_sha256: str
    backend: str
    filters: Mapping[str, Any]
    result_count: int
    source_manifest_sha256: Optional[str] = None
    adapter_version: str = ADAPTER_VERSION
    schema_version: str = PROVENANCE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.retrieval_id or not self.query_hash or not self.library_db_sha256:
            raise ValueError("retrieval_id, query_hash, and library_db_sha256 are required")
        if int(self.result_count) < 0:
            raise ValueError("result_count must be non-negative")
        object.__setattr__(self, "filters", dict(self.filters or {}))
        object.__setattr__(self, "result_count", int(self.result_count))

    def to_dict(self):
        payload = asdict(self)
        payload["filters"] = dict(self.filters)
        return payload


def retrieval_id(
    *,
    query: str,
    backend: str,
    filters: Mapping[str, Any],
    library_db_sha256: str,
    limit: int,
) -> str:
    """Build a stable request identity from retrieval inputs and DB content."""

    return "MORPHRET_" + _stable_hash(
        {
            "query": str(query),
            "backend": str(backend),
            "filters": dict(filters or {}),
            "library_db_sha256": str(library_db_sha256),
            "limit": int(limit),
            "adapter_version": ADAPTER_VERSION,
        }
    )[:32]


def query_hash(query: str) -> str:
    return _stable_hash({"query": str(query)})
