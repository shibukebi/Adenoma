"""Three-way morphology reference retrieval and neutral ReferenceBundle output."""

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .embeddings import EMBEDDING_VERSION, normalize_scores
from .index import _public_context, search_text
from .image_retrieval import search_image
from .schemas import ReferenceBundle, ReferenceItem, MorphologyQuery, canonical_feature_ids
from .reranker import hard_filter, rerank_candidates, scale_value, source_quality as candidate_source_quality
from .text_embedding import search_text_embedding


INDEX_VERSION = "morphology_index_v2"


def _sha256(path: Optional[Path]) -> Optional[str]:
    if not path or not Path(path).is_file():
        return None
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class MorphologyLibraryRetriever:
    """Search assets/cards while keeping retrieval separate from EvidenceLedger."""

    def __init__(self, db_path: Optional[Path] = None, *, cards: Optional[Iterable[Any]] = None, source_manifest: Optional[Path] = None, index_version: str = INDEX_VERSION, embedding_version: str = EMBEDDING_VERSION, default_limit: int = 5, allow_unverified: bool = False):
        self.db_path = Path(db_path) if db_path is not None else None
        if self.db_path is not None and not self.db_path.is_file():
            raise FileNotFoundError("Morphology library database does not exist: {}".format(self.db_path))
        self.cards = list(cards or ())
        self.source_manifest = Path(source_manifest) if source_manifest else None
        self._source_rows = {}
        if self.source_manifest is not None and self.source_manifest.is_file():
            for line in self.source_manifest.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if isinstance(row, Mapping) and row.get("document_id"):
                        self._source_rows[str(row["document_id"])] = dict(row)
        self.index_version = str(index_version)
        self.embedding_version = str(embedding_version)
        self.default_limit = int(default_limit)
        if self.default_limit < 1:
            raise ValueError("default_limit must be positive")
        self.allow_unverified = bool(allow_unverified)

    def search(self, query: Any = None, *, text: Optional[str] = None, text_query: Optional[str] = None, query_image: Optional[Path] = None, image: Optional[Path] = None, organ_scope: str = "colorectal", task_axis: str = "morphology", hypothesis_pair: Sequence[str] = (), feature_ids: Sequence[str] = (), allowed_scales: Sequence[Any] = (), target_roi: Optional[Mapping[str, Any]] = None, dysplasia_axis: Optional[str] = None, limit: Optional[int] = None, include_secondary: bool = False, source_quality: Optional[float] = None) -> ReferenceBundle:
        if text is None:
            text = text_query
        if query_image is None:
            query_image = image
        if isinstance(query, MorphologyQuery):
            q = query
            if text is not None or query_image is not None:
                q = MorphologyQuery.from_value(q, text=text if text is not None else q.text, query_image=str(query_image) if query_image is not None else q.query_image)
        elif isinstance(query, Mapping):
            payload = dict(query)
            payload.setdefault("organ_scope", organ_scope); payload.setdefault("task_axis", task_axis)
            payload.setdefault("hypothesis_pair", tuple(hypothesis_pair)); payload.setdefault("feature_ids", tuple(feature_ids))
            payload.setdefault("allowed_scales", tuple(allowed_scales)); payload.setdefault("target_roi", target_roi or {})
            payload.setdefault("text", text if text is not None else ""); payload.setdefault("query_image", str(query_image) if query_image is not None else None)
            payload.setdefault("dysplasia_axis", dysplasia_axis); payload.setdefault("include_secondary", include_secondary)
            q = MorphologyQuery.from_value(payload)
        else:
            q = MorphologyQuery.from_value(query, organ_scope=organ_scope, task_axis=task_axis, hypothesis_pair=tuple(hypothesis_pair), feature_ids=tuple(feature_ids), allowed_scales=tuple(allowed_scales), target_roi=target_roi or {}, text=text if text is not None else "", query_image=str(query_image) if query_image is not None else None, dysplasia_axis=dysplasia_axis, include_secondary=include_secondary)
        actual_limit = max(1, int(limit or self.default_limit))
        if q.task_axis == "dysplasia" and not q.allowed_scales:
            q = MorphologyQuery.from_value(q, allowed_scales=(20.0, 10.0))
        candidates = self._retrieve_candidates(q, actual_limit, query_image)
        filtered = [row for row in candidates if hard_filter(row, q, include_secondary=q.include_secondary, allow_unverified=self.allow_unverified)]
        if source_quality is not None:
            filtered = [row for row in filtered if candidate_source_quality(row) >= float(source_quality)]
        reranked = rerank_candidates(filtered, q, limit=actual_limit)
        items = tuple(self._to_reference_item(row, q) for row in reranked)
        limitations = []
        if not items:
            limitations.append("No morphology-library result satisfied the query filters")
        if q.task_axis == "dysplasia":
            limitations.append("Dysplasia references are independent morphology-axis context; ReviewerObservation is required before evidence update")
        provenance = {
            "retrieval_backend": "sqlite_fts5+hashed_text+numpy_image",
            "query": q.to_dict(), "candidate_count": len(candidates), "result_count": len(items),
            "library_db_sha256": _sha256(self.db_path), "source_manifest_sha256": _sha256(self.source_manifest),
            "evidence_update": "forbidden_directly_from_reference_bundle",
        }
        provenance["retrieval_id"] = hashlib.sha256(json.dumps({"query": q.to_dict(), "index_version": self.index_version, "embedding_version": self.embedding_version, "library_db_sha256": provenance["library_db_sha256"], "ids": [item.prototype_id for item in items]}, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:24]
        return ReferenceBundle(query=q, items=items, index_version=self.index_version, embedding_version=self.embedding_version, provenance=provenance, limitations=tuple(limitations))

    def _retrieve_candidates(self, query: MorphologyQuery, limit: int, query_image: Optional[Path]) -> List[Dict[str, Any]]:
        if self.db_path is None:
            return self._retrieve_memory(query)
        text_query = " ".join(dict.fromkeys([query.text] + list(query.feature_ids) + list(query.hypothesis_pair))).strip()
        rows: Dict[Tuple[str, str], Dict[str, Any]] = {}
        if text_query:
            try:
                text_rows = search_text(self.db_path, text_query, limit=max(50, limit * 8), organ_scope=query.organ_scope, task_axis=query.task_axis, dysplasia_axis=query.dysplasia_axis, record_types=("asset", "card"), include_secondary=query.include_secondary, index_scope="all" if query.include_secondary else "primary")
            except (sqlite3.Error, OSError, RuntimeError, ValueError):
                text_rows = []
            for row in text_rows:
                key = (str(row.get("record_type")), str(row.get("record_id")))
                entry = rows.setdefault(key, dict(row)); entry["text_score_raw"] = max(float(entry.get("text_score_raw", 0.0)), float(row.get("score", 0.0)))
            try:
                semantic_rows = search_text_embedding(self.db_path, text_query, limit=max(50, limit * 8), organ_scope=query.organ_scope, task_axis=query.task_axis, dysplasia_axis=query.dysplasia_axis, record_types=("asset", "card"), include_secondary=query.include_secondary, index_scope="all" if query.include_secondary else "primary")
            except (sqlite3.Error, OSError, RuntimeError, ValueError):
                semantic_rows = []
            for row in semantic_rows:
                key = (str(row.get("record_type")), str(row.get("record_id")))
                entry = rows.setdefault(key, dict(row)); entry["text_score_raw"] = max(float(entry.get("text_score_raw", 0.0)), float(row.get("text_embedding_score", row.get("score", 0.0))))
            if text_rows or semantic_rows:
                values = normalize_scores([float(row.get("text_score_raw", 0.0)) for row in rows.values()])
                for row, value in zip(rows.values(), values): row["text_score"] = value
        image_path = query_image or (Path(query.query_image) if query.query_image else None)
        if image_path is not None and Path(image_path).is_file():
            try:
                image_rows = search_image(self.db_path, Path(image_path), limit=max(50, limit * 8), organ_scope=query.organ_scope, task_axis=query.task_axis, dysplasia_axis=query.dysplasia_axis, include_secondary=query.include_secondary, index_scope="all" if query.include_secondary else "primary")
            except (sqlite3.Error, OSError, RuntimeError, ValueError):
                image_rows = []
            for row in image_rows:
                key = (str(row.get("record_type")), str(row.get("record_id")))
                entry = rows.setdefault(key, dict(row)); entry["image_score"] = max(float(entry.get("image_score", 0.0)), float(row.get("image_score", row.get("score", 0.0))))
        for row in rows.values():
            row.setdefault("text_score", 0.0); row.setdefault("image_score", 0.0)
        return list(rows.values())

    def _retrieve_memory(self, query: MorphologyQuery) -> List[Dict[str, Any]]:
        result = []
        text = query.text.casefold()
        requested = set(query.feature_ids)
        for card in self.cards:
            payload = card.to_dict() if hasattr(card, "to_dict") else dict(card)
            available = set(payload.get("feature_ids") or payload.get("matched_features") or ())
            caption = str(payload.get("caption_text") or payload.get("morphology_summary") or "")
            overlap = len(requested & available)
            lexical = sum(1 for token in text.split() if token and token in caption.casefold())
            if overlap or lexical or not text:
                payload.setdefault("feature_ids", [payload.get("feature_id")] if payload.get("feature_id") else [])
                payload.setdefault("organ_scope", payload.get("organ_scope") or "unknown")
                payload.setdefault("task_axis", payload.get("axis") or "morphology")
                result.append({"record_type": "prototype", "record_id": str(payload.get("prototype_id") or payload.get("card_id")), "document_id": str(payload.get("source_book") or ""), "organ_scope": payload.get("organ_scope"), "task_axis": payload.get("task_axis"), "dysplasia_axis": payload.get("dysplasia_axis", "none"), "score": float(overlap + lexical), "text_score": float(overlap + lexical), "image_score": 0.0, "payload": payload, "public_context": payload})
        return result

    def _to_reference_item(self, row: Mapping[str, Any], query: MorphologyQuery) -> ReferenceItem:
        payload = dict(row.get("payload") or {})
        public = dict(row.get("public_context") or _public_context(payload))
        for private_key in ("hypothesis_ids", "hypothesis_pair", "expected_answer", "diagnosis", "source_terms", "polarity", "differential_entities"):
            public.pop(private_key, None)
        caption = str(public.get("morphology_summary") or payload.get("caption_text") or payload.get("morphology_summary") or "")
        document_id = str(payload.get("document_id") or row.get("document_id") or "")
        source_row = self._source_rows.get(document_id, {})
        source_book = str(payload.get("source_book") or source_row.get("title") or document_id)
        edition = str(payload.get("edition") or source_row.get("edition") or "")
        pdf_page = payload.get("pdf_page")
        printed_page = payload.get("printed_page")
        figure_id = str(payload.get("figure_id") or payload.get("figure_label") or "")
        refs = payload.get("source_refs") or ()
        if isinstance(refs, str):
            refs = (refs,)
        for source_ref in refs:
            match = re.match(r"^([^/]+)/pdf_page/(\d+)(?:/printed_page/(\d+))?/figure/(.+)$", str(source_ref))
            if match:
                if pdf_page is None: pdf_page = int(match.group(2))
                if printed_page is None and match.group(3): printed_page = int(match.group(3))
                if not figure_id: figure_id = match.group(4)
                break
        # Source labels and expected answers remain private in audit provenance;
        # public_context is already redacted by the SQLite index.
        audit = {"record_type": row.get("record_type"), "record_id": row.get("record_id"), "hypothesis_ids": payload.get("hypothesis_ids", payload.get("normalized_entities", [])), "source_terms": payload.get("source_terms", [])}
        return ReferenceItem(
            prototype_id=str(row.get("record_id") or payload.get("prototype_id") or payload.get("asset_id") or payload.get("card_id")),
            image_path=str(payload.get("image_path") or ""), caption_text=caption,
            matched_features=tuple(row.get("matched_features") or public.get("feature_ids") or payload.get("feature_ids") or ([payload.get("feature_id")] if payload.get("feature_id") else payload.get("normalized_entities") or ())),
            score=float(row.get("score", 0.0)), scale=payload.get("scale") or payload.get("magnification") or "unknown",
            stain=tuple(payload.get("stain") or ()), source_book=source_book, edition=edition,
            pdf_page=pdf_page, printed_page=printed_page, figure_id=figure_id,
            observation_target=str(public.get("target_observation") or payload.get("discriminator_question") or ""),
            index_version=self.index_version, embedding_version=self.embedding_version, public_context=public, audit_provenance=audit,
        )


MorphologyRetriever = MorphologyLibraryRetriever

__all__ = ["MorphologyLibraryRetriever", "MorphologyRetriever", "INDEX_VERSION"]
