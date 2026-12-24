"""Safe retrieval adapter between the morphology library and AgentFlow.

The adapter never mutates ``ReviewerTaskRequestV1``, ``ReviewerObservationV1``,
``EvidenceRecord`` or ``AgentState``.  It produces a separate context sidecar so
that the closed AgentFlow contracts and the append-only evidence ledger remain
unchanged until a future, explicitly versioned backend is ready.
"""

import sqlite3
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple

from .context import MorphologyContextBundle, MorphologyContextItem
from .image_retrieval import search_hybrid, search_image
from .index import search_text
from .models import DYSPLASIA_AXES, ORGAN_SCOPES, TASK_AXES
from .provenance import (
    MorphologyRetrievalProvenance,
    MorphologySourceProvenance,
    file_sha256,
    query_hash,
    retrieval_id,
)
from .terminology import DEFAULT_TERMINOLOGY
from .retriever import MorphologyLibraryRetriever


class MorphologyRetrievalUnavailable(RuntimeError):
    """Raised when the configured library cannot serve a retrieval request."""


class MorphologyLibraryAdapter:
    """Text/image retrieval facade for Planner-to-Reviewer integration points."""

    def __init__(self, db_path: Path, *, source_manifest: Optional[Path] = None, default_limit: int = 5):
        self.db_path = Path(db_path)
        if not self.db_path.is_file():
            raise FileNotFoundError("Morphology library database does not exist: {0}".format(self.db_path))
        if int(default_limit) < 1:
            raise ValueError("default_limit must be positive")
        self.default_limit = int(default_limit)
        self.source_manifest = Path(source_manifest) if source_manifest else None
        self._db_sha256 = file_sha256(self.db_path)
        self._manifest_sha256 = (
            file_sha256(self.source_manifest)
            if self.source_manifest and self.source_manifest.is_file()
            else None
        )

    def retrieve_text(
        self,
        query: str,
        *,
        limit: Optional[int] = None,
        organ_scope: str = "colorectal",
        task_axis: Optional[str] = None,
        dysplasia_axis: Optional[str] = None,
        record_types: Sequence[str] = ("asset", "card"),
    ) -> MorphologyContextBundle:
        self._validate_filters(query, organ_scope, task_axis, dysplasia_axis, limit)
        actual_limit = int(limit or self.default_limit)
        filters = self._filters(organ_scope, task_axis, dysplasia_axis, record_types)
        try:
            rows = search_text(
                self.db_path,
                str(query),
                limit=actual_limit,
                organ_scope=organ_scope,
                task_axis=task_axis,
                dysplasia_axis=dysplasia_axis,
                record_types=tuple(record_types),
            )
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
            raise MorphologyRetrievalUnavailable(str(exc)) from exc
        return self._bundle(str(query), "fts5_text_v1", filters, actual_limit, rows)

    def retrieve_image(
        self,
        query_image: Path,
        *,
        limit: Optional[int] = None,
        organ_scope: str = "colorectal",
        task_axis: Optional[str] = None,
        dysplasia_axis: Optional[str] = None,
    ) -> MorphologyContextBundle:
        if not Path(query_image).is_file():
            raise FileNotFoundError("Query image does not exist: {0}".format(query_image))
        self._validate_filters("image:" + str(query_image), organ_scope, task_axis, dysplasia_axis, limit)
        actual_limit = int(limit or self.default_limit)
        filters = self._filters(organ_scope, task_axis, dysplasia_axis, ("asset",))
        try:
            rows = search_image(
                self.db_path,
                Path(query_image),
                limit=actual_limit,
                organ_scope=organ_scope,
                task_axis=task_axis,
                dysplasia_axis=dysplasia_axis,
            )
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
            raise MorphologyRetrievalUnavailable(str(exc)) from exc
        return self._bundle(
            "image:" + str(query_image),
            "rgb_gray_hist_v1",
            filters,
            actual_limit,
            rows,
        )

    def retrieve_hybrid(
        self,
        query: str,
        query_image: Path,
        *,
        limit: Optional[int] = None,
        organ_scope: str = "colorectal",
        task_axis: Optional[str] = None,
        dysplasia_axis: Optional[str] = None,
        text_weight: float = 0.55,
        image_weight: float = 0.45,
    ) -> MorphologyContextBundle:
        self._validate_filters(query, organ_scope, task_axis, dysplasia_axis, limit)
        if not Path(query_image).is_file():
            raise FileNotFoundError("Query image does not exist: {0}".format(query_image))
        actual_limit = int(limit or self.default_limit)
        filters = self._filters(organ_scope, task_axis, dysplasia_axis, ("asset", "card"))
        filters.update({"text_weight": float(text_weight), "image_weight": float(image_weight)})
        try:
            rows = search_hybrid(
                self.db_path,
                text_query=str(query),
                query_image=Path(query_image),
                limit=actual_limit,
                text_weight=float(text_weight),
                image_weight=float(image_weight),
                organ_scope=organ_scope,
                task_axis=task_axis,
                dysplasia_axis=dysplasia_axis,
            )
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
            raise MorphologyRetrievalUnavailable(str(exc)) from exc
        return self._bundle(str(query), "hybrid_bm25_rgb_gray_hist_v1", filters, actual_limit, rows)

    def retrieve_for_question(
        self,
        question: Any,
        action: Optional[Any] = None,
        *,
        candidate_hypothesis_ids: Iterable[str] = (),
        organ_scope: str = "colorectal",
        task_axis: Optional[str] = None,
        dysplasia_axis: Optional[str] = None,
        limit: Optional[int] = None,
        query_scale_hint: Optional[str] = None,
    ) -> MorphologyContextBundle:
        """Build a library query from a Planner question without changing it.

        Candidate hypothesis IDs are used only inside the retrieval query.  The
        resulting reviewer sidecar contains neutral morphology text and never
        exposes the ranking boundary or expected diagnosis.
        """

        terms = []
        for value in (
            getattr(question, "target_feature", ""),
            getattr(question, "question", ""),
            getattr(action, "goal", "") if action is not None else "",
        ):
            if str(value).strip():
                terms.append(str(value).strip())
        if action is not None:
            for feature_id in getattr(action, "target_features", ()):
                if str(feature_id).strip():
                    terms.append(str(feature_id).strip())
        for hypothesis_id in candidate_hypothesis_ids:
            aliases = DEFAULT_TERMINOLOGY.aliases_for(str(hypothesis_id))
            if aliases:
                terms.append(" ".join(aliases))
        if query_scale_hint:
            terms.append(str(query_scale_hint))
        query = " ".join(dict.fromkeys(terms)).strip()
        if not query:
            raise ValueError("Planner question/action did not provide a morphology query")
        return self.retrieve_text(
            query,
            limit=limit,
            organ_scope=organ_scope,
            task_axis=task_axis,
            dysplasia_axis=dysplasia_axis,
        )

    def retrieve_for_action(self, action: Any, question: Optional[Any] = None, **kwargs) -> MorphologyContextBundle:
        """Convenience alias for callers whose Planner hook is action-first."""

        question = question if question is not None else action
        reviewer_id = str(getattr(action, "reviewer_id", "") or getattr(action, "reviewer", ""))
        task_profile = str(getattr(action, "task_profile", ""))
        if "dysplasia" in reviewer_id.casefold() or "dysplasia" in task_profile.casefold():
            # Keep the dysplasia axis independent from morphology retrieval.  The
            # legacy sidecar API has no scale argument, so the query explicitly
            # records the required 20x primary / 10x context observation target.
            kwargs.setdefault("task_axis", "dysplasia")
            if "allowed_scales" not in kwargs:
                kwargs["query_scale_hint"] = "20x primary 10x parent context"
        return self.retrieve_for_question(question, action=action, **kwargs)

    def retrieve_reference_bundle(self, query: Any = None, **kwargs):
        """Return the plan-level neutral ``ReferenceBundle`` API.

        Existing AgentFlow callers continue to use ``MorphologyContextBundle``;
        this explicit method lets newer callers opt into the prototype-bank
        contract without ever writing directly to the evidence ledger.
        """
        return MorphologyLibraryRetriever(
            self.db_path,
            source_manifest=self.source_manifest,
            default_limit=self.default_limit,
        ).search(query, **kwargs)

    @staticmethod
    def sidecar_for_request(request: Any, bundle: MorphologyContextBundle):
        """Pair a sidecar with a request without mutating the request object."""

        request_id = getattr(request, "request_id", None)
        if request_id is None and isinstance(request, Mapping):
            request_id = request.get("request_id")
        return bundle.to_reviewer_sidecar(request_id=request_id)

    def _bundle(self, query, backend, filters, limit, rows):
        items = []
        seen = set()
        deduplicated = 0
        for row in rows:
            record_id = str(row.get("record_id") or "")
            if not record_id or record_id in seen:
                continue
            payload = dict(row.get("payload") or {})
            duplicate_of = payload.get("duplicate_of")
            if duplicate_of:
                deduplicated += 1
                continue
            seen.add(record_id)
            context = dict(row.get("public_context") or {})
            raw_source_refs = payload.get("source_refs", ())
            if isinstance(raw_source_refs, str):
                raw_source_refs = (raw_source_refs,)
            raw_source_refs = tuple(str(item) for item in raw_source_refs if str(item).strip())
            document_id = str(row.get("document_id") or payload.get("document_id") or "unknown")
            pdf_page = self._int_or_none(payload.get("pdf_page"))
            printed_page = self._int_or_none(payload.get("printed_page"))
            figure_label = str(payload.get("figure_label") or "")
            # Card records keep their source location in refs such as
            # ``DOC/pdf_page/525/figure/Figure 4.39`` rather than duplicating
            # page columns.  Parse that stable reference for equivalent audit
            # provenance.
            for source_ref in raw_source_refs:
                match = re.match(
                    r"^([^/]+)/pdf_page/(\d+)(?:/printed_page/(\d+))?/figure/(.+)$",
                    source_ref,
                )
                if not match:
                    continue
                document_id = document_id if document_id != "unknown" else match.group(1)
                if pdf_page is None:
                    pdf_page = int(match.group(2))
                if printed_page is None and match.group(3):
                    printed_page = int(match.group(3))
                if not figure_label:
                    figure_label = match.group(4)
                break
            source = MorphologySourceProvenance(
                document_id=document_id,
                pdf_page=pdf_page,
                printed_page=printed_page,
                chapter=str(payload.get("chapter") or ""),
                figure_label=figure_label,
                panel_label=payload.get("panel_label"),
                source_refs=raw_source_refs,
            )
            items.append(
                MorphologyContextItem(
                    context_id="MCTX_{0}".format(record_id),
                    record_type=str(row.get("record_type") or ""),
                    record_id=record_id,
                    document_id=source.document_id,
                    score=float(row.get("score", 0.0)),
                    public_context=context,
                    source=source,
                    image_ref=(str(payload.get("image_path")) if payload.get("image_path") else None),
                    image_sha256=(str(payload.get("image_sha256")) if payload.get("image_sha256") else None),
                )
            )
        if deduplicated:
            filters = dict(filters)
            filters["deduplicated_results"] = deduplicated
        run_id = retrieval_id(
            query=query,
            backend=backend,
            filters=filters,
            library_db_sha256=self._db_sha256,
            limit=limit,
        )
        provenance = MorphologyRetrievalProvenance(
            retrieval_id=run_id,
            query_hash=query_hash(query),
            library_db_sha256=self._db_sha256,
            backend=backend,
            filters=filters,
            result_count=len(items),
            source_manifest_sha256=self._manifest_sha256,
        )
        limitations = ()
        if not items:
            limitations = ("No morphology-library result matched the requested scope",)
        return MorphologyContextBundle(
            query=query,
            items=tuple(items),
            provenance=provenance,
            limitations=limitations,
        )

    @staticmethod
    def _int_or_none(value):
        if value in (None, ""):
            return None
        return int(value)

    @staticmethod
    def _filters(organ_scope, task_axis, dysplasia_axis, record_types):
        return {
            "organ_scope": organ_scope,
            "task_axis": task_axis,
            "dysplasia_axis": dysplasia_axis,
            "record_types": list(record_types),
        }

    @staticmethod
    def _validate_filters(query, organ_scope, task_axis, dysplasia_axis, limit):
        if not str(query).strip():
            raise ValueError("morphology query must not be empty")
        if organ_scope not in ORGAN_SCOPES:
            raise ValueError("invalid organ_scope: {0}".format(organ_scope))
        if task_axis is not None and task_axis not in TASK_AXES:
            raise ValueError("invalid task_axis: {0}".format(task_axis))
        if dysplasia_axis is not None and dysplasia_axis not in DYSPLASIA_AXES:
            raise ValueError("invalid dysplasia_axis: {0}".format(dysplasia_axis))
        if limit is not None and int(limit) < 1:
            raise ValueError("limit must be positive")
