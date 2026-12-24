"""SQLite FTS index and deterministic metadata retrieval for morphology assets."""

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .extract import read_jsonl
from .terminology import DEFAULT_TERMINOLOGY


SCHEMA = """
CREATE TABLE IF NOT EXISTS source_documents (
  document_id TEXT PRIMARY KEY,
  payload_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pages (
  page_id TEXT PRIMARY KEY,
  document_id TEXT NOT NULL,
  pdf_page INTEGER NOT NULL,
  printed_page INTEGER,
  chapter TEXT,
  organ_scope TEXT,
  site_scope TEXT,
  candidate INTEGER NOT NULL,
  payload_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS assets (
  asset_id TEXT PRIMARY KEY,
  document_id TEXT NOT NULL,
  pdf_page INTEGER NOT NULL,
  printed_page INTEGER,
  figure_label TEXT,
  panel_label TEXT,
  organ_scope TEXT,
  site_scope TEXT,
  task_axis TEXT,
  dysplasia_axis TEXT,
  duplicate_of TEXT,
  preferred_asset_id TEXT,
  payload_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cards (
  card_id TEXT PRIMARY KEY,
  organ_scope TEXT NOT NULL,
  task_axis TEXT NOT NULL,
  dysplasia_axis TEXT NOT NULL,
  observation_type TEXT NOT NULL,
  payload_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS terminology (
  canonical TEXT NOT NULL,
  alias TEXT NOT NULL,
  PRIMARY KEY(canonical, alias)
);
CREATE VIRTUAL TABLE IF NOT EXISTS text_fts USING fts5(
  record_type UNINDEXED, record_id UNINDEXED, document_id UNINDEXED,
  organ_scope UNINDEXED, task_axis UNINDEXED, dysplasia_axis UNINDEXED,
  text, tokenize='unicode61'
);
CREATE INDEX IF NOT EXISTS pages_document_page ON pages(document_id, pdf_page);
CREATE INDEX IF NOT EXISTS assets_document_page ON assets(document_id, pdf_page);
"""


def _json(value: Mapping[str, Any]) -> str:
    return json.dumps(dict(value), ensure_ascii=False, sort_keys=True)


def _fts_query(query: str) -> str:
    # FTS5 syntax is useful for phrase searches but user-provided punctuation can
    # otherwise turn into operators. Expand known terms, then quote each token.
    expanded = DEFAULT_TERMINOLOGY.expand(query)
    tokens: List[str] = []
    for phrase in expanded:
        words = re.findall(r"[\w]+(?:[-/][\w]+)?", phrase.casefold())
        if words:
            tokens.append('"' + " ".join(words).replace('"', "") + '"')
    return " OR ".join(dict.fromkeys(tokens)) or '""'


def _insert_fts(conn: sqlite3.Connection, record_type: str, record_id: str, document_id: str, payload: Mapping[str, Any], text: str, *, organ_scope: str = "", task_axis: str = "", dysplasia_axis: str = "") -> None:
    conn.execute("INSERT INTO text_fts(record_type, record_id, document_id, organ_scope, task_axis, dysplasia_axis, text) VALUES (?, ?, ?, ?, ?, ?, ?)", (record_type, record_id, document_id, organ_scope, task_axis, dysplasia_axis, text))


def build_index(
    db_path: Path,
    source_manifest: Path,
    page_index: Path,
    assets_path: Optional[Path] = None,
    cards_path: Optional[Path] = None,
    terminology=DEFAULT_TERMINOLOGY,
) -> Dict[str, Any]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(SCHEMA)
        # Rebuild is explicit and deterministic. Source PDFs are never touched.
        for table in ("source_documents", "pages", "assets", "cards", "terminology", "text_fts"):
            conn.execute("DELETE FROM " + table)
        source_count = page_count = asset_count = card_count = 0
        for row in read_jsonl(source_manifest):
            doc_id = str(row["document_id"])
            conn.execute("INSERT INTO source_documents(document_id, payload_json) VALUES (?, ?)", (doc_id, _json(row)))
            source_count += 1
        for row in read_jsonl(page_index):
            page_id = f"{row['document_id']}_p{int(row['pdf_page']):04d}"
            conn.execute("INSERT INTO pages(page_id, document_id, pdf_page, printed_page, chapter, organ_scope, site_scope, candidate, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (page_id, row["document_id"], int(row["pdf_page"]), row.get("printed_page"), row.get("chapter", ""), row.get("organ_scope", "unknown"), row.get("site_scope", ""), int(bool(row.get("candidate"))), _json(row)))
            _insert_fts(conn, "page", page_id, str(row["document_id"]), row, " ".join([str(row.get("text_excerpt", "")), " ".join(row.get("source_terms", [])), " ".join(row.get("normalized_entities", [])), str(row.get("chapter", ""))]), organ_scope=str(row.get("organ_scope", "")), task_axis="morphology")
            page_count += 1
        if assets_path and assets_path.exists():
            for row in read_jsonl(assets_path):
                asset_id = str(row["asset_id"])
                conn.execute("INSERT INTO assets(asset_id, document_id, pdf_page, printed_page, figure_label, panel_label, organ_scope, site_scope, task_axis, dysplasia_axis, duplicate_of, preferred_asset_id, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (asset_id, row["document_id"], int(row["pdf_page"]), row.get("printed_page"), row.get("figure_label", ""), row.get("panel_label"), row.get("organ_scope", "unknown"), row.get("site_scope", ""), row.get("task_axis", "morphology"), row.get("dysplasia_axis", "none"), row.get("duplicate_of"), row.get("preferred_asset_id"), _json(row)))
                _insert_fts(conn, "asset", asset_id, str(row["document_id"]), row, " ".join([str(row.get("caption_text", "")), str(row.get("nearby_text", "")), " ".join(row.get("source_terms", [])), " ".join(row.get("normalized_entities", []))]), organ_scope=str(row.get("organ_scope", "")), task_axis=str(row.get("task_axis", "")), dysplasia_axis=str(row.get("dysplasia_axis", "none")))
                asset_count += 1
        if cards_path and cards_path.exists():
            for row in read_jsonl(cards_path):
                card_id = str(row.get("card_id") or row.get("prototype_id") or "")
                if not card_id:
                    continue
                organ = row.get("organ_scope", "unknown")
                task = row.get("task_axis", row.get("axis", "morphology"))
                dysplasia = row.get("dysplasia_axis", "none")
                conn.execute("INSERT INTO cards(card_id, organ_scope, task_axis, dysplasia_axis, observation_type, payload_json) VALUES (?, ?, ?, ?, ?, ?)", (card_id, organ, task, dysplasia, row.get("observation_type", "supportive"), _json(row)))
                source_refs = row.get("source_refs") or []
                document_id = str((source_refs[0] if source_refs else row.get("source_book") or row.get("document_id") or "").split("/")[0])
                card_text = " ".join([str(row.get("morphology_summary", "")), str(row.get("caption_text", "")), str(row.get("discriminator_question", "")), str(row.get("feature_id", "")), " ".join(row.get("feature_ids", [])), " ".join(row.get("hypothesis_ids", [])), " ".join(row.get("source_terms", []))])
                _insert_fts(conn, "card", card_id, document_id, row, card_text, organ_scope=str(organ), task_axis=str(task), dysplasia_axis=str(dysplasia))
                card_count += 1
        image_feature_count = 0
        if (assets_path and assets_path.exists()) or (cards_path and cards_path.exists()):
            from .image_retrieval import build_image_feature_rows

            # The descriptor builder uses a short-lived second connection so a
            # failed image read cannot invalidate the metadata transaction.
            conn.commit()
            image_rows = []
            if assets_path and assets_path.exists():
                image_rows.extend(read_jsonl(assets_path))
            if cards_path and cards_path.exists():
                image_rows.extend(read_jsonl(cards_path))
            image_feature_count = build_image_feature_rows(db_path, image_rows)
        from .text_embedding import build_text_feature_rows

        conn.commit()
        text_feature_count = build_text_feature_rows(db_path)
        for canonical, aliases in terminology.aliases.items():
            for alias in aliases:
                conn.execute("INSERT INTO terminology(canonical, alias) VALUES (?, ?)", (canonical, alias))
        conn.commit()
        return {"db_path": str(db_path), "sources": source_count, "pages": page_count, "assets": asset_count, "cards": card_count, "image_features": image_feature_count, "text_features": text_feature_count, "fts_records": source_count * 0 + page_count + asset_count + card_count}
    finally:
        conn.close()


def search_text(db_path: Path, query: str, *, limit: int = 20, organ_scope: str = "colorectal", task_axis: Optional[str] = None, dysplasia_axis: Optional[str] = None, record_types: Sequence[str] = ("asset", "card", "page"), include_duplicates: bool = False, max_per_document: int = 4, index_scope: str = "primary", include_secondary: bool = False) -> List[Dict[str, Any]]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        clauses = ["text_fts MATCH ?"]
        args: List[Any] = [_fts_query(query)]
        if organ_scope:
            if isinstance(organ_scope, (list, tuple, set)):
                placeholders_scope = ",".join("?" for _ in organ_scope)
                clauses.append("organ_scope IN (" + placeholders_scope + ")")
                args.extend(list(organ_scope))
            else:
                clauses.append("organ_scope = ?")
                args.append(organ_scope)
        if task_axis:
            clauses.append("task_axis = ?")
            args.append(task_axis)
        if dysplasia_axis:
            clauses.append("dysplasia_axis = ?")
            args.append(dysplasia_axis)
        placeholders = ",".join("?" for _ in record_types)
        clauses.append(f"record_type IN ({placeholders})")
        args.extend(record_types)
        if "page" in record_types:
            clauses.append("(record_type != 'page' OR record_id IN (SELECT page_id FROM pages WHERE candidate = 1))")
        args.append(max(int(limit), int(limit) * 4 if index_scope != "all" and not include_secondary else int(limit)))
        rows = conn.execute("SELECT record_type, record_id, document_id, organ_scope, task_axis, dysplasia_axis, bm25(text_fts) AS raw_score, text FROM text_fts WHERE " + " AND ".join(clauses) + " ORDER BY raw_score LIMIT ?", args).fetchall()
        results: List[Dict[str, Any]] = []
        per_document = {}
        for row in rows:
            payload = _load_payload(conn, row["record_type"], row["record_id"])
            if not include_duplicates and payload.get("duplicate_of"):
                continue
            secondary = bool(payload.get("secondary_reference")) or str(payload.get("reference_index") or "") == "secondary" or str(payload.get("organ_scope") or "") not in ("colorectal", "anal_canal")
            if index_scope == "primary" and not include_secondary and secondary:
                continue
            if index_scope == "secondary" and not secondary:
                continue
            document_id = str(row["document_id"])
            if max_per_document and per_document.get(document_id, 0) >= int(max_per_document):
                continue
            per_document[document_id] = per_document.get(document_id, 0) + 1
            score = float(-row["raw_score"])
            results.append({"record_type": row["record_type"], "record_id": row["record_id"], "document_id": document_id, "score": round(score, 6), "organ_scope": row["organ_scope"], "task_axis": row["task_axis"], "dysplasia_axis": row["dysplasia_axis"], "payload": payload, "public_context": _public_context(payload)})
        return results
    finally:
        conn.close()


def _load_payload(conn: sqlite3.Connection, record_type: str, record_id: str) -> Dict[str, Any]:
    table = {"page": "pages", "asset": "assets", "card": "cards"}[record_type]
    column = {"page": "page_id", "asset": "asset_id", "card": "card_id"}[record_type]
    row = conn.execute(f"SELECT payload_json FROM {table} WHERE {column} = ?", (record_id,)).fetchone()
    return json.loads(row[0]) if row else {}


def _public_context(payload: Mapping[str, Any]) -> Dict[str, Any]:
    # Keep source provenance and neutral observation text; source diagnostic labels
    # remain available in the private payload for audit and expert review.
    return {
        "asset_id": payload.get("asset_id"),
        "card_id": payload.get("card_id"),
        "morphology_summary": _redact_diagnostic_labels(payload.get("morphology_summary") or payload.get("caption_text") or payload.get("text_excerpt", "")),
        "caption_text": _redact_diagnostic_labels(payload.get("caption_text") or payload.get("morphology_summary") or payload.get("text_excerpt", "")),
        "feature_ids": list(payload.get("feature_ids") or ([payload.get("feature_id")] if payload.get("feature_id") else [value for value in (payload.get("normalized_entities") or []) if not str(value).startswith("H_")])),
        "adequacy_requirements": payload.get("adequacy_requirements", []),
        "scale_requirements": payload.get("scale_requirements", []),
        "scale": payload.get("scale") or payload.get("magnification") or "unknown",
        "magnification": payload.get("magnification") or payload.get("scale") or "unknown",
        "stain": payload.get("stain", []),
        "image_path": payload.get("image_path", ""),
        "target_observation": payload.get("discriminator_question", ""),
        "source_refs": payload.get("source_refs", []),
        "organ_scope": payload.get("organ_scope", "unknown"),
        "task_axis": payload.get("task_axis", "morphology"),
        "dysplasia_axis": payload.get("dysplasia_axis", "none"),
    }


def _redact_diagnostic_labels(value: Any) -> str:
    """Remove source diagnosis names from model-visible context.

    The private payload retains the verbatim caption and normalized entities for
    audit.  Reviewer-facing context contains neutral morphology wording only.
    """
    text = str(value or "")
    aliases = [
        "sessile serrated", "hyperplastic polyp", "traditional serrated",
        "tubulovillous adenoma", "tubular adenoma", "villous adenoma",
        "inflammatory cloacogenic polyp", "unclassified serrated adenoma",
        "mixed adenoma-serrated polyp",
    ]
    for canonical, values in DEFAULT_TERMINOLOGY.aliases.items():
        if canonical.startswith("H_"):
            aliases.append(canonical)
            aliases.extend(values)
    for alias in sorted(set(aliases), key=len, reverse=True):
        if not alias:
            continue
        text = re.sub(r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])", "[source lesion term]", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def database_summary(db_path: Path) -> Dict[str, Any]:
    conn = sqlite3.connect(str(db_path))
    try:
        tables = ("source_documents", "pages", "assets", "cards", "terminology", "text_fts")
        result = {table: int(conn.execute("SELECT COUNT(*) FROM " + table).fetchone()[0]) for table in tables}
        try:
            result["image_features"] = int(conn.execute("SELECT COUNT(*) FROM image_features").fetchone()[0])
        except sqlite3.OperationalError:
            result["image_features"] = 0
        try:
            result["text_features"] = int(conn.execute("SELECT COUNT(*) FROM text_features").fetchone()[0])
        except sqlite3.OperationalError:
            result["text_features"] = 0
        return result
    finally:
        conn.close()
