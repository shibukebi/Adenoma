"""Dependency-free hashed text vectors for a replaceable semantic-search baseline."""

import hashlib
import json
import math
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


DESCRIPTOR_VERSION = "hashed_text_v1"
DIMENSIONS = 256


def text_descriptor(text: str, dimensions: int = DIMENSIONS) -> List[float]:
    vector = [0.0] * int(dimensions)
    tokens = re.findall(r"[a-z0-9]+(?:[-/][a-z0-9]+)?", str(text).casefold())
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    return float(sum(float(a) * float(b) for a, b in zip(left, right)))


def build_text_feature_rows(db_path: Path) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS text_features (record_type TEXT NOT NULL, record_id TEXT NOT NULL, document_id TEXT NOT NULL, descriptor_version TEXT NOT NULL, vector_json TEXT NOT NULL, PRIMARY KEY(record_type, record_id))")
        conn.execute("DELETE FROM text_features")
        rows = conn.execute("SELECT record_type, record_id, document_id, text FROM text_fts").fetchall()
        for record_type, record_id, document_id, text in rows:
            conn.execute("INSERT INTO text_features(record_type, record_id, document_id, descriptor_version, vector_json) VALUES (?, ?, ?, ?, ?)", (record_type, record_id, document_id, DESCRIPTOR_VERSION, json.dumps(text_descriptor(text), separators=(",", ":"))))
        conn.commit()
        return len(rows)
    finally:
        conn.close()


def search_text_embedding(db_path: Path, query: str, *, limit: int = 20, organ_scope: str = "colorectal", task_axis: Optional[str] = None, dysplasia_axis: Optional[str] = None, record_types: Sequence[str] = ("asset", "card"), index_scope: str = "primary", include_secondary: bool = False) -> List[Dict[str, Any]]:
    from .index import _load_payload, _public_context

    vector = text_descriptor(query)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        placeholders = ",".join("?" for _ in record_types)
        rows = conn.execute("SELECT f.record_type, f.record_id, f.document_id, f.vector_json, t.organ_scope, t.task_axis, t.dysplasia_axis FROM text_features f JOIN text_fts t ON t.record_type=f.record_type AND t.record_id=f.record_id WHERE f.record_type IN (" + placeholders + ")", list(record_types)).fetchall()
        ranked = []
        for row in rows:
            if organ_scope and ((isinstance(organ_scope, (list, tuple, set)) and row["organ_scope"] not in organ_scope) or (not isinstance(organ_scope, (list, tuple, set)) and row["organ_scope"] != organ_scope)):
                continue
            if task_axis and row["task_axis"] != task_axis:
                continue
            if dysplasia_axis and row["dysplasia_axis"] != dysplasia_axis:
                continue
            payload = _load_payload(conn, row["record_type"], row["record_id"])
            secondary = bool(payload.get("secondary_reference")) or str(payload.get("reference_index") or "") == "secondary" or str(payload.get("organ_scope") or "") not in ("colorectal", "anal_canal")
            if index_scope == "primary" and not include_secondary and secondary:
                continue
            if index_scope == "secondary" and not secondary:
                continue
            if payload.get("duplicate_of"):
                continue
            score = cosine_similarity(vector, json.loads(row["vector_json"]))
            ranked.append((score, row, payload))
        ranked.sort(key=lambda item: (-item[0], str(item[1]["document_id"]), str(item[1]["record_id"])))
        results = []
        for score, row, payload in ranked[: int(limit)]:
            results.append({"record_type": row["record_type"], "record_id": row["record_id"], "document_id": row["document_id"], "score": round(float(score), 6), "text_embedding_score": round(float(score), 6), "organ_scope": row["organ_scope"], "task_axis": row["task_axis"], "dysplasia_axis": row["dysplasia_axis"], "payload": payload, "public_context": _public_context(payload), "retrieval_backend": DESCRIPTOR_VERSION})
        return results
    finally:
        conn.close()
