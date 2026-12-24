"""Deterministic image descriptors used when pathology embedding models are unavailable.

This is a reproducible baseline for image-to-image and hybrid retrieval. It is kept
behind the same FigureAsset schema so a future CONCH/CLIP/FAISS backend can replace
the descriptor without changing provenance records.
"""

import json
import math
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from PIL import Image, ImageOps


DESCRIPTOR_VERSION = "rgb_gray_hist_v1"


def image_descriptor(path: Path) -> Tuple[List[float], Tuple[int, int]]:
    """Return a normalized RGB/grayscale descriptor and source dimensions."""
    with Image.open(str(path)) as image:
        dimensions = tuple(int(value) for value in image.size)
        rgb = image.convert("RGB")
        gray = ImageOps.grayscale(rgb)
        gray = gray.resize((16, 16), Image.BILINEAR)
        pixels = [float(value) / 255.0 for value in gray.getdata()]
        histograms = []
        for channel in range(3):
            values = [int(value) for value in rgb.resize((64, 64), Image.BILINEAR).getchannel(channel).getdata()]
            histogram = [0.0] * 16
            for value in values:
                histogram[min(15, value * 16 // 256)] += 1.0
            total = float(max(1, len(values)))
            histograms.extend(value / total for value in histogram)
        vector = pixels + histograms
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector], dimensions


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    return float(sum(float(a) * float(b) for a, b in zip(left, right)))


def build_image_feature_rows(db_path: Path, asset_rows: Iterable[Mapping[str, Any]]) -> int:
    """Populate image_features for assets with materialized local images."""
    db_path = Path(db_path)
    conn = sqlite3.connect(str(db_path))
    count = 0
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS image_features ("
            "record_id TEXT PRIMARY KEY, image_path TEXT NOT NULL, image_sha256 TEXT, "
            "descriptor_version TEXT NOT NULL, dimensions_json TEXT NOT NULL, vector_json TEXT NOT NULL)"
        )
        conn.execute("DELETE FROM image_features")
        for asset in asset_rows:
            image_path = str(asset.get("image_path") or "")
            if not image_path:
                continue
            path = Path(image_path)
            if not path.is_absolute():
                path = db_path.parent / path
            if not path.is_file():
                continue
            try:
                vector, dimensions = image_descriptor(path)
            except Exception:
                continue
            conn.execute(
                "INSERT OR REPLACE INTO image_features(record_id, image_path, image_sha256, descriptor_version, dimensions_json, vector_json) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    str(asset.get("asset_id") or asset.get("card_id") or asset.get("prototype_id")),
                    image_path,
                    str(asset.get("image_sha256") or ""),
                    DESCRIPTOR_VERSION,
                    json.dumps(list(dimensions)),
                    json.dumps(vector, separators=(",", ":")),
                ),
            )
            count += 1
        conn.commit()
        return count
    finally:
        conn.close()


def search_image(
    db_path: Path,
    query_image: Path,
    *,
    limit: int = 20,
    organ_scope: str = "colorectal",
    task_axis: Optional[str] = None,
    dysplasia_axis: Optional[str] = None,
    max_per_document: int = 4,
    index_scope: str = "primary",
    include_secondary: bool = False,
) -> List[Dict[str, Any]]:
    db_path = Path(db_path)
    vector, _ = image_descriptor(Path(query_image))
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT f.record_id, f.vector_json, a.document_id, a.payload_json, a.organ_scope, a.task_axis, a.dysplasia_axis "
            "FROM image_features f JOIN assets a ON a.asset_id = f.record_id "
            "UNION ALL "
            "SELECT f.record_id, f.vector_json, c.card_id AS document_id, c.payload_json, c.organ_scope, c.task_axis, c.dysplasia_axis "
            "FROM image_features f JOIN cards c ON c.card_id = f.record_id"
        ).fetchall()
        ranked = []
        for row in rows:
            if organ_scope and ((isinstance(organ_scope, (list, tuple, set)) and row["organ_scope"] not in organ_scope) or (not isinstance(organ_scope, (list, tuple, set)) and row["organ_scope"] != organ_scope)):
                continue
            if task_axis and row["task_axis"] != task_axis:
                continue
            if dysplasia_axis and row["dysplasia_axis"] != dysplasia_axis:
                continue
            candidate = json.loads(row["vector_json"])
            ranked.append((cosine_similarity(vector, candidate), row))
        ranked.sort(key=lambda item: (-item[0], str(item[1]["document_id"]), str(item[1]["record_id"])))
        results = []
        per_document = {}
        for score, row in ranked:
            payload = json.loads(row["payload_json"])
            document_id = str(payload.get("document_id") or payload.get("source_book") or row["document_id"])
            if per_document.get(document_id, 0) >= max_per_document:
                continue
            per_document[document_id] = per_document.get(document_id, 0) + 1
            secondary = bool(payload.get("secondary_reference")) or str(payload.get("reference_index") or "") == "secondary" or str(payload.get("organ_scope") or "") not in ("colorectal", "anal_canal")
            if index_scope == "primary" and not include_secondary and secondary:
                continue
            if index_scope == "secondary" and not secondary:
                continue
            if payload.get("duplicate_of"):
                continue
            results.append({
                "record_type": "asset" if conn.execute("SELECT 1 FROM assets WHERE asset_id = ?", (row["record_id"],)).fetchone() else "card",
                "record_id": row["record_id"],
                "document_id": document_id,
                "score": round(float(score), 6),
                "image_score": round(float(score), 6),
                "organ_scope": row["organ_scope"],
                "task_axis": row["task_axis"],
                "dysplasia_axis": row["dysplasia_axis"],
                "payload": payload,
                "public_context": _public_context(payload),
                "retrieval_backend": DESCRIPTOR_VERSION,
            })
            if len(results) >= int(limit):
                break
        return results
    finally:
        conn.close()


def search_hybrid(
    db_path: Path,
    *,
    text_query: str = "",
    query_image: Optional[Path] = None,
    limit: int = 20,
    text_weight: float = 0.55,
    image_weight: float = 0.45,
    organ_scope: str = "colorectal",
    task_axis: Optional[str] = None,
    dysplasia_axis: Optional[str] = None,
    index_scope: str = "primary",
    include_secondary: bool = False,
) -> List[Dict[str, Any]]:
    """Combine BM25 metadata retrieval and image descriptor similarity."""
    from .index import search_text

    text_results = search_text(
        db_path,
        text_query,
        limit=max(50, int(limit) * 4),
        organ_scope=organ_scope,
        task_axis=task_axis,
        dysplasia_axis=dysplasia_axis,
        record_types=("asset", "card") if text_query else ("asset",),
        index_scope=index_scope,
        include_secondary=include_secondary,
    ) if text_query else []
    image_results = search_image(
        db_path,
        Path(query_image),
        limit=max(50, int(limit) * 4),
        organ_scope=organ_scope,
        task_axis=task_axis,
        dysplasia_axis=dysplasia_axis,
        index_scope=index_scope,
        include_secondary=include_secondary,
    ) if query_image else []
    combined = {}
    max_text = max((float(row.get("score", 0.0)) for row in text_results), default=1.0) or 1.0
    for rank, row in enumerate(text_results):
        key = (row["record_type"], row["record_id"])
        combined.setdefault(key, {"row": row, "text_score": 0.0, "image_score": 0.0})
        combined[key]["text_score"] = max(combined[key]["text_score"], float(row.get("score", 0.0)) / max_text)
    for rank, row in enumerate(image_results):
        key = (row["record_type"], row["record_id"])
        combined.setdefault(key, {"row": row, "text_score": 0.0, "image_score": 0.0})
        combined[key]["image_score"] = max(combined[key]["image_score"], float(row.get("image_score", row.get("score", 0.0))))
    ranked = []
    for entry in combined.values():
        row = dict(entry["row"])
        score = float(text_weight) * entry["text_score"] + float(image_weight) * entry["image_score"]
        row["text_score"] = round(entry["text_score"], 6)
        row["image_score"] = round(entry["image_score"], 6)
        row["score"] = round(score, 6)
        row["retrieval_backend"] = "hybrid_bm25_" + (DESCRIPTOR_VERSION if query_image else "metadata")
        ranked.append(row)
    ranked.sort(key=lambda row: (-float(row["score"]), str(row.get("document_id", "")), str(row.get("record_id", ""))))
    return ranked[: int(limit)]


def _public_context(payload: Mapping[str, Any]) -> Dict[str, Any]:
    # Reuse the index redaction implementation without importing the SQLite search
    # function (which would create a circular dependency).
    from .index import _public_context as redact_context

    return redact_context(payload)
