"""Small, auditable retrieval evaluation for fixed morphology query sets."""

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from .image_retrieval import search_image
from .index import search_text


def read_query_specs(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict) or not row.get("query_id"):
                    raise ValueError("each evaluation row requires query_id")
                rows.append(row)
    return rows


def _hit(row: Mapping[str, Any], spec: Mapping[str, Any]) -> bool:
    expected_ids = set(str(value) for value in spec.get("expected_asset_ids", ()))
    expected_docs = set(str(value) for value in spec.get("expected_document_ids", ()))
    expected_hypotheses = set(str(value) for value in spec.get("expected_hypothesis_ids", ()))
    payload = row.get("payload") or {}
    if expected_ids and str(row.get("record_id")) in expected_ids:
        return True
    if expected_docs and str(row.get("document_id")) in expected_docs:
        return True
    if expected_hypotheses and expected_hypotheses.intersection(set(payload.get("hypothesis_ids", ())) | set(payload.get("normalized_entities", ()) )):
        return True
    return not expected_ids and not expected_docs and not expected_hypotheses


def _metrics(results_by_query: Mapping[str, Sequence[Mapping[str, Any]]], specs: Sequence[Mapping[str, Any]], ks: Sequence[int]) -> Dict[str, Any]:
    result = {"queries": len(specs), "recall_at_k": {}, "mrr": 0.0, "source_diversity": 0.0}
    for k in ks:
        hits = []
        for spec in specs:
            rows = results_by_query.get(str(spec["query_id"]), ())[: int(k)]
            hits.append(any(_hit(row, spec) for row in rows))
        result["recall_at_k"][str(k)] = sum(1 for hit in hits if hit) / float(max(1, len(hits)))
    reciprocal = []
    diversity = []
    for spec in specs:
        rows = results_by_query.get(str(spec["query_id"]), ())
        rank = None
        for index, row in enumerate(rows, 1):
            if _hit(row, spec):
                rank = index
                break
        reciprocal.append(1.0 / rank if rank else 0.0)
        diversity.append(len(set(str(row.get("document_id")) for row in rows)) / float(max(1, len(rows))))
    result["mrr"] = sum(reciprocal) / float(max(1, len(reciprocal)))
    result["source_diversity"] = sum(diversity) / float(max(1, len(diversity)))
    return result


def evaluate_text(db_path: Path, specs: Sequence[Mapping[str, Any]], *, ks: Sequence[int] = (1, 3, 5, 10)) -> Dict[str, Any]:
    results = {}
    for spec in specs:
        rows = search_text(
            db_path,
            str(spec.get("text_query", "")),
            limit=max(ks),
            organ_scope=str(spec.get("organ_scope", "colorectal")),
            task_axis=spec.get("task_axis"),
            dysplasia_axis=spec.get("dysplasia_axis"),
            record_types=tuple(spec.get("record_types", ("asset", "card"))),
        )
        results[str(spec["query_id"])] = rows
    return {"mode": "text", "metrics": _metrics(results, specs, ks), "results": results}


def evaluate_image(db_path: Path, specs: Sequence[Mapping[str, Any]], *, ks: Sequence[int] = (1, 3, 5, 10)) -> Dict[str, Any]:
    results = {}
    for spec in specs:
        if not spec.get("query_image"):
            results[str(spec["query_id"])] = []
            continue
        results[str(spec["query_id"])] = search_image(
            db_path,
            Path(str(spec["query_image"])),
            limit=max(ks),
            organ_scope=str(spec.get("organ_scope", "colorectal")),
            task_axis=spec.get("task_axis"),
            dysplasia_axis=spec.get("dysplasia_axis"),
        )
    return {"mode": "image", "metrics": _metrics(results, specs, ks), "results": results}


def write_report(path: Path, report: Mapping[str, Any]) -> None:
    Path(path).write_text(json.dumps(dict(report), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

