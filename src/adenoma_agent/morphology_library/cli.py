"""Command line entry points for the morphology library pilot."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .extract import P0_DOCUMENT_IDS, PILOT_RULES, build_page_assets, cards_from_assets, extract_native_image_assets, extract_pages, page_candidates, read_jsonl, write_jsonl
from .index import build_index, database_summary, search_text
from .manifest import build_source_manifest
from .dedup import annotate_page_version_duplicates, deduplicate_assets
from .image_retrieval import search_hybrid, search_image
from .text_embedding import search_text_embedding
from .evaluation import evaluate_image, evaluate_text, read_query_specs, write_report
from .dysplasia import build_dysplasia_records
from .cards import prototype_cards_from_assets
from .audit import audit_assets, read_jsonl as read_audit_jsonl, write_report as write_audit_report


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest_rows(path: Path) -> List[Dict[str, Any]]:
    return list(read_jsonl(path))


def build_pilot(
    source_dir: Path,
    output_dir: Path,
    *,
    render: bool = True,
    dpi: int = 120,
    max_assets: int = 500,
    documents: Optional[Sequence[str]] = None,
    native_images: bool = True,
    per_document_cap: Optional[int] = None,
    visual_screen: bool = False,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "source_manifest.jsonl"
    rows = build_source_manifest(source_dir, manifest_path)
    selected = set(documents or P0_DOCUMENT_IDS)
    page_rows: List[Dict[str, Any]] = []
    candidate_rows: List[Dict[str, Any]] = []
    source_by_id = {str(row["document_id"]): row for row in rows}
    for document_id in sorted(selected):
        row = source_by_id.get(document_id)
        if not row:
            continue
        pages, text_status, warning = extract_pages(
            source_dir / str(row["source_path"]),
            expected_pages=int(row.get("page_count") or 0) or None,
        )
        book_rows = page_candidates(document_id, pages, all_pages=True)
        for page_row in book_rows:
            page_row["text_extraction_status"] = text_status
            page_row["usage_boundary"] = row.get("usage_boundary", "internal_research_only_pending_rights_review")
            page_row["rights_status"] = row.get("rights_status", "unknown")
            if warning:
                page_row["extraction_warning"] = warning
        page_rows.extend(book_rows)
    # Stable ordering and a bounded pilot make human review practical. Preserve all
    # page metadata; only emitted assets are capped.
    page_rows.sort(key=lambda row: (row["document_id"], int(row["pdf_page"])))
    page_rows, version_merge_summary = annotate_page_version_duplicates(page_rows)
    candidate_rows = [page_row for page_row in page_rows if page_row.get("candidate")]
    candidate_rows.sort(key=lambda row: (-int(row.get("candidate_score", 0)), row["document_id"], int(row["pdf_page"])))
    if per_document_cap is not None and int(per_document_cap) > 0:
        selected_candidates = []
        for document_id in sorted(selected):
            book_candidates = [row for row in candidate_rows if row["document_id"] == document_id]
            selected_candidates.extend(book_candidates[: int(per_document_cap)])
        selected_candidates.sort(key=lambda row: (row["document_id"], int(row["pdf_page"])))
    else:
        selected_candidates = candidate_rows[:max_assets]
    pages_path = output_dir / "page_index.jsonl"
    write_jsonl(pages_path, page_rows)
    candidate_path = output_dir / "candidate_pages.jsonl"
    write_jsonl(candidate_path, selected_candidates)

    render_dir = output_dir / "page_renders"
    render_dir.mkdir(parents=True, exist_ok=True)
    page_assets: List[Dict[str, Any]] = []
    render_count = 0
    for page_row in selected_candidates:
        image_path = ""
        source_row = source_by_id[page_row["document_id"]]
        source_path = source_dir / str(source_row["source_path"])
        if render:
            image_path = _render_page(source_path, int(page_row["pdf_page"]), render_dir, page_row["document_id"], dpi)
            if image_path:
                render_count += 1
        for asset in build_page_assets(
            page_row,
            document_id=page_row["document_id"],
            image_root=render_dir,
            rights_status=str(page_row.get("rights_status") or source_row.get("rights_status") or "unknown"),
        ):
            if image_path:
                asset["image_path"] = str(Path(image_path).relative_to(output_dir))
                asset["image_sha256"] = _sha256(Path(image_path))
                asset["metadata"]["render_status"] = "rendered"
                asset["metadata"]["render_dpi"] = dpi
            asset["metadata"]["usage_boundary"] = page_row.get("usage_boundary", "internal_research_only_pending_rights_review")
            asset["metadata"]["rights_status_source"] = page_row.get("rights_status", source_row.get("rights_status", "unknown"))
            asset["metadata"]["rights_review_required"] = str(asset.get("rights_status") or "unknown") == "unknown"
            if page_row.get("text_duplicate_group"):
                asset["metadata"]["text_duplicate_group"] = page_row.get("text_duplicate_group")
                asset["metadata"]["preferred_page_id"] = page_row.get("preferred_page_id")
                asset["metadata"]["duplicate_page_of"] = page_row.get("duplicate_page_of")
            page_assets.append(asset)
    # Figure labels/panels can produce multiple assets per page. Bound at the same
    # pilot size and keep deterministic first occurrence ordering.
    if per_document_cap is None:
        page_assets = page_assets[:max_assets]
    native_assets: List[Dict[str, Any]] = []
    if native_images:
        for document_id in sorted(selected):
            source_row = source_by_id.get(document_id)
            if not source_row:
                continue
            document_candidates = [row for row in selected_candidates if row["document_id"] == document_id]
            native_limit = int(per_document_cap) if per_document_cap is not None and int(per_document_cap) > 0 else max_assets // 2
            native_rows = extract_native_image_assets(
                source_dir / str(source_row["source_path"]),
                document_id,
                document_candidates,
                output_dir,
                max_assets=native_limit,
                split_composites=True,
                rights_status=str(source_row.get("rights_status") or "unknown"),
                visual_screen=visual_screen,
            )
            for asset in native_rows:
                asset["metadata"]["usage_boundary"] = source_row.get("usage_boundary", "internal_research_only_pending_rights_review")
                asset["metadata"]["rights_review_required"] = str(asset.get("rights_status") or "unknown") == "unknown"
            native_assets.extend(native_rows)
            if per_document_cap is None and len(native_assets) >= max_assets // 2:
                native_assets = native_assets[:max_assets // 2]
                break
    write_jsonl(output_dir / "page_assets.jsonl", page_assets)
    write_jsonl(output_dir / "native_assets.jsonl", native_assets)
    assets = native_assets + page_assets
    if per_document_cap is None:
        assets = assets[:max_assets]
    assets, dedup_summary = deduplicate_assets(assets, image_root=str(output_dir))
    assets_path = output_dir / "figure_assets.jsonl"
    write_jsonl(assets_path, assets)
    cards = cards_from_assets(assets)
    cards_path = output_dir / "morphology_cards.jsonl"
    write_jsonl(cards_path, cards)
    prototype_cards = [card.to_dict() for card in prototype_cards_from_assets(assets)]
    prototype_cards_path = output_dir / "prototype_cards.jsonl"
    write_jsonl(prototype_cards_path, prototype_cards)
    dysplasia_records = build_dysplasia_records(assets)
    dysplasia_path = output_dir / "dysplasia_review_records.jsonl"
    write_jsonl(dysplasia_path, dysplasia_records)
    db_path = output_dir / "library.sqlite"
    index_summary = build_index(db_path, manifest_path, pages_path, assets_path, cards_path)
    rights_values = sorted({str(row.get("rights_status") or "unknown") for row in rows})
    usage_boundaries = sorted({str(row.get("usage_boundary") or "internal_research_only_pending_rights_review") for row in rows})
    report = {
        "schema_version": "morphology_library_pilot_report_v1",
        "source_manifest": str(manifest_path),
        "documents_requested": sorted(selected),
        "manifest_source_count": len(source_by_id),
        "documents_indexed": sorted(document_id for document_id in selected if document_id in source_by_id),
        "page_count": len(page_rows),
        "candidate_page_count": len(candidate_rows),
        "selected_candidate_page_count": len(selected_candidates),
        "asset_count": len(assets),
        "page_asset_count": len(page_assets),
        "native_asset_count": len(native_assets),
        "native_bbox_count": sum(1 for asset in assets if asset.get("source_bbox") is not None),
        "caption_bound_asset_count": sum(1 for asset in assets if asset.get("caption_bbox") is not None),
        "panel_child_count": sum(1 for asset in assets if asset.get("metadata", {}).get("asset_kind") == "native_composite_panel"),
        "card_count": len(cards),
        "prototype_card_count": len(prototype_cards),
        "dysplasia_record_count": len(dysplasia_records),
        "dysplasia_state_counts": _state_counts(dysplasia_records),
        "dysplasia_parent_context_pair_count": sum(1 for record in dysplasia_records if record.get("parent_context_asset_ids")),
        "rendered_page_count": render_count,
        "render_dpi": dpi if render else None,
        "index": index_summary,
        "coverage": _coverage(assets, cards),
        "rights_status": rights_values[0] if len(rights_values) == 1 else "mixed",
        "usage_boundary": usage_boundaries[0] if len(usage_boundaries) == 1 else "mixed",
        "asset_granularity": "mixed_native_and_page" if native_assets else "page_or_composite",
        "panel_extraction_status": "partial_native" if native_assets else "deferred",
        "source_bbox_status": "native_bboxes_for_native_assets" if native_assets else "page_bbox_deferred",
        "dedup_status": "exact_annotation_completed_perceptual_deferred",
        "dedup": dedup_summary,
        "version_merge": version_merge_summary,
        "expert_verified_card_count": 0,
        "gold_cards_status": "not_started_machine_drafts_only",
        "next_review_step": "expert_review_required",
    }
    (output_dir / "pilot_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def _render_page(source_path: Path, pdf_page: int, render_dir: Path, document_id: str, dpi: int) -> str:
    target_prefix = render_dir / f"{document_id}_p{pdf_page:04d}"
    target = target_prefix.with_suffix(".jpg")
    if target.exists():
        return str(target)
    proc = subprocess.run(["pdftoppm", "-f", str(pdf_page), "-l", str(pdf_page), "-singlefile", "-jpeg", "-r", str(dpi), str(source_path), str(target_prefix)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, check=False)
    generated = target_prefix.with_suffix(".jpg")
    if proc.returncode or not generated.exists():
        return ""
    return str(generated)


def _coverage(assets: Iterable[Mapping[str, Any]], cards: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    hypotheses = set()
    dysplasia = set()
    for asset in assets:
        hypotheses.update(asset.get("normalized_entities", []))
        axis = asset.get("dysplasia_axis", "none")
        if axis != "none":
            dysplasia.add(axis)
    for card in cards:
        hypotheses.update(card.get("hypothesis_ids", []))
        axis = card.get("dysplasia_axis", "none")
        if axis != "none":
            dysplasia.add(axis)
    return {"hypothesis_or_entity_ids": sorted(hypotheses), "dysplasia_axes": sorted(dysplasia), "required_hypotheses_present": sorted({"H_SSL", "H_HP", "H_TSA", "H_TA", "H_TVA", "H_USA", "H_INFLAMMATORY"}.intersection(hypotheses))}


def _state_counts(records: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    counts = {}
    for record in records:
        state = str(record.get("dysplasia_state", "none"))
        counts[state] = counts.get(state, 0) + 1
    return dict(sorted(counts.items()))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="morphology-library")
    sub = parser.add_subparsers(dest="command")
    manifest = sub.add_parser("manifest", help="build deterministic source manifest")
    manifest.add_argument("--source-dir", type=Path, required=True)
    manifest.add_argument("--output", type=Path, required=True)
    pilot = sub.add_parser("pilot", help="build P0 text/figure/card/SQLite pilot")
    pilot.add_argument("--source-dir", type=Path, required=True)
    pilot.add_argument("--output-dir", type=Path, required=True)
    pilot.add_argument("--no-render", action="store_true")
    pilot.add_argument("--dpi", type=int, default=120)
    pilot.add_argument("--max-assets", type=int, default=500)
    pilot.add_argument(
        "--per-document-cap",
        type=int,
        help="cap selected candidate pages and native assets independently for each book; prevents the first book from consuming the global cap",
    )
    pilot.add_argument(
        "--visual-screen",
        action="store_true",
        help="reject obvious arrow/mask/text image objects during native extraction; retain uncertain cases for review",
    )
    pilot.add_argument(
        "--native-images",
        action="store_true",
        default=True,
        help="extract native image objects with pdftohtml bboxes (default)",
    )
    pilot.add_argument(
        "--page-only",
        action="store_false",
        dest="native_images",
        help="disable native image extraction and emit page review surfaces only",
    )
    pilot.add_argument("--document", action="append", dest="documents")
    index = sub.add_parser("index", help="build SQLite FTS index from JSONL artifacts")
    index.add_argument("--manifest", type=Path, required=True)
    index.add_argument("--pages", type=Path, required=True)
    index.add_argument("--assets", type=Path)
    index.add_argument("--cards", type=Path)
    index.add_argument("--db", type=Path, required=True)
    search = sub.add_parser("search", help="search text metadata/cards/assets")
    search.add_argument("--db", type=Path, required=True)
    search.add_argument("--query", required=True)
    search.add_argument("--limit", type=int, default=10)
    search.add_argument("--organ-scope", default="colorectal")
    search.add_argument("--task-axis")
    search.add_argument("--dysplasia-axis")
    search.add_argument("--record-type", action="append", dest="record_types")
    image = sub.add_parser("image-search", help="search image assets with deterministic descriptor")
    image.add_argument("--db", type=Path, required=True)
    image.add_argument("--image", type=Path, required=True)
    image.add_argument("--limit", type=int, default=10)
    image.add_argument("--organ-scope", default="colorectal")
    image.add_argument("--task-axis")
    image.add_argument("--dysplasia-axis")
    hybrid = sub.add_parser("hybrid-search", help="combine text BM25 and image retrieval")
    hybrid.add_argument("--db", type=Path, required=True)
    hybrid.add_argument("--query")
    hybrid.add_argument("--image", type=Path)
    hybrid.add_argument("--limit", type=int, default=10)
    hybrid.add_argument("--text-weight", type=float, default=0.55)
    hybrid.add_argument("--image-weight", type=float, default=0.45)
    hybrid.add_argument("--organ-scope", default="colorectal")
    hybrid.add_argument("--task-axis")
    hybrid.add_argument("--dysplasia-axis")
    semantic = sub.add_parser("semantic-search", help="search deterministic hashed text vectors")
    semantic.add_argument("--db", type=Path, required=True)
    semantic.add_argument("--query", required=True)
    semantic.add_argument("--limit", type=int, default=10)
    semantic.add_argument("--organ-scope", default="colorectal")
    semantic.add_argument("--task-axis")
    semantic.add_argument("--dysplasia-axis")
    summary = sub.add_parser("summary", help="summarize SQLite index")
    summary.add_argument("--db", type=Path, required=True)
    evaluate = sub.add_parser("evaluate", help="run fixed text or image retrieval evaluation")
    evaluate.add_argument("--db", type=Path, required=True)
    evaluate.add_argument("--queries", type=Path, required=True)
    evaluate.add_argument("--mode", choices=("text", "image"), default="text")
    evaluate.add_argument("--output", type=Path, required=True)
    audit = sub.add_parser("audit-assets", help="run a conservative read-only FigureAsset audit")
    audit.add_argument("--assets", type=Path, required=True)
    audit.add_argument("--source-manifest", type=Path)
    audit.add_argument("--page-index", type=Path, help="optional page index with cross-version duplicate annotations")
    audit.add_argument("--source-root", type=Path)
    audit.add_argument("--output", type=Path)
    audit.add_argument("--binding-threshold", type=float, default=0.8)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    if not args.command:
        _parser().print_help()
        return 2
    if args.command == "manifest":
        rows = build_source_manifest(args.source_dir, args.output)
        print(json.dumps({"sources": len(rows), "output": str(args.output)}, ensure_ascii=False))
    elif args.command == "pilot":
        report = build_pilot(source_dir=args.source_dir, output_dir=args.output_dir, render=not args.no_render, dpi=args.dpi, max_assets=args.max_assets, documents=args.documents, native_images=args.native_images, per_document_cap=args.per_document_cap, visual_screen=args.visual_screen)
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    elif args.command == "index":
        result = build_index(args.db, args.manifest, args.pages, args.assets, args.cards)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    elif args.command == "search":
        rows = search_text(args.db, args.query, limit=args.limit, organ_scope=args.organ_scope, task_axis=args.task_axis, dysplasia_axis=args.dysplasia_axis, record_types=tuple(args.record_types or ("asset", "card", "page")))
        print(json.dumps(rows, ensure_ascii=False, indent=2, sort_keys=True))
    elif args.command == "image-search":
        rows = search_image(args.db, args.image, limit=args.limit, organ_scope=args.organ_scope, task_axis=args.task_axis, dysplasia_axis=args.dysplasia_axis)
        print(json.dumps(rows, ensure_ascii=False, indent=2, sort_keys=True))
    elif args.command == "hybrid-search":
        rows = search_hybrid(args.db, text_query=args.query or "", query_image=args.image, limit=args.limit, text_weight=args.text_weight, image_weight=args.image_weight, organ_scope=args.organ_scope, task_axis=args.task_axis, dysplasia_axis=args.dysplasia_axis)
        print(json.dumps(rows, ensure_ascii=False, indent=2, sort_keys=True))
    elif args.command == "semantic-search":
        rows = search_text_embedding(args.db, args.query, limit=args.limit, organ_scope=args.organ_scope, task_axis=args.task_axis, dysplasia_axis=args.dysplasia_axis)
        print(json.dumps(rows, ensure_ascii=False, indent=2, sort_keys=True))
    elif args.command == "summary":
        print(json.dumps(database_summary(args.db), ensure_ascii=False, indent=2, sort_keys=True))
    elif args.command == "evaluate":
        specs = read_query_specs(args.queries)
        report = evaluate_text(args.db, specs) if args.mode == "text" else evaluate_image(args.db, specs)
        write_report(args.output, report)
        print(json.dumps(report["metrics"], ensure_ascii=False, indent=2, sort_keys=True))
    elif args.command == "audit-assets":
        assets = read_audit_jsonl(args.assets)
        sources = read_audit_jsonl(args.source_manifest) if args.source_manifest else None
        pages = read_audit_jsonl(args.page_index) if args.page_index else None
        report = audit_assets(
            assets,
            source_manifest=sources,
            page_index=pages,
            source_root=args.source_root,
            binding_threshold=args.binding_threshold,
        )
        if args.output:
            write_audit_report(args.output, report)
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
