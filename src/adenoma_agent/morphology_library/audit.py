"""Conservative, read-only audits for :class:`FigureAsset` records.

The extractor produces machine drafts.  This module does not turn extractor
metadata into expert truth: checks that require opening the source PDF or
looking at a rendered page are reported as ``unverified`` unless an explicit
review flag is present in the asset metadata.  Structural contradictions are
reported as ``fail`` so they cannot silently enter a gold set.
"""

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


CHECK_NAMES = (
    "source_page_figure",
    "caption_or_panel_binding",
    "figure_label/panel_label",
    "bbox",
    "magnification",
    "organ/site_scope",
    "duplicate_relation",
    "rights_status",
)
CHECK_STATUSES = ("pass", "warn", "fail", "unverified")
_ORGAN_SCOPES = {
    "colorectal",
    "stomach",
    "small_intestine",
    "appendix",
    "anal_canal",
    "esophagus",
    "multi-organ",
    "unknown",
}
_PANEL_RE = re.compile(r"^[A-H]$")
_FIGURE_RE = re.compile(r"^(?:fig(?:ure)?\.?|plate)\s*[A-Z]?[0-9]+(?:\.[0-9]+)*$", re.I)
_MAG_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*[x×]$", re.I)
_TEXT_MAG_RE = re.compile(r"(?:at\s*)?(\d+(?:\.\d+)?)\s*[x×]", re.I)
_MAG_FALSE_POSITIVE_RE = re.compile(
    r"\b(?:risk|more common|more frequent|increased|increase|relative|difference|thickness|population|incidence|field|mm)\b",
    re.I,
)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read JSONL without changing row order or values."""

    rows: List[Dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError("{} line {} is not an object".format(path, line_number))
        rows.append(value)
    return rows


def write_report(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _result(status: str, reason: str, **evidence: Any) -> Dict[str, Any]:
    if status not in CHECK_STATUSES:
        raise ValueError("invalid audit status: {}".format(status))
    payload: Dict[str, Any] = {"status": status, "reason": reason}
    if evidence:
        payload["evidence"] = evidence
    return payload


def _metadata(asset: Mapping[str, Any]) -> Mapping[str, Any]:
    value = asset.get("metadata")
    return value if isinstance(value, Mapping) else {}


def _explicit_check(asset: Mapping[str, Any], name: str) -> Optional[bool]:
    """Return an explicit human decision when one was recorded.

    The accepted forms intentionally live in metadata so the FigureAsset schema
    stays backwards compatible with existing JSONL artifacts.
    """

    metadata = _metadata(asset)
    values = metadata.get("audit_verified")
    if isinstance(values, Mapping) and name in values and isinstance(values[name], bool):
        return bool(values[name])
    key = name.replace("/", "_") + "_verified"
    if isinstance(metadata.get(key), bool):
        return bool(metadata[key])
    return None


def _valid_bbox(value: Any) -> Tuple[bool, Optional[Tuple[float, float, float, float]], str]:
    if value is None:
        return False, None, "missing"
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return False, None, "must contain four coordinates"
    try:
        coords = tuple(float(item) for item in value)
    except (TypeError, ValueError):
        return False, None, "coordinates must be numeric"
    if not all(math.isfinite(item) for item in coords):
        return False, None, "coordinates must be finite"
    if coords[2] <= coords[0] or coords[3] <= coords[1]:
        return False, coords, "x_max/y_max must be greater than x_min/y_min"
    return True, coords, "ok"


def _intersection_ratio(left: Sequence[float], right: Sequence[float]) -> float:
    x0 = max(left[0], right[0])
    y0 = max(left[1], right[1])
    x1 = min(left[2], right[2])
    y1 = min(left[3], right[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    intersection = (x1 - x0) * (y1 - y0)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    return intersection / max(1e-12, min(left_area, right_area))


def _source_row(asset: Mapping[str, Any], sources: Mapping[str, Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
    row = sources.get(str(asset.get("document_id", "")))
    return row if isinstance(row, Mapping) else None


def _source_page_figure(asset: Mapping[str, Any], sources: Mapping[str, Mapping[str, Any]], source_root: Optional[Path]) -> Dict[str, Any]:
    explicit = _explicit_check(asset, "source_page_figure")
    if explicit is False:
        return _result("fail", "explicit reviewer rejection")
    if explicit is True:
        return _result("pass", "explicit reviewer verification")
    page = asset.get("pdf_page")
    try:
        page_number = int(page)
    except (TypeError, ValueError):
        return _result("fail", "pdf_page is not an integer", pdf_page=page)
    if page_number < 1:
        return _result("fail", "pdf_page must be >= 1", pdf_page=page_number)
    printed_page = asset.get("printed_page")
    if printed_page is not None:
        try:
            if int(printed_page) < 0:
                return _result("fail", "printed_page must be non-negative", printed_page=printed_page)
        except (TypeError, ValueError):
            return _result("fail", "printed_page is not an integer", printed_page=printed_page)
    source = _source_row(asset, sources)
    if source is None and sources:
        return _result("fail", "document_id is absent from source manifest", document_id=asset.get("document_id"))
    page_count = source.get("page_count") if source else None
    if page_count not in (None, ""):
        try:
            if page_number > int(page_count):
                return _result("fail", "pdf_page exceeds source page_count", pdf_page=page_number, page_count=int(page_count))
        except (TypeError, ValueError):
            return _result("warn", "source manifest page_count is not numeric", page_count=page_count)
    if not str(asset.get("chapter") or "").strip():
        return _result("fail", "chapter is empty")
    figure = str(asset.get("figure_label") or "").strip()
    if not figure:
        return _result("fail", "figure_label is empty")
    if figure.casefold() == "page":
        return _result("unverified", "page-level asset has no source figure identity", pdf_page=page_number, printed_page=asset.get("printed_page"))
    source_path = source.get("source_path") if source else None
    available = bool(source_root and source_path and (source_root / str(source_path)).is_file())
    if printed_page is None:
        return _result(
            "warn",
            "printed_page is missing and must be recovered from the source footer",
            pdf_page=page_number,
            source_available=available,
        )
    return _result(
        "unverified",
        "source page/printed page/chapter/figure require visual source review",
        pdf_page=page_number,
        printed_page=asset.get("printed_page"),
        source_available=available,
    )


def _caption_binding(asset: Mapping[str, Any], binding_threshold: float) -> Dict[str, Any]:
    explicit = _explicit_check(asset, "caption_or_panel_binding")
    if explicit is False:
        return _result("fail", "explicit reviewer rejection")
    if explicit is True:
        return _result("pass", "explicit reviewer verification")
    method = str(asset.get("caption_binding_method") or "").strip().casefold()
    score_value = asset.get("caption_binding_score", 0.0)
    try:
        score = float(score_value)
    except (TypeError, ValueError):
        return _result("fail", "caption_binding_score is not numeric", score=score_value)
    if score < 0.0 or score > 1.0:
        return _result("fail", "caption_binding_score is outside [0, 1]", score=score)
    if method in {"figure_label_and_spatial_caption", "figure_label_and_spatial_caption_and_panel"} and score >= binding_threshold:
        return _result("pass", "strong extractor binding evidence", method=method, score=score)
    if method == "spatial_caption_without_figure_label":
        return _result("warn", "spatial caption found without figure-label evidence", method=method, score=score)
    if method == "page_text_fallback":
        return _result("unverified", "page-level text fallback cannot establish caption/panel binding", method=method, score=score)
    return _result("unverified", "caption/panel binding was not resolved", method=method or "missing", score=score)


def _figure_label_panel(asset: Mapping[str, Any]) -> Dict[str, Any]:
    explicit = _explicit_check(asset, "figure_label/panel_label")
    if explicit is False:
        return _result("fail", "explicit reviewer rejection")
    if explicit is True:
        return _result("pass", "explicit reviewer verification")
    figure = str(asset.get("figure_label") or "").strip()
    panel = asset.get("panel_label")
    if not figure:
        return _result("fail", "figure_label is empty")
    if figure.casefold() == "page":
        return _result("unverified", "page-level asset has no figure label to validate", panel_label=panel)
    if not _FIGURE_RE.match(figure):
        return _result("warn", "figure label uses a non-standard form and needs source review", figure_label=figure)
    caption = str(asset.get("caption_text") or "")
    figure_number = re.search(r"([0-9]+(?:\.[0-9]+)*)$", figure)
    if figure_number:
        subfigure_pattern = re.compile(
            r"(?:fig(?:ure)?\.?|plate)\s*" + re.escape(figure_number.group(1)) + r"\.\d+",
            re.I,
        )
        if subfigure_pattern.search(caption):
            if panel is None or str(panel).strip() == "":
                return _result(
                    "fail",
                    "caption contains a subfigure suffix but panel_label is missing",
                    figure_label=figure,
                )
            return _result(
                "warn",
                "caption contains a numeric subfigure suffix; panel mapping needs source review",
                figure_label=figure,
                panel_label=panel,
            )
    if panel is None or str(panel).strip() == "":
        return _result("unverified", "panel label is absent; panel identity requires source review", figure_label=figure)
    panel_text = str(panel).strip()
    if not _PANEL_RE.match(panel_text.upper()):
        return _result("fail", "panel_label must be a single letter A-H", panel_label=panel)
    if panel_text != panel_text.upper():
        return _result("warn", "panel_label is lower-case and should be normalized", panel_label=panel)
    if str(_metadata(asset).get("panel_label_source") or "").casefold() == "unresolved":
        return _result("warn", "panel label exists but extractor source is unresolved", panel_label=panel_text)
    return _result("unverified", "figure/panel identity still requires visual source review", figure_label=figure, panel_label=panel_text)


def _bbox(asset: Mapping[str, Any]) -> Dict[str, Any]:
    explicit = _explicit_check(asset, "bbox")
    if explicit is False:
        return _result("fail", "explicit reviewer rejection")
    if explicit is True:
        return _result("pass", "explicit reviewer verification")
    metadata = _metadata(asset)
    source_ok, source_bbox, source_reason = _valid_bbox(asset.get("source_bbox"))
    caption_ok, caption_bbox, caption_reason = _valid_bbox(asset.get("caption_bbox"))
    kind = str(metadata.get("asset_kind") or "page_or_composite")
    if asset.get("source_bbox") is not None and not source_ok:
        return _result("fail", "source_bbox is malformed", source_bbox_reason=source_reason)
    if asset.get("caption_bbox") is not None and not caption_ok:
        return _result("fail", "caption_bbox is malformed", caption_bbox_reason=caption_reason)
    normalized = metadata.get("source_bbox_normalized")
    if normalized is not None:
        normalized_ok, normalized_bbox, normalized_reason = _valid_bbox(normalized)
        if (
            not normalized_ok
            or normalized_bbox is None
            or normalized_bbox[0] < 0
            or normalized_bbox[1] < 0
            or normalized_bbox[2] > 1
            or normalized_bbox[3] > 1
        ):
            return _result("fail", "normalized source bbox is outside [0, 1]", normalized_bbox_reason=normalized_reason, source_bbox_normalized=normalized)
    if source_bbox is None:
        return _result("unverified", "source bbox is deferred", asset_kind=kind)
    if bool(metadata.get("source_bbox_clipped")):
        return _result("warn", "source bbox was clipped to page bounds", source_bbox=asset.get("source_bbox"), source_bbox_raw=metadata.get("source_bbox_raw"))
    width = source_bbox[2] - source_bbox[0]
    height = source_bbox[3] - source_bbox[1]
    if width < 20 or height < 20:
        return _result("fail", "source bbox is too small for a reliable figure asset", width=width, height=height)
    if width < 50 or height < 50:
        return _result("warn", "source bbox is unusually small and may be a decorative or extraction-noise object", width=width, height=height)
    if caption_bbox is None:
        return _result("unverified", "caption bbox is absent", asset_kind=kind)
    overlap = _intersection_ratio(source_bbox, caption_bbox)
    if overlap > 0.10:
        return _result("fail", "caption bbox substantially overlaps image bbox", overlap_ratio=round(overlap, 4))
    if overlap > 0:
        return _result("warn", "caption bbox slightly overlaps image bbox", overlap_ratio=round(overlap, 4))
    return _result("unverified", "bbox geometry is valid but visual region correctness needs review")


def _magnification(asset: Mapping[str, Any]) -> Dict[str, Any]:
    explicit = _explicit_check(asset, "magnification")
    if explicit is False:
        return _result("fail", "explicit reviewer rejection")
    if explicit is True:
        return _result("pass", "explicit reviewer verification")
    value = str(asset.get("magnification") or "unknown").strip()
    if value.casefold() == "unknown":
        return _result("unverified", "magnification is unknown")
    match = _MAG_RE.match(value)
    if not match or float(match.group(1)) <= 0:
        return _result("fail", "magnification is not a positive value such as 5x", magnification=value)
    figure = str(asset.get("figure_label") or "").strip().casefold()
    caption = str(asset.get("caption_text") or "")
    declared = _TEXT_MAG_RE.findall(caption)
    text_match = _TEXT_MAG_RE.search(caption)
    if text_match:
        match_context = caption[max(0, text_match.start() - 60): text_match.end() + 60]
    else:
        match_context = caption[:120]
    if _MAG_FALSE_POSITIVE_RE.search(match_context):
        return _result(
            "fail",
            "numeric x expression appears to describe a ratio, size, risk, or field rather than microscopy magnification",
            magnification=value,
            context=match_context,
        )
    if figure == "page":
        return _result("unverified", "magnification came from page-level text, not a bound figure caption", magnification=value)
    if any(abs(float(item) - float(match.group(1))) < 1e-9 for item in declared):
        return _result("pass", "magnification is explicitly present in bound caption text", magnification=value, caption_magnifications=declared)
    return _result("unverified", "magnification value lacks a bound-caption source", magnification=value)


def _organ_tokens(text: str) -> Dict[str, bool]:
    low = text.casefold()
    return {
        "colorectal": bool(re.search(r"\b(?:colon|colonic|colorectal|rectum|rectal)\b", low)),
        "anal_canal": bool(re.search(r"\banal(?: canal)?\b|cloacogenic", low)),
        "stomach": bool(re.search(r"\b(?:stomach|gastric)\w*\b", low)),
        "esophagus": bool(re.search(r"\b(?:esophag\w*|oesophag\w*)\b", low)),
        "small_intestine": bool(re.search(r"\b(?:duoden\w*|small intestine|jejun\w*|ile\w*)\b", low)),
        "appendix": bool(re.search(r"\bappend(?:ix|iceal)\w*\b", low)),
    }


def _organ_scope(asset: Mapping[str, Any]) -> Dict[str, Any]:
    explicit = _explicit_check(asset, "organ/site_scope")
    if explicit is False:
        return _result("fail", "explicit reviewer rejection")
    if explicit is True:
        return _result("pass", "explicit reviewer verification")
    scope = str(asset.get("organ_scope") or "").strip()
    site = str(asset.get("site_scope") or "").strip()
    if scope not in _ORGAN_SCOPES:
        return _result("fail", "invalid organ_scope", organ_scope=scope)
    if not site:
        return _result("fail", "site_scope is empty", organ_scope=scope)
    metadata = _metadata(asset)
    text = " ".join(str(asset.get(key) or "") for key in ("caption_text", "nearby_text", "chapter", "site_scope"))
    observed = _organ_tokens(text)
    non_colorectal = [key for key in ("stomach", "esophagus", "small_intestine", "appendix") if observed[key]]
    if scope == "colorectal" and non_colorectal and not (observed["colorectal"] or observed["anal_canal"]):
        return _result("fail", "text indicates a non-colorectal site while organ_scope is colorectal", organ_scope=scope, observed=non_colorectal)
    if scope != "multi-organ" and len(non_colorectal) > 1:
        return _result("warn", "text mentions multiple secondary organ sites", organ_scope=scope, observed=non_colorectal)
    secondary = metadata.get("secondary_reference")
    if secondary is False and scope != "colorectal" and scope != "anal_canal":
        return _result("warn", "non-colorectal asset is not marked secondary_reference", organ_scope=scope)
    if secondary is True and scope in {"colorectal", "anal_canal"}:
        return _result("warn", "secondary_reference flag conflicts with primary colorectal scope", organ_scope=scope)
    if not any(observed.values()):
        return _result("unverified", "scope has no explicit organ evidence in available text", organ_scope=scope, site_scope=site)
    return _result("pass", "declared scope is consistent with available text", organ_scope=scope, site_scope=site)


def _duplicate_relation(
    asset: Mapping[str, Any],
    rows_by_id: Mapping[str, Mapping[str, Any]],
    hash_groups: Mapping[str, Sequence[str]],
    page_index: Optional[Mapping[Tuple[str, int], Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    explicit = _explicit_check(asset, "duplicate_relation")
    if explicit is False:
        return _result("fail", "explicit reviewer rejection")
    if explicit is True:
        return _result("pass", "explicit reviewer verification")
    asset_id = str(asset.get("asset_id") or "")
    duplicate_of = asset.get("duplicate_of")
    preferred = asset.get("preferred_asset_id")
    if duplicate_of:
        target = rows_by_id.get(str(duplicate_of))
        if target is None:
            return _result("fail", "duplicate_of points to a missing asset", duplicate_of=duplicate_of)
        if str(duplicate_of) == asset_id:
            return _result("fail", "duplicate_of points to the asset itself")
        if preferred and str(preferred) != str(duplicate_of):
            return _result("fail", "preferred_asset_id disagrees with duplicate_of", duplicate_of=duplicate_of, preferred_asset_id=preferred)
        if (
            target
            and str(target.get("document_id")) == str(asset.get("document_id"))
            and target.get("pdf_page") == asset.get("pdf_page")
            and str(target.get("figure_label")) != str(asset.get("figure_label"))
            and str(target.get("image_path") or "") == str(asset.get("image_path") or "")
        ):
            return _result(
                "fail",
                "same rendered page is being used as a duplicate for distinct figure labels",
                duplicate_of=duplicate_of,
                target_figure_label=target.get("figure_label"),
                asset_figure_label=asset.get("figure_label"),
            )
        return _result("pass", "duplicate relation points to an existing preferred asset", duplicate_of=duplicate_of)
    if preferred and str(preferred) != asset_id:
        return _result("fail", "preferred_asset_id is set without duplicate_of on a non-preferred row", preferred_asset_id=preferred)
    if page_index:
        try:
            page_key = (str(asset.get("document_id")), int(asset.get("pdf_page")))
        except (TypeError, ValueError):
            page_key = None
        page_row = page_index.get(page_key) if page_key else None
        if page_row and (page_row.get("duplicate_page_of") or page_row.get("preferred_page_id")):
            preferred_page_id = page_row.get("preferred_page_id") or page_row.get("duplicate_page_of")
            return _result(
                "warn",
                "page-level cross-version duplicate exists but FigureAsset has no preferred relation",
                preferred_page_id=preferred_page_id,
                document_id=asset.get("document_id"),
                pdf_page=asset.get("pdf_page"),
            )
    image_hash = str(asset.get("image_sha256") or "").strip()
    peers = list(hash_groups.get(image_hash, ())) if image_hash else []
    if len(peers) > 1:
        if preferred and str(preferred) == asset_id:
            annotated = [
                peer for peer in peers
                if peer != asset_id and str((rows_by_id.get(peer) or {}).get("duplicate_of") or "") == asset_id
            ]
            if len(annotated) == len(peers) - 1:
                return _result(
                    "pass",
                    "asset is the preferred root of an exact duplicate group",
                    image_sha256=image_hash,
                    peers=peers,
                )
        peer_rows = [rows_by_id.get(peer) for peer in peers]
        same_page = [
            row for row in peer_rows
            if row
            and str(row.get("document_id")) == str(asset.get("document_id"))
            and row.get("pdf_page") == asset.get("pdf_page")
        ]
        if len(same_page) > 1 and len({str(row.get("figure_label")) for row in same_page}) > 1:
            page_kinds = {
                str((_metadata(row).get("asset_kind") or ""))
                for row in same_page
            }
            shared_paths = len({str(row.get("image_path") or "") for row in same_page}) == 1
            if shared_paths or page_kinds.intersection({"page_or_composite", "rendered_page", "page"}):
                return _result(
                    "pass",
                    "same-page render is intentionally retained as separate figure records",
                    image_sha256=image_hash,
                    peers=peers,
                )
            return _result(
                "fail",
                "one image hash is shared by distinct native figure labels without duplicate annotation",
                image_sha256=image_hash,
                peers=peers,
            )
        return _result("fail", "exact image hash is duplicated without duplicate annotation", image_sha256=image_hash, peers=peers)
    return _result("pass", "no exact duplicate relation is required for this asset")


def _rights_status(asset: Mapping[str, Any], source: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    explicit = _explicit_check(asset, "rights_status")
    if explicit is False:
        return _result("fail", "explicit reviewer rejection")
    if explicit is True:
        return _result("pass", "explicit reviewer verification")
    value = str(asset.get("rights_status") or "unknown").strip()
    if value == "unknown":
        return _result("fail", "rights status is unknown; fail closed for internal research use")
    if value not in {"internal_research", "licensed"}:
        return _result("fail", "invalid rights status", rights_status=value)
    source_status = str((source or {}).get("rights_status") or "unknown")
    boundary = str((source or {}).get("usage_boundary") or "")
    if source_status == "unknown":
        return _result(
            "fail",
            "source manifest does not confirm the asset rights boundary",
            rights_status=value,
            source_rights_status=source_status,
        )
    if value == "internal_research" and boundary and "internal_research" not in boundary:
        return _result("warn", "asset boundary conflicts with source usage boundary", rights_status=value, usage_boundary=boundary)
    return _result("pass", "rights status is explicit and compatible with source metadata", rights_status=value, source_rights_status=source_status)


def audit_asset(
    asset: Mapping[str, Any],
    *,
    sources: Optional[Mapping[str, Mapping[str, Any]]] = None,
    rows_by_id: Optional[Mapping[str, Mapping[str, Any]]] = None,
    hash_groups: Optional[Mapping[str, Sequence[str]]] = None,
    page_index: Optional[Mapping[Tuple[str, int], Mapping[str, Any]]] = None,
    source_root: Optional[Path] = None,
    binding_threshold: float = 0.8,
) -> Dict[str, Any]:
    """Audit one asset and return a serialisable result."""

    source_map = sources or {}
    by_id = rows_by_id or {str(asset.get("asset_id")): asset}
    hashes = hash_groups or {}
    checks = {
        "source_page_figure": _source_page_figure(asset, source_map, source_root),
        "caption_or_panel_binding": _caption_binding(asset, binding_threshold),
        "figure_label/panel_label": _figure_label_panel(asset),
        "bbox": _bbox(asset),
        "magnification": _magnification(asset),
        "organ/site_scope": _organ_scope(asset),
        "duplicate_relation": _duplicate_relation(asset, by_id, hashes, page_index),
        "rights_status": _rights_status(asset, _source_row(asset, source_map)),
    }
    statuses = [str(value["status"]) for value in checks.values()]
    if "fail" in statuses:
        overall = "fail"
    elif any(status in {"warn", "unverified"} for status in statuses):
        overall = "needs_review"
    else:
        overall = "pass"
    issues = [
        {"check": name, "status": value["status"], "reason": value["reason"]}
        for name, value in checks.items()
        if value["status"] != "pass"
    ]
    return {
        "asset_id": str(asset.get("asset_id") or ""),
        "document_id": str(asset.get("document_id") or ""),
        "pdf_page": asset.get("pdf_page"),
        "figure_label": asset.get("figure_label"),
        "panel_label": asset.get("panel_label"),
        "overall_status": overall,
        "checks": checks,
        "issues": issues,
    }


def audit_assets(
    assets: Iterable[Mapping[str, Any]],
    *,
    source_manifest: Optional[Iterable[Mapping[str, Any]]] = None,
    page_index: Optional[Iterable[Mapping[str, Any]]] = None,
    source_root: Optional[Path] = None,
    binding_threshold: float = 0.8,
) -> Dict[str, Any]:
    """Audit a collection and return aggregate counts plus per-asset findings."""

    rows = [dict(row) for row in assets]
    sources = {
        str(row.get("document_id")): row
        for row in (source_manifest or [])
        if row.get("document_id")
    }
    page_map: Dict[Tuple[str, int], Mapping[str, Any]] = {}
    for row in (page_index or []):
        try:
            page_map[(str(row.get("document_id")), int(row.get("pdf_page")))] = row
        except (TypeError, ValueError):
            continue
    rows_by_id: Dict[str, Mapping[str, Any]] = {}
    duplicate_ids: List[str] = []
    for row in rows:
        asset_id = str(row.get("asset_id") or "")
        if asset_id in rows_by_id:
            duplicate_ids.append(asset_id)
        rows_by_id[asset_id] = row
    hash_groups: Dict[str, List[str]] = defaultdict(list)
    for row in rows:
        image_hash = str(row.get("image_sha256") or "").strip()
        if image_hash:
            hash_groups[image_hash].append(str(row.get("asset_id") or ""))
    findings = [
        audit_asset(
            row,
            sources=sources,
            rows_by_id=rows_by_id,
            hash_groups=hash_groups,
            page_index=page_map,
            source_root=source_root,
            binding_threshold=binding_threshold,
        )
        for row in rows
    ]
    check_counts: Dict[str, Dict[str, int]] = {}
    for name in CHECK_NAMES:
        counts = Counter(str(item["checks"][name]["status"]) for item in findings)
        check_counts[name] = {status: int(counts.get(status, 0)) for status in CHECK_STATUSES}
    overall_counts = Counter(str(item["overall_status"]) for item in findings)
    report = {
        "schema_version": "morphology_figure_asset_audit_v1",
        "asset_count": len(rows),
        "source_manifest_count": len(sources),
        "source_root": str(source_root) if source_root else None,
        "binding_threshold": binding_threshold,
        "overall_counts": {key: int(overall_counts.get(key, 0)) for key in ("pass", "needs_review", "fail")},
        "check_counts": check_counts,
        "duplicate_asset_ids": sorted(set(duplicate_ids)),
        "page_duplicate_summary": {
            "annotated_duplicate_pages": sum(1 for row in page_map.values() if row.get("duplicate_page_of")),
            "annotated_duplicate_groups": len({str(row.get("text_duplicate_group")) for row in page_map.values() if row.get("text_duplicate_group")}),
            "preferred_page_documents": sorted({str(row.get("preferred_page_id")).split("_p", 1)[0] for row in page_map.values() if row.get("preferred_page_id")}),
        },
        "findings": findings,
    }
    return report
