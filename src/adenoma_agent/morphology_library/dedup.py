"""Exact and lightweight perceptual duplicate detection for FigureAsset rows."""

from __future__ import print_function

import hashlib
import itertools
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


EDITION_PRIORITY = {
    "DIAGNOSTIC_PATHOLOGY_GI_3E": 0,
    "DIAGNOSTIC_PATHOLOGY_GI_2E": 1,
    "WHO_DIGESTIVE_2019": 2,
    "INTESTINAL_PATHOLOGY_ATLAS_2019": 3,
}


def _preferred_key(row: Mapping[str, Any]) -> Tuple[int, str, str]:
    return (EDITION_PRIORITY.get(str(row.get("document_id")), 99), str(row.get("document_id", "")), str(row.get("asset_id", "")))


def _same_rendered_page_conflict(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    """Return whether two rows are labels for different figures on one page image.

    A rendered page is intentionally reused by ``build_page_assets`` for every
    caption parsed from that page.  The bytes (and therefore ``image_sha256``)
    are identical, but the records are different source figures.  Treating the
    whole hash group as an exact duplicate collapses those figures into one
    preferred asset.  Native image objects and panel crops remain eligible for
    ordinary exact de-duplication; this guard only applies to the page-level
    representation (or an explicitly shared image path).
    """
    if str(left.get("document_id")) != str(right.get("document_id")):
        return False
    if left.get("pdf_page") != right.get("pdf_page"):
        return False
    left_kind = str((left.get("metadata") or {}).get("asset_kind") or "")
    right_kind = str((right.get("metadata") or {}).get("asset_kind") or "")
    same_path = bool(left.get("image_path")) and str(left.get("image_path")) == str(right.get("image_path"))
    page_kind = {"page_or_composite", "rendered_page", "page"}
    if not same_path and left_kind not in page_kind and right_kind not in page_kind:
        return False
    figure_differs = str(left.get("figure_label") or "") != str(right.get("figure_label") or "")
    panel_differs = str(left.get("panel_label") or "") != str(right.get("panel_label") or "")
    return figure_differs or panel_differs


def _split_exact_group(result: Sequence[Mapping[str, Any]], indices: Sequence[int]) -> List[List[int]]:
    """Partition a hash group while preserving same-page figure identity."""
    components: List[List[int]] = []
    for index in indices:
        placed = False
        for component in components:
            if all(not _same_rendered_page_conflict(result[index], result[other]) for other in component):
                component.append(index)
                placed = True
                break
        if not placed:
            components.append([index])
    return components


def deduplicate_assets(rows: Iterable[Mapping[str, Any]], *, image_root: Optional[str] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Annotate exact duplicates and return a stable summary.

    No record is removed.  The selected preferred row receives no ``duplicate_of``;
    duplicate rows point to it and all rows retain their original provenance.
    Perceptual hashes are optional and only computed when Pillow can open a local
    ``image_path``; this keeps metadata-only pilots reproducible.
    """
    result = [dict(row) for row in rows]
    groups: Dict[str, List[int]] = {}
    for index, row in enumerate(result):
        image_sha = str(row.get("image_sha256") or "").strip()
        if image_sha:
            groups.setdefault("sha256:" + image_sha, []).append(index)
    duplicate_count = 0
    groups_count = 0
    for _, indices in sorted(groups.items()):
        # Recompute exact-hash relations from current source identity.  This
        # removes stale annotations from an earlier run (for example, a prior
        # implementation that treated every figure on a rendered page as one
        # duplicate group) while leaving page-level relations on rows without
        # an image hash untouched.
        for index in indices:
            result[index].pop("duplicate_of", None)
            result[index].pop("preferred_asset_id", None)
        for component in _split_exact_group(result, indices):
            if len(component) < 2:
                continue
            groups_count += 1
            preferred = min(component, key=lambda index: _preferred_key(result[index]))
            preferred_id = str(result[preferred].get("asset_id"))
            result[preferred]["preferred_asset_id"] = preferred_id
            for index in component:
                if index == preferred:
                    continue
                result[index]["duplicate_of"] = preferred_id
                result[index]["preferred_asset_id"] = preferred_id
                duplicate_count += 1
    perceptual_pairs = 0
    perceptual_groups = 0
    hashes = {}
    try:
        from PIL import Image, ImageOps

        for index, row in enumerate(result):
            image_path = str(row.get("image_path") or "")
            if not image_path:
                continue
            # Caller-provided paths are often relative to the artifact directory;
            # only compute candidates for paths that can be opened directly.
            path = image_path
            if image_root and not os.path.isfile(path):
                path = str(Path(image_root) / image_path)
            try:
                with Image.open(path) as image:
                    gray = ImageOps.grayscale(image).resize((16, 16), Image.BILINEAR)
                    values = list(gray.getdata())
                mean = sum(values) / float(max(1, len(values)))
                bit_string = "".join("1" if value >= mean else "0" for value in values)
                hashes[index] = int(bit_string, 2)
            except Exception:
                continue
        candidate_ids = set()
        for left, right in itertools.combinations(sorted(hashes), 2):
            distance = (hashes[left] ^ hashes[right]).bit_count() if hasattr(int, "bit_count") else bin(hashes[left] ^ hashes[right]).count("1")
            if distance <= 6 and result[left].get("image_sha256") != result[right].get("image_sha256"):
                candidate_ids.add((left, right))
                for index, other in ((left, right), (right, left)):
                    metadata = dict(result[index].get("metadata") or {})
                    values = list(metadata.get("near_duplicate_candidates") or [])
                    values.append(str(result[other].get("asset_id")))
                    metadata["near_duplicate_candidates"] = sorted(set(values))
                    result[index]["metadata"] = metadata
        perceptual_pairs = len(candidate_ids)
        perceptual_groups = len(candidate_ids)
    except ImportError:
        pass
    return result, {
        "exact_groups": groups_count,
        "exact_duplicates": duplicate_count,
        "perceptual_groups": perceptual_groups,
        "perceptual_candidate_pairs": perceptual_pairs,
        "perceptual_status": "candidate_annotation" if hashes else "deferred_without_materialized_images",
    }


def annotate_page_version_duplicates(rows: Iterable[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Annotate exact text-page overlaps without silently merging source records."""
    result = [dict(row) for row in rows]
    # This function is also used to refresh an existing page index.  Clear
    # generated fields first so a changed text hash cannot retain a stale 2e/3e
    # relation from an earlier extraction run.
    for row in result:
        row.pop("text_duplicate_group", None)
        row.pop("preferred_page_id", None)
        row.pop("duplicate_page_of", None)
    groups: Dict[str, List[int]] = {}
    for index, row in enumerate(result):
        digest = str(row.get("text_sha256") or "")
        if digest:
            groups.setdefault(digest, []).append(index)
    cross_version_groups = 0
    duplicate_pages = 0
    for digest, indices in sorted(groups.items()):
        documents = {str(result[index].get("document_id")) for index in indices}
        if len(documents) < 2:
            continue
        cross_version_groups += 1
        preferred = min(indices, key=lambda index: _preferred_key(result[index]))
        preferred_id = "{0}_p{1:04d}".format(result[preferred].get("document_id"), int(result[preferred].get("pdf_page") or 0))
        for index in indices:
            row = result[index]
            row["text_duplicate_group"] = digest
            row["preferred_page_id"] = preferred_id
            if index != preferred:
                row["duplicate_page_of"] = preferred_id
                duplicate_pages += 1
    return result, {"cross_version_text_groups": cross_version_groups, "duplicate_pages": duplicate_pages}
