"""Independent dysplasia-axis normalization for morphology cards."""

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .models import DYSPLASIA_FEATURE_REGISTRY, D_SUFFIX_MAP


D_CAPABLE = {"H_SSL", "H_TSA", "H_TA", "H_TVA"}


def d_suffix_for(hypothesis_id: str, dysplasia_state: str, *, primary_scale: Optional[float] = 20.0, reviewer_confirmed: bool = False) -> Optional[str]:
    """Return a D-suffix only after the independent reviewer gate."""
    hypothesis_id = str(hypothesis_id)
    if hypothesis_id not in D_SUFFIX_MAP or str(dysplasia_state) != "high_grade_or_definite":
        return None
    if primary_scale is None or float(primary_scale) != 20.0 or not reviewer_confirmed:
        return None
    return D_SUFFIX_MAP[hypothesis_id]


def morphology_dysplasia_conflict(hypothesis_ids: Iterable[str], dysplasia_state: str) -> bool:
    return str(dysplasia_state) == "high_grade_or_definite" and any(str(value) not in D_CAPABLE for value in hypothesis_ids)


def infer_dysplasia_features(asset: Mapping[str, Any]) -> List[str]:
    """Map neutral text to the independent dysplasia feature vocabulary.

    This is a retrieval/indexing hint only; it is never a reviewer conclusion.
    """
    text = " ".join(str(asset.get(key) or "") for key in ("caption_text", "nearby_text", "morphology_summary")).casefold()
    patterns = {
        "high_grade_focus": ("high grade focus", "high-grade focus", "hotspot"),
        "high_grade_or_definite_dysplasia": ("high grade dysplasia", "high-grade dysplasia", "definite dysplasia"),
        "cribriform_or_back_to_back_glands": ("cribriform", "back-to-back", "back to back"),
        "glandular_budding": ("glandular budding", "budding glands"),
        "luminal_papillary_tufting": ("papillary tuft", "luminal tuft"),
        "loss_of_polarity": ("loss of polarity", "polarization loss"),
        "marked_nuclear_atypia": ("marked nuclear atypia", "severe nuclear atypia"),
        "brisk_mitotic_activity": ("brisk mitotic", "increased mitotic", "frequent mitotic"),
    }
    return [feature for feature in DYSPLASIA_FEATURE_REGISTRY if any(term in text for term in patterns[feature])]


def infer_review_state(asset: Mapping[str, Any]) -> str:
    text = " ".join(str(asset.get(key) or "") for key in ("caption_text", "nearby_text")).casefold()
    if re.search(r"not evaluable|unassessable|poor orientation|limited material|insufficient", text):
        return "not_evaluable"
    if re.search(r"reactive|regenerative|ulcer|erosion|crush|cauter|artifact|repair", text):
        return "reactive_or_artifact"
    axis = str(asset.get("dysplasia_axis") or "none")
    if axis == "high_grade_or_definite":
        return "high_grade_or_definite"
    if axis == "low_grade":
        return "low_grade"
    if axis == "indefinite":
        return "indefinite"
    return "none"


def _scale(asset: Mapping[str, Any]) -> float:
    match = re.search(r"(\d+(?:\.\d+)?)\s*[x×]", " ".join(str(asset.get(key) or "") for key in ("magnification", "caption_text", "nearby_text")), flags=re.I)
    return float(match.group(1)) if match else 0.0


def build_dysplasia_records(assets: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    by_document = {}
    for asset in assets:
        by_document.setdefault(str(asset.get("document_id")), []).append(asset)
    records = []
    for asset in assets:
        state = infer_review_state(asset)
        scale = _scale(asset)
        hypotheses = [str(value) for value in asset.get("normalized_entities", ()) if str(value).startswith("H_")]
        conflict = state == "high_grade_or_definite" and any(value not in D_CAPABLE for value in hypotheses)
        if conflict:
            state = "conflicting"
        parent = []
        if scale >= 20.0:
            same_doc = by_document.get(str(asset.get("document_id")), ())
            page = int(asset.get("pdf_page") or 0)
            candidates = [item for item in same_doc if item.get("asset_id") != asset.get("asset_id") and int(item.get("pdf_page") or 0) == page and 8.0 <= _scale(item) <= 12.0]
            parent = [str(item.get("asset_id")) for item in candidates[:3]]
        features = list(asset.get("dysplasia_feature_ids") or infer_dysplasia_features(asset))
        is_primary = scale >= 20.0
        is_parent = 8.0 <= scale <= 12.0
        suffix_eligible = state == "high_grade_or_definite" and bool(hypotheses) and all(value in D_CAPABLE for value in hypotheses) and is_primary
        records.append({
            "record_id": "DYS_" + str(asset.get("asset_id")),
            "asset_id": str(asset.get("asset_id")),
            "document_id": str(asset.get("document_id")),
            "pdf_page": asset.get("pdf_page"),
            "printed_page": asset.get("printed_page"),
            "hypothesis_ids": hypotheses,
            "dysplasia_state": state,
            "dysplasia_axis": "conflicting" if conflict else str(asset.get("dysplasia_axis") or "none"),
            "dysplasia_feature_ids": features,
            "primary_scale": scale if is_primary else None,
            "parent_context_scale": scale if is_parent else None,
            "parent_context_asset_ids": parent,
            "primary_roi": bool(is_primary),
            "parent_context": bool(is_parent),
            "d_suffix_eligible": suffix_eligible,
            "d_suffix_supported": False,
            "d_suffix_candidates": [D_SUFFIX_MAP[value] for value in hypotheses if value in D_SUFFIX_MAP] if suffix_eligible else [],
            "hard_negative": state in ("reactive_or_artifact", "not_evaluable"),
            "annotation_status": "machine_draft",
            "limitations": ["Requires DysplasiaReviewer confirmation", "Machine keyword/scale inference only"],
        })
    return records
