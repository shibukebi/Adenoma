"""Deterministic feature/pairwise/MMR reranking for morphology references."""

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .schemas import DYSPLASIA_FEATURES, MORPHOLOGY_FEATURES, canonical_feature_id, canonical_feature_ids, is_primary_scope


def scale_value(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"(\d+(?:\.\d+)?)\s*[x×]", str(value), flags=re.I)
    return float(match.group(1)) if match else None


def _payload(row: Mapping[str, Any]) -> Mapping[str, Any]:
    value = row.get("payload")
    return value if isinstance(value, Mapping) else row


def matched_features(row: Mapping[str, Any], feature_ids: Sequence[str]) -> Tuple[str, ...]:
    payload = _payload(row)
    available = set(canonical_feature_ids(tuple(payload.get("feature_ids") or ()) + tuple(payload.get("normalized_entities") or ()) + tuple(payload.get("dysplasia_feature_ids") or ())))
    requested = canonical_feature_ids(feature_ids)
    return tuple(feature for feature in requested if feature in available)


def hard_filter(row: Mapping[str, Any], query: Any, *, include_secondary: bool = False, allow_unverified: bool = False) -> bool:
    payload = _payload(row)
    organ_scope = getattr(query, "organ_scope", "") or (query.get("organ_scope") if isinstance(query, Mapping) else "") or ""
    actual_scope = str(row.get("organ_scope") or payload.get("organ_scope") or "")
    if organ_scope and ((isinstance(organ_scope, (list, tuple, set)) and actual_scope not in organ_scope) or (not isinstance(organ_scope, (list, tuple, set)) and actual_scope != str(organ_scope))):
        return False
    task_axis = str(getattr(query, "task_axis", "") or (query.get("task_axis") if isinstance(query, Mapping) else "") or "")
    if task_axis and str(row.get("task_axis") or payload.get("task_axis") or "") != task_axis:
        return False
    dysplasia_axis = getattr(query, "dysplasia_axis", None) or (query.get("dysplasia_axis") if isinstance(query, Mapping) else None)
    if dysplasia_axis and str(row.get("dysplasia_axis") or payload.get("dysplasia_axis") or "none") != str(dysplasia_axis):
        return False
    if not include_secondary and bool(payload.get("secondary_reference")):
        return False
    if not allow_unverified and str(payload.get("quality_status") or "pending") == "rejected":
        return False
    if str(payload.get("rights_status") or "unknown") not in ("internal_research", "licensed", "unknown"):
        return False
    scales = tuple(getattr(query, "allowed_scales", ()) or (query.get("allowed_scales", ()) if isinstance(query, Mapping) else ()))
    if scales:
        actual = scale_value(payload.get("magnification") or payload.get("scale"))
        allowed = [scale_value(item) for item in scales]
        if actual is None or not any(value is not None and abs(actual - value) <= 0.01 for value in allowed):
            return False
    return True


def feature_score(row: Mapping[str, Any], feature_ids: Sequence[str], feature_strength: Optional[Mapping[str, float]] = None) -> float:
    requested = canonical_feature_ids(feature_ids)
    if not requested:
        return 0.0
    strengths = feature_strength or {}
    total = sum(float(strengths.get(feature, 1.0)) for feature in requested)
    if total <= 0:
        return 0.0
    matched = set(matched_features(row, requested))
    return sum(float(strengths.get(feature, 1.0)) for feature in matched) / total


def pairwise_relevance(feature_id: str, hypothesis_pair: Any, effects: Optional[Any] = None, hypothesis_b: Optional[str] = None) -> float:
    # Accept both ``(feature, (H1, H2))`` and the convenient
    # ``(feature, H1, H2)`` form used by small callers/tests.
    if isinstance(hypothesis_pair, str):
        if hypothesis_b is not None:
            pair = (hypothesis_pair, str(hypothesis_b))
        else:
            pair = (hypothesis_pair, str(effects or ""))
            effects = None
    else:
        pair = tuple(str(value) for value in (hypothesis_pair or ()) if str(value))
    if len(pair) < 2:
        return 0.0
    feature_id = canonical_feature_id(feature_id)
    if effects and feature_id in effects:
        value = effects[feature_id]
        if isinstance(value, Mapping):
            return abs(float(value.get(pair[0], 0.0)) - float(value.get(pair[1], 0.0)))
    if effects and isinstance(effects, Mapping) and pair[0] in effects and pair[1] in effects:
        first, second = effects.get(pair[0]), effects.get(pair[1])
        if isinstance(first, Mapping) and isinstance(second, Mapping):
            return abs(float(first.get(feature_id, 0.0)) - float(second.get(feature_id, 0.0)))
    owners = [hypothesis for hypothesis, features in MORPHOLOGY_FEATURES.items() if feature_id in features]
    if not owners:
        return 0.0
    return 1.0 if ((pair[0] in owners) != (pair[1] in owners)) else 0.0


def pairwise_bonus(row: Mapping[str, Any], hypothesis_pair: Sequence[str], feature_ids: Sequence[str], effects: Optional[Mapping[str, Any]] = None) -> float:
    features = matched_features(row, feature_ids)
    if not features:
        return 0.0
    values = [pairwise_relevance(feature, hypothesis_pair, effects) for feature in features]
    return sum(values) / float(len(values)) if values else 0.0


def scale_match(row: Mapping[str, Any], allowed_scales: Sequence[Any]) -> float:
    if not allowed_scales:
        return 1.0
    actual = scale_value(_payload(row).get("magnification") or _payload(row).get("scale"))
    if actual is None:
        return 0.0
    allowed = [scale_value(value) for value in allowed_scales]
    return 1.0 if any(value is not None and abs(actual - value) <= 0.01 for value in allowed) else 0.0


def source_quality(row: Mapping[str, Any]) -> float:
    payload = _payload(row)
    score = float(payload.get("quality_score") or (1.0 if payload.get("quality_status") == "verified" else 0.5))
    if payload.get("expert_verified"):
        score += 0.25
    if payload.get("rights_status") == "licensed":
        score += 0.05
    return min(1.0, max(0.0, score))


def score_candidate(row: Mapping[str, Any], query: Any, *, text_score: float = 0.0, image_score: float = 0.0, feature_strength: Optional[Mapping[str, float]] = None, effects: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    feature_ids = tuple(getattr(query, "feature_ids", ()) or (query.get("feature_ids", ()) if isinstance(query, Mapping) else ()))
    hypothesis_pair = tuple(getattr(query, "hypothesis_pair", ()) or (query.get("hypothesis_pair", ()) if isinstance(query, Mapping) else ()))
    allowed_scales = tuple(getattr(query, "allowed_scales", ()) or (query.get("allowed_scales", ()) if isinstance(query, Mapping) else ()))
    fscore = feature_score(row, feature_ids, feature_strength)
    smatch = scale_match(row, allowed_scales)
    quality = source_quality(row)
    base = 0.30 * float(text_score) + 0.30 * float(image_score) + 0.25 * fscore + 0.10 * smatch + 0.05 * quality
    polarity = str(_payload(row).get("polarity") or "").casefold().replace("_", "-")
    polarity_penalty = 0.10 if polarity in ("hard-negative", "negative") else 0.0
    result = dict(row)
    result.update({"text_score": round(float(text_score), 6), "image_score": round(float(image_score), 6), "feature_score": round(fscore, 6), "scale_match": round(smatch, 6), "source_quality": round(quality, 6), "pairwise_bonus": round(pairwise_bonus(row, hypothesis_pair, feature_ids, effects), 6), "polarity_penalty": polarity_penalty})
    result["base_score"] = round(base, 6)
    result["score"] = round(base + 0.10 * result["pairwise_bonus"] - polarity_penalty, 6)
    result["matched_features"] = list(matched_features(row, feature_ids))
    return result


def calculate_base_score(row: Mapping[str, Any], query: Any, *, text_score: float = 0.0, image_score: float = 0.0, feature_strength: Optional[Mapping[str, float]] = None) -> float:
    return float(score_candidate(row, query, text_score=text_score, image_score=image_score, feature_strength=feature_strength).get("base_score", 0.0))


def _redundancy(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    lp, rp = _payload(left), _payload(right)
    if str(lp.get("image_sha256") or "") and str(lp.get("image_sha256")) == str(rp.get("image_sha256") or ""):
        return 1.0
    if str(left.get("document_id") or lp.get("document_id")) == str(right.get("document_id") or rp.get("document_id")) and str(lp.get("pdf_page")) == str(rp.get("pdf_page")):
        return 0.75
    lf = set(matched_features(left, tuple(lp.get("feature_ids") or lp.get("normalized_entities") or ())))
    rf = set(matched_features(right, tuple(rp.get("feature_ids") or rp.get("normalized_entities") or ())))
    return len(lf & rf) / float(max(1, len(lf | rf)))


def mmr_rerank(rows: Sequence[Mapping[str, Any]], *, limit: int = 10, lambda_mult: float = 0.85, lambda_: Optional[float] = None) -> List[Dict[str, Any]]:
    if lambda_ is not None:
        lambda_mult = float(lambda_)
    remaining = [dict(row) for row in rows]
    selected: List[Dict[str, Any]] = []
    while remaining and len(selected) < int(limit):
        def utility(row):
            redundancy = max((_redundancy(row, other) for other in selected), default=0.0)
            if redundancy >= 1.0:
                return -1e9
            return float(row.get("score", 0.0)) * float(lambda_mult) - (1.0 - float(lambda_mult)) * redundancy
        best = max(remaining, key=utility)
        if utility(best) <= -1e8:
            break
        remaining.remove(best)
        best["mmr_score"] = round(float(best.get("score", 0.0)) * float(lambda_mult) - (1.0 - float(lambda_mult)) * max((_redundancy(best, other) for other in selected), default=0.0), 6)
        selected.append(best)
    return selected


def rerank_candidates(rows: Sequence[Mapping[str, Any]], query: Any, *, limit: int = 10, feature_strength: Optional[Mapping[str, float]] = None, effects: Optional[Mapping[str, Any]] = None, text_key: str = "text_score", image_key: str = "image_score") -> List[Dict[str, Any]]:
    scored = []
    for row in rows:
        scored.append(score_candidate(row, query, text_score=float(row.get(text_key, row.get("score", 0.0)) or 0.0), image_score=float(row.get(image_key, 0.0) or 0.0), feature_strength=feature_strength, effects=effects))
    scored.sort(key=lambda row: (-float(row.get("score", 0.0)), str(row.get("document_id", "")), str(row.get("record_id", ""))))
    return mmr_rerank(scored, limit=limit)


__all__ = ["hard_filter", "matched_features", "feature_score", "pairwise_relevance", "score_candidate", "calculate_base_score", "rerank_candidates", "mmr_rerank", "scale_value"]
