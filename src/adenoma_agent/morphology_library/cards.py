"""Prototype-card loading, validation and bank construction.

Cards are machine drafts until ``expert_verified`` is explicitly set.  Keeping
this policy in one module prevents a retrieval caller from accidentally treating
a source caption as case-level evidence.
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .schemas import DYSPLASIA_FEATURES, MORPHOLOGY_FEATURES, PrototypeCard, canonical_feature_id


def validate_prototype_card(card: Any) -> PrototypeCard:
    return card if isinstance(card, PrototypeCard) else PrototypeCard.from_dict(card)


def load_prototype_cards(path: Path) -> List[PrototypeCard]:
    cards = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cards.append(validate_prototype_card(json.loads(line)))
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError("invalid prototype card at {}:{}".format(path, line_number)) from exc
    return cards


def write_prototype_cards(path: Path, cards: Iterable[Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = [validate_prototype_card(card).to_dict() for card in cards]
    target.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    return target


def build_prototype_bank(cards: Iterable[Any], *, include_unverified: bool = True) -> Dict[str, Dict[str, List[PrototypeCard]]]:
    bank = defaultdict(lambda: defaultdict(list))
    for feature_id in list(sum((list(v) for v in MORPHOLOGY_FEATURES.values()), [])) + list(DYSPLASIA_FEATURES):
        for polarity in ("canonical", "positive", "hard-negative"):
            bank[feature_id][polarity] = []
    for value in cards:
        card = validate_prototype_card(value)
        if not include_unverified and not card.expert_verified:
            continue
        bank[card.feature_id][card.polarity].append(card)
    result = {}
    for feature_id in sorted(bank):
        result[feature_id] = {}
        for polarity in sorted(bank[feature_id]):
            result[feature_id][polarity] = sorted(bank[feature_id][polarity], key=lambda c: c.prototype_id)
    return result


def cards_for_feature(cards: Iterable[Any], feature_id: str, *, polarity: Optional[str] = None, include_unverified: bool = True) -> List[PrototypeCard]:
    canonical = canonical_feature_id(feature_id)
    result = []
    for value in cards:
        card = validate_prototype_card(value)
        if card.feature_id != canonical or (polarity and card.polarity not in (polarity, "hard-negative" if polarity == "hard_negative" else polarity)):
            continue
        if not include_unverified and not card.expert_verified:
            continue
        result.append(card)
    return sorted(result, key=lambda c: c.prototype_id)


def prototype_cards_from_assets(assets: Iterable[Mapping[str, Any]], *, default_polarity: str = "positive") -> List[PrototypeCard]:
    """Create conservative draft cards from FigureAsset-like rows.

    This helper intentionally creates one card per feature and preserves source
    terms.  It does not mark the cards as expert verified.
    """
    result = []
    for asset in assets:
        asset_id = str(asset.get("asset_id") or asset.get("prototype_id") or "")
        features = list(asset.get("feature_ids") or asset.get("dysplasia_feature_ids") or asset.get("normalized_entities") or ())
        hypotheses = tuple(str(value) for value in (asset.get("hypothesis_ids") or asset.get("normalized_entities") or ()) if str(value).startswith("H_"))
        if not features:
            features = list(hypotheses)
        if features and all(str(value).startswith("H_") for value in features):
            inferred = []
            for hypothesis in features:
                inferred.extend(MORPHOLOGY_FEATURES.get(str(hypothesis), ()))
            features = inferred
        for index, feature in enumerate(features):
            feature_id = canonical_feature_id(feature)
            axis = "dysplasia" if feature_id in DYSPLASIA_FEATURES or str(asset.get("task_axis")) == "dysplasia" else "morphology"
            if axis == "morphology" and feature_id not in set(sum((list(v) for v in MORPHOLOGY_FEATURES.values()), [])):
                continue
            if axis == "dysplasia" and feature_id not in DYSPLASIA_FEATURES:
                continue
            hypotheses_for_negative = tuple(str(value) for value in (asset.get("hypothesis_ids") or asset.get("normalized_entities") or ()) if str(value).startswith("H_"))
            hard_negative = bool(asset.get("hard_negative")) or str(asset.get("dysplasia_axis") or "") in ("low_grade", "indefinite", "conflicting") or str(asset.get("dysplasia_state") or "") in ("reactive_or_artifact", "not_evaluable")
            polarity = "hard-negative" if hard_negative else str(asset.get("polarity") or default_polarity)
            result.append(PrototypeCard(
                prototype_id="{}::{}".format(asset_id, index), feature_id=feature_id,
                axis=axis, polarity=polarity,
                organ_scope=str(asset.get("organ_scope") or "unknown"), site_scope=str(asset.get("site_scope") or ""),
                scale=asset.get("scale") or asset.get("magnification") or "unknown",
                stain=tuple(asset.get("stain") or ()), image_path=str(asset.get("image_path") or ""),
                image_sha256=str(asset.get("image_sha256") or ""), caption_text=str(asset.get("caption_text") or ""),
                source_book=str(asset.get("source_book") or asset.get("document_id") or ""), edition=str(asset.get("edition") or ""),
                pdf_page=asset.get("pdf_page"), printed_page=asset.get("printed_page"), figure_id=str(asset.get("figure_label") or ""),
                quality_score=float(asset.get("quality_score") or 0.0), expert_verified=bool(asset.get("expert_verified", False)),
                hard_negative_for=tuple(asset.get("hard_negative_for") or hypotheses_for_negative or (feature_id,)), source_terms=tuple(asset.get("source_terms") or ()),
                hypothesis_pair=hypotheses, metadata={"asset_id": asset_id, "dysplasia_axis": asset.get("dysplasia_axis", "none")},
                reference_index=str(asset.get("reference_index") or ("secondary" if asset.get("secondary_reference") else "primary")),
            ))
    return result


__all__ = ["PrototypeCard", "validate_prototype_card", "load_prototype_cards", "write_prototype_cards", "build_prototype_bank", "cards_for_feature", "prototype_cards_from_assets"]
