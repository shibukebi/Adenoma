"""Deterministic expert-review queue generation for machine-draft cards."""

import hashlib
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping


def build_review_queue(cards: Iterable[Mapping[str, Any]], *, max_items: int = 200) -> List[Dict[str, Any]]:
    rows = [dict(card) for card in cards]
    buckets = defaultdict(list)
    for card in rows:
        hypotheses = tuple(sorted(str(value) for value in card.get("hypothesis_ids", ())))
        axis = str(card.get("dysplasia_axis", "none"))
        source = str((card.get("source_refs") or ["unknown"])[0]).split("/", 1)[0]
        buckets[(hypotheses, axis, source)].append(card)
    selected = []
    # Round-robin across hypothesis/dysplasia/source strata prevents the queue from
    # being dominated by one long DP3 chapter.
    keys = sorted(buckets)
    cursor = 0
    while keys and len(selected) < int(max_items):
        key = keys[cursor % len(keys)]
        bucket = buckets[key]
        card = bucket.pop(0)
        selected.append(card)
        if not bucket:
            keys.remove(key)
            cursor = 0
        else:
            cursor += 1
    selected.sort(key=lambda card: str(card.get("card_id", "")))
    queue = []
    for card in selected:
        card_id = str(card.get("card_id"))
        queue.append({
            "review_id": "MORPH_REVIEW_" + hashlib.sha1(card_id.encode("utf-8")).hexdigest()[:16],
            "card_id": card_id,
            "asset_ids": list(card.get("asset_ids", ())),
            "source_refs": list(card.get("source_refs", ())),
            "machine_draft": {
                "hypothesis_ids": list(card.get("hypothesis_ids", ())),
                "feature_ids": list(card.get("feature_ids", ())),
                "dysplasia_axis": card.get("dysplasia_axis", "none"),
                "morphology_summary": card.get("morphology_summary", ""),
            },
            "review_status": "pending",
            "reviewer_id": None,
            "expert_annotation": None,
            "review_checks": {
                "caption_or_panel_binding": None,
                "organ_scope": None,
                "feature_mapping": None,
                "dysplasia_axis": None,
                "scale_and_adequacy": None,
                "source_page_figure": None,
            },
            "notes": [],
        })
    return queue

