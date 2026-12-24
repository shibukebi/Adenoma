from adenoma_agent.morphology_library.review_queue import build_review_queue


def test_review_queue_is_deterministic_and_has_explicit_pending_fields():
    cards = [
        {"card_id": "c2", "asset_ids": ["a2"], "hypothesis_ids": ["H_HP"], "dysplasia_axis": "none", "source_refs": ["D2/pdf_page/2/figure/F2"]},
        {"card_id": "c1", "asset_ids": ["a1"], "hypothesis_ids": ["H_SSL"], "dysplasia_axis": "high_grade_or_definite", "source_refs": ["D1/pdf_page/1/figure/F1"]},
    ]
    first = build_review_queue(cards, max_items=2)
    second = build_review_queue(cards, max_items=2)
    assert first == second
    assert first[0]["review_status"] == "pending"
    assert first[0]["expert_annotation"] is None
    assert set(first[0]["review_checks"]) == {"caption_or_panel_binding", "organ_scope", "feature_mapping", "dysplasia_axis", "scale_and_adequacy", "source_page_figure"}
