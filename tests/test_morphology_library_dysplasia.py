from adenoma_agent.morphology_library.dysplasia import build_dysplasia_records


def test_dysplasia_axis_is_independent_and_non_capable_conflicts():
    records = build_dysplasia_records([
        {"asset_id": "ssl", "document_id": "D", "pdf_page": 1, "normalized_entities": ["H_SSL"], "dysplasia_axis": "high_grade_or_definite", "caption_text": "high-grade dysplasia cribriform glands", "nearby_text": "20x", "magnification": "20x"},
        {"asset_id": "hp", "document_id": "D", "pdf_page": 2, "normalized_entities": ["H_HP"], "dysplasia_axis": "high_grade_or_definite", "caption_text": "high-grade dysplasia", "nearby_text": "20x", "magnification": "20x"},
        {"asset_id": "reactive", "document_id": "D", "pdf_page": 3, "normalized_entities": ["H_INFLAMMATORY"], "dysplasia_axis": "none", "caption_text": "reactive regenerative change", "nearby_text": "", "magnification": "10x"},
    ])
    by_id = {row["asset_id"]: row for row in records}
    assert by_id["ssl"]["dysplasia_state"] == "high_grade_or_definite"
    assert by_id["ssl"]["d_suffix_eligible"] is True
    assert by_id["hp"]["dysplasia_state"] == "conflicting"
    assert by_id["hp"]["d_suffix_eligible"] is False
    assert by_id["reactive"]["hard_negative"] is True
