import json
from pathlib import Path

from scripts.audit_morphology_assets_vlm import build_review_prompt, normalize_review


def test_normalize_review_restricts_decision_values_and_confidence():
    result = normalize_review(
        {
            "is_pathology_image": "garbage",
            "pathology_image_confidence": 4,
            "caption_binding": "bad",
            "caption_binding_confidence": -1,
            "reasons": "text-only page",
        }
    )
    assert result["is_pathology_image"] == "uncertain"
    assert result["caption_binding"] == "uncertain"
    assert result["pathology_image_confidence"] == 1.0
    assert result["caption_binding_confidence"] == 0.0
    assert result["reasons"] == ["text-only page"]


def test_review_prompt_does_not_send_nearby_page_text_as_caption():
    prompt = build_review_prompt(
        {
            "caption_text": "Sessile serrated lesion, H&E.",
            "nearby_text": "REFERENCE LIST AND CHAPTER TEXT SHOULD NOT BE USED",
            "figure_label": "Fig. 2",
            "metadata": {"asset_kind": "native_image_object"},
        }
    )
    assert "Sessile serrated lesion" in prompt
    assert "REFERENCE LIST" not in prompt

