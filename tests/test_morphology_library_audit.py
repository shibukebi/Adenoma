from adenoma_agent.morphology_library.audit import audit_asset, audit_assets


def _asset(**overrides):
    row = {
        "asset_id": "a",
        "document_id": "D",
        "pdf_page": 1,
        "printed_page": 1,
        "chapter": "Colon polyps",
        "figure_label": "Fig. 1",
        "panel_label": "A",
        "image_path": "a.png",
        "image_sha256": "hash-a",
        "source_bbox": [10, 10, 100, 100],
        "caption_bbox": [10, 110, 100, 130],
        "caption_binding_score": 0.95,
        "caption_binding_method": "figure_label_and_spatial_caption",
        "magnification": "20x",
        "caption_text": "Fig. 1A. Colon polyp, H&E, 20x.",
        "nearby_text": "Colon rectum",
        "organ_scope": "colorectal",
        "site_scope": "colon/rectum",
        "rights_status": "internal_research",
        "metadata": {"asset_kind": "native_image_object", "panel_label_source": "caption"},
    }
    row.update(overrides)
    return row


def test_unknown_rights_and_deferred_scale_are_blocking_findings():
    row = _asset(rights_status="unknown", magnification="unknown", source_bbox=None, caption_bbox=None)
    result = audit_asset(row, sources={"D": {"document_id": "D", "page_count": 2}})
    assert result["overall_status"] == "fail"
    assert result["checks"]["rights_status"]["status"] == "fail"
    assert result["checks"]["magnification"]["status"] == "unverified"
    assert result["checks"]["bbox"]["status"] == "unverified"


def test_same_rendered_page_cannot_be_used_as_two_distinct_figure_duplicates():
    first = _asset(asset_id="a", figure_label="Fig. 1", image_path="page.jpg")
    second = _asset(asset_id="b", figure_label="Fig. 2", image_path="page.jpg", duplicate_of="a", preferred_asset_id="a")
    report = audit_assets([first, second], source_manifest=[{"document_id": "D", "page_count": 2}])
    findings = {item["asset_id"]: item for item in report["findings"]}
    assert findings["b"]["checks"]["duplicate_relation"]["status"] == "fail"


def test_explicit_review_can_promote_source_dependent_checks():
    row = _asset(
        metadata={
            "asset_kind": "native_image_object",
            "panel_label_source": "expert",
            "audit_verified": {
                "source_page_figure": True,
                "caption_or_panel_binding": True,
                "figure_label/panel_label": True,
                "bbox": True,
                "magnification": True,
                "organ/site_scope": True,
                "duplicate_relation": True,
                "rights_status": True,
            },
        }
    )
    result = audit_asset(row, sources={"D": {"document_id": "D", "page_count": 2}})
    assert result["overall_status"] == "pass"
    assert all(value["status"] == "pass" for value in result["checks"].values())

