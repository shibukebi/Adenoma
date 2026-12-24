from adenoma_agent.morphology_library.dedup import annotate_page_version_duplicates, deduplicate_assets


def test_exact_dedup_keeps_preferred_edition_and_preserves_rows():
    rows = [
        {"asset_id": "old", "document_id": "DIAGNOSTIC_PATHOLOGY_GI_2E", "image_sha256": "abc"},
        {"asset_id": "new", "document_id": "DIAGNOSTIC_PATHOLOGY_GI_3E", "image_sha256": "abc"},
    ]
    result, summary = deduplicate_assets(rows)
    assert len(result) == 2
    assert result[0]["duplicate_of"] == "new"
    assert result[0]["preferred_asset_id"] == "new"
    assert result[1]["preferred_asset_id"] == "new"
    assert summary["exact_duplicates"] == 1


def test_page_version_overlap_keeps_sources_and_prefers_3e():
    rows, summary = annotate_page_version_duplicates([
        {"document_id": "DIAGNOSTIC_PATHOLOGY_GI_2E", "pdf_page": 10, "text_sha256": "same"},
        {"document_id": "DIAGNOSTIC_PATHOLOGY_GI_3E", "pdf_page": 11, "text_sha256": "same"},
    ])
    assert summary["cross_version_text_groups"] == 1
    assert rows[0]["duplicate_page_of"].startswith("DIAGNOSTIC_PATHOLOGY_GI_3E")


def test_page_version_annotation_refresh_clears_stale_relations():
    rows, summary = annotate_page_version_duplicates([
        {
            "document_id": "DIAGNOSTIC_PATHOLOGY_GI_2E",
            "pdf_page": 10,
            "text_sha256": "changed",
            "preferred_page_id": "DIAGNOSTIC_PATHOLOGY_GI_3E_p0011",
            "duplicate_page_of": "DIAGNOSTIC_PATHOLOGY_GI_3E_p0011",
            "text_duplicate_group": "old",
        },
        {
            "document_id": "DIAGNOSTIC_PATHOLOGY_GI_3E",
            "pdf_page": 11,
            "text_sha256": "different",
            "preferred_page_id": "DIAGNOSTIC_PATHOLOGY_GI_3E_p0011",
            "text_duplicate_group": "old",
        },
    ])
    assert summary["cross_version_text_groups"] == 0
    assert all("preferred_page_id" not in row for row in rows)
    assert all("duplicate_page_of" not in row for row in rows)


def test_same_rendered_page_different_figures_are_not_exact_duplicates():
    rows, summary = deduplicate_assets([
        {
            "asset_id": "fig-a",
            "document_id": "ATLAS",
            "pdf_page": 13,
            "figure_label": "Fig. 1.1",
            "image_path": "page_renders/ATLAS_p0013.jpg",
            "image_sha256": "same-page",
            "metadata": {"asset_kind": "page_or_composite"},
        },
        {
            "asset_id": "fig-b",
            "document_id": "ATLAS",
            "pdf_page": 13,
            "figure_label": "Fig. 1.2",
            "image_path": "page_renders/ATLAS_p0013.jpg",
            "image_sha256": "same-page",
            "metadata": {"asset_kind": "page_or_composite"},
        },
    ])
    assert summary["exact_duplicates"] == 0
    assert all("duplicate_of" not in row for row in rows)


def test_stale_page_duplicate_annotations_are_removed_when_hash_group_is_recomputed():
    rows, _ = deduplicate_assets([
        {
            "asset_id": "fig-a",
            "document_id": "ATLAS",
            "pdf_page": 13,
            "figure_label": "Fig. 1.1",
            "image_path": "page_renders/ATLAS_p0013.jpg",
            "image_sha256": "same-page",
            "duplicate_of": "fig-b",
            "preferred_asset_id": "fig-b",
            "metadata": {"asset_kind": "page_or_composite"},
        },
        {
            "asset_id": "fig-b",
            "document_id": "ATLAS",
            "pdf_page": 13,
            "figure_label": "Fig. 1.2",
            "image_path": "page_renders/ATLAS_p0013.jpg",
            "image_sha256": "same-page",
            "metadata": {"asset_kind": "page_or_composite"},
        },
    ])
    assert all("duplicate_of" not in row and "preferred_asset_id" not in row for row in rows)
