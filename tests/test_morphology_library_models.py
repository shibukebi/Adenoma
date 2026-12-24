from adenoma_agent.morphology_library import (
    DEFAULT_TERMINOLOGY,
    FigureAsset,
    MorphologyEvidenceCard,
    SourceDocument,
)


def test_source_document_round_trip():
    doc = SourceDocument("WHO_DIGESTIVE_2019", "Digestive System Tumours", "5th", 2019,
                         "IARC/WHO", "/books/who.pdf", "abc", 537)
    assert SourceDocument.from_dict(doc.to_dict()) == doc


def test_figure_asset_keeps_source_terms_and_serializes_bbox():
    asset = FigureAsset(
        asset_id="A1", document_id="D1", pdf_page=184, printed_page=163,
        chapter="Tumours of the colon and rectum", figure_label="Fig. 6.04",
        panel_label="B", image_path="a.png", image_sha256="def",
        source_bbox=(0, 1, 2, 3), source_terms=["SSA/P"],
        normalized_entities=["H_SSL", "basal_crypt_dilation"],
    )
    payload = asset.to_dict()
    assert payload["source_bbox"] == [0, 1, 2, 3]
    assert payload["source_terms"] == ["SSA/P"]
    assert FigureAsset.from_dict(payload) == asset


def test_dysplasia_features_require_axis():
    try:
        MorphologyEvidenceCard("C1", ["A1"], ["H_SSL"], [], "colorectal", "morphology",
                               dysplasia_feature_ids=["loss_of_polarity"])
    except ValueError as exc:
        assert "dysplasia" in str(exc)
    else:
        raise AssertionError("expected validation error")


def test_default_terminology_maps_aliases_without_losing_unknown_terms():
    assert DEFAULT_TERMINOLOGY.normalize("sessile serrated adenoma") == "H_SSL"
    assert DEFAULT_TERMINOLOGY.normalize("crypt-base dilation") == "basal_crypt_dilation"
    assert DEFAULT_TERMINOLOGY.map_terms(["SSA/P", "sessile serrated lesion", "rare term"]) == ["H_SSL", "rare term"]
    assert DEFAULT_TERMINOLOGY.normalize("unpublished phrase") == "unpublished phrase"


def test_query_expansion_includes_source_wordings():
    expanded = DEFAULT_TERMINOLOGY.expand("basal crypt dilation in SSL")
    assert "basal crypt dilation" in expanded
    assert "crypt-base dilation" in expanded
    assert "sessile serrated lesion" in expanded
