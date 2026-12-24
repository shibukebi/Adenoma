import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from adenoma_agent.morphology_library.extract import (
    _bind_caption_and_label,
    _figure_label_from_text,
    _figure_labels,
    _magnification,
    _xml_text_nodes,
    detect_composite_panel_slices,
    split_composite_image,
    _scope_from_text,
    build_page_assets,
    cards_from_assets,
)
from adenoma_agent.morphology_library.models import FigureAsset


class MorphologyNativeAssetTest(unittest.TestCase):
    def test_hierarchical_numeric_figure_labels_are_preserved(self):
        labels = _figure_labels("Figure 4.39.1 Proliferative epithelium in sessile serrated adenoma.")
        self.assertEqual(labels[0][0], "Figure 4.39.1")
        self.assertIsNone(labels[0][1])
        self.assertEqual(_figure_label_from_text("Figure 4.39.11 Traditional serrated adenoma."), ("Figure 4.39.11", None))

    def test_magnification_ignores_ratios_dimensions_and_chapter_headings(self):
        self.assertEqual(_magnification("H&E, 20x."), "20x")
        self.assertEqual(_magnification("Original magnification: 40×."), "40x")
        self.assertEqual(_magnification("The image was taken at 5x power."), "5x")
        self.assertEqual(_magnification("4 x 3 mm in size"), "unknown")
        self.assertEqual(_magnification("3-5x increased CRC risk"), "unknown")
        self.assertEqual(_magnification("Relative risk 10-80x"), "unknown")
        self.assertEqual(_magnification("2.3 Xanthoma vs. signet-ring cell carcinoma"), "unknown")
        self.assertEqual(_magnification("200 × [or 0.785 mm2] field"), "unknown")

    def test_scope_keeps_explicit_colorectal_and_marks_secondary_sites(self):
        self.assertEqual(
            _scope_from_text("Colon polyps\n" + ("context\n" * 18) + "Gastric heterotopia is discussed as a mimic.", "colorectal", "colon/rectum"),
            ("colorectal", "colon/rectum", False),
        )
        self.assertEqual(
            _scope_from_text("Gastric hyperplastic polyp.", "colorectal", "colon/rectum"),
            ("stomach", "stomach", True),
        )

    def test_page_asset_preserves_pending_internal_rights_boundary(self):
        rows = build_page_assets(
            {
                "pdf_page": 1,
                "text_excerpt": "Fig. 1. Colon polyp.",
                "organ_scope": "colorectal",
                "site_scope": "colon/rectum",
                "usage_boundary": "internal_research_only_pending_rights_review",
                "secondary_reference": False,
            },
            document_id="D",
            image_root=Path("."),
        )
        self.assertEqual(rows[0]["rights_status"], "unknown")
        self.assertEqual(rows[0]["metadata"]["usage_boundary"], "internal_research_only_pending_rights_review")
        self.assertTrue(rows[0]["metadata"]["rights_review_required"])

        secondary_rows = build_page_assets(
            {
                "pdf_page": 2,
                "text_excerpt": "Fig. 2. Gastric polyp.",
                "organ_scope": "stomach",
                "site_scope": "stomach",
            },
            document_id="D",
            image_root=Path("."),
        )
        self.assertTrue(secondary_rows[0]["metadata"]["secondary_reference"])

    def test_rendered_page_fallback_cannot_be_promoted_to_card(self):
        rows = build_page_assets(
            {
                "pdf_page": 25,
                "text_excerpt": "14 1 Epithelial Polyps references and bibliography",
                "organ_scope": "colorectal",
                "site_scope": "colon/rectum",
                "normalized_entities": ["H_SSL", "H_TSA"],
            },
            document_id="D",
            image_root=Path("."),
        )
        rows[0]["image_path"] = "page_renders/D_p0025.jpg"
        rows[0]["metadata"]["render_status"] = "rendered"
        self.assertEqual(cards_from_assets(rows), [])

    def test_caption_bbox_fields_round_trip(self):
        asset = FigureAsset(
            asset_id="native-1",
            document_id="D",
            pdf_page=1,
            printed_page=None,
            chapter="",
            figure_label="Fig. 1",
            panel_label="A",
            image_path="a.png",
            image_sha256="abc",
            source_bbox=(1, 2, 10, 20),
            caption_bbox=(1, 22, 10, 30),
            caption_binding_score=0.9,
            caption_binding_method="figure_label_and_spatial_caption",
        )
        self.assertEqual(FigureAsset.from_dict(asset.to_dict()), asset)

    def test_caption_binding_keeps_adjacent_figure_legends_separate(self):
        page = ET.fromstring(
            """
            <page width="1000" height="1000">
              <image top="100" left="80" width="360" height="300" />
              <image top="100" left="560" width="360" height="300" />
              <text top="430" left="80" width="360" height="18">Fig. 1A. First panel lesion.</text>
              <text top="452" left="80" width="360" height="18">H&amp;E, 20x.</text>
              <text top="430" left="560" width="360" height="18">Fig. 1B. Second panel lesion.</text>
              <text top="452" left="560" width="360" height="18">H&amp;E, 40x.</text>
            </page>
            """
        )
        text_nodes = _xml_text_nodes(page)
        image_bboxes = [[80.0, 100.0, 440.0, 400.0], [560.0, 100.0, 920.0, 400.0]]
        first = _bind_caption_and_label(text_nodes, image_bboxes[0], 1000, 1000, image_bboxes)
        second = _bind_caption_and_label(text_nodes, image_bboxes[1], 1000, 1000, image_bboxes)
        self.assertEqual(first["panel_label"], "A")
        self.assertEqual(second["panel_label"], "B")
        self.assertIn("First panel", first["caption_text"])
        self.assertNotIn("Second panel", first["caption_text"])
        self.assertIn("Second panel", second["caption_text"])
        self.assertEqual(first["caption_bbox"], [80.0, 430.0, 440.0, 470.0])
        self.assertEqual(second["caption_bbox"], [560.0, 430.0, 920.0, 470.0])

    def test_footer_page_number_is_not_a_caption(self):
        page = ET.fromstring(
            """
            <page width="500" height="700">
              <image top="100" left="100" width="300" height="300" />
              <text top="420" left="240" width="20" height="16">123</text>
            </page>
            """
        )
        nodes = _xml_text_nodes(page)
        bound = _bind_caption_and_label(nodes, [100.0, 100.0, 400.0, 400.0], 500, 700, [[100.0, 100.0, 400.0, 400.0]])
        self.assertEqual(bound["caption_text"], "")
        self.assertIsNone(bound["caption_bbox"])
        self.assertEqual(bound["caption_binding_method"], "page_text_fallback")

    def test_unlabelled_caption_above_image_is_bound_spatially(self):
        page = ET.fromstring(
            """
            <page width="1000" height="1000">
              <image top="500" left="100" width="300" height="300" />
              <text top="475" left="130" width="240" height="16">Sessile serrated lesion</text>
            </page>
            """
        )
        bound = _bind_caption_and_label(
            _xml_text_nodes(page), [100.0, 500.0, 400.0, 800.0], 1000, 1000, [[100.0, 500.0, 400.0, 800.0]]
        )
        self.assertEqual(bound["caption_text"], "Sessile serrated lesion")
        self.assertEqual(bound["caption_binding_method"], "spatial_caption_without_figure_label")

    def test_composite_splitter_is_conservative_and_reproducible(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "composite.png"
            image = Image.new("RGB", (200, 100), "white")
            for x in range(8, 94):
                for y in range(8, 92):
                    image.putpixel((x, y), (120, 20, 20))
            for x in range(106, 192):
                for y in range(8, 92):
                    image.putpixel((x, y), (20, 20, 120))
            image.save(str(source))
            slices = detect_composite_panel_slices(source)
            self.assertEqual([item["panel_label"] for item in slices], ["A", "B"])
            output = split_composite_image(source, root / "panels", stem="asset")
            self.assertEqual(len(output), 2)
            self.assertTrue(all(Path(item["image_path"]).is_file() for item in output))
            self.assertEqual(output, split_composite_image(source, root / "panels", stem="asset"))


if __name__ == "__main__":
    unittest.main()
