import json
import tempfile
import unittest
from pathlib import Path

from adenoma_agent.morphology_library.extract import build_page_assets, cards_from_assets, page_candidates, write_jsonl
from adenoma_agent.morphology_library.index import build_index, database_summary, search_text


class MorphologyLibraryIndexTest(unittest.TestCase):
    def test_candidate_assets_cards_and_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source_manifest.jsonl"
            pages = root / "pages.jsonl"
            assets_path = root / "assets.jsonl"
            cards_path = root / "cards.jsonl"
            db = root / "library.sqlite"
            source_rows = [{"document_id": "INTESTINAL_PATHOLOGY_ATLAS_2019", "title": "Atlas", "page_count": 1}]
            source.write_text("\n".join(json.dumps(row) for row in source_rows) + "\n", encoding="utf-8")
            page = page_candidates("INTESTINAL_PATHOLOGY_ATLAS_2019", ["\nFig 1.22 Sessile serrated lesion with basal crypt dilation. H&E 20x\n12\n"], all_pages=True)[0]
            self.assertTrue(page["candidate"])
            pages.write_text(json.dumps(page) + "\n", encoding="utf-8")
            assets = build_page_assets(page, document_id=page["document_id"], image_root=root)
            self.assertTrue(assets)
            cards = cards_from_assets(assets)
            self.assertTrue(cards)
            write_jsonl(assets_path, assets)
            write_jsonl(cards_path, cards)
            build_index(db, source, pages, assets_path, cards_path)
            self.assertEqual(database_summary(db)["assets"], len(assets))
            results = search_text(db, "basal crypt dilation", record_types=("asset", "card"))
            self.assertTrue(results)
            self.assertEqual(results[0]["organ_scope"], "colorectal")
            self.assertIn("source_refs", results[0]["public_context"])
            self.assertNotIn("sessile serrated", results[0]["public_context"]["morphology_summary"].lower())


if __name__ == "__main__":
    unittest.main()
