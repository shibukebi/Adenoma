import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from adenoma_agent.morphology_library.agentflow_adapter import MorphologyLibraryAdapter
from adenoma_agent.morphology_library.extract import (
    build_page_assets,
    cards_from_assets,
    page_candidates,
    write_jsonl,
)
from adenoma_agent.morphology_library.index import build_index


class MorphologyAgentFlowAdapterTest(unittest.TestCase):
    def _build_library(self, root):
        source = root / "source_manifest.jsonl"
        pages = root / "pages.jsonl"
        assets_path = root / "assets.jsonl"
        cards_path = root / "cards.jsonl"
        db = root / "library.sqlite"
        source.write_text(
            json.dumps(
                {
                    "document_id": "INTESTINAL_PATHOLOGY_ATLAS_2019",
                    "title": "Atlas",
                    "edition": "1st",
                    "year": 2019,
                    "publisher": "Test",
                    "page_count": 1,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        page = page_candidates(
            "INTESTINAL_PATHOLOGY_ATLAS_2019",
            ["Fig 1.22 Sessile serrated lesion with basal crypt dilation. H&E 20x\n12\n"],
            all_pages=True,
        )[0]
        pages.write_text(json.dumps(page) + "\n", encoding="utf-8")
        assets = build_page_assets(page, document_id=page["document_id"], image_root=root)
        cards = cards_from_assets(assets)
        write_jsonl(assets_path, assets)
        write_jsonl(cards_path, cards)
        build_index(db, source, pages, assets_path, cards_path)
        return db, source

    def test_retrieval_is_neutral_and_traceable(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, source = self._build_library(Path(tmp))
            adapter = MorphologyLibraryAdapter(db, source_manifest=source, default_limit=3)
            bundle = adapter.retrieve_text("basal crypt dilation in sessile serrated lesion")
            self.assertTrue(bundle.items)
            item = bundle.items[0]
            sidecar = bundle.to_reviewer_sidecar(request_id="REQ_A")
            self.assertEqual(sidecar["request_id"], "REQ_A")
            sidecar_path = bundle.write_reviewer_sidecar(Path(tmp) / "sidecars" / "REQ_A.json", request_id="REQ_A")
            self.assertTrue(sidecar_path.is_file())
            self.assertEqual(json.loads(sidecar_path.read_text(encoding="utf-8"))["request_id"], "REQ_A")
            self.assertEqual(sidecar["provenance"]["result_count"], len(bundle.items))
            self.assertEqual(item.source.document_id, "INTESTINAL_PATHOLOGY_ATLAS_2019")
            self.assertGreaterEqual(item.source.pdf_page, 1)
            card_bundle = adapter.retrieve_text(
                "basal crypt dilation", limit=1, record_types=("card",)
            )
            self.assertTrue(card_bundle.items)
            self.assertGreaterEqual(card_bundle.items[0].source.pdf_page, 1)
            self.assertTrue(card_bundle.items[0].source.figure_label)
            public_text = sidecar["items"][0]["morphology_summary"].lower()
            self.assertNotIn("sessile serrated", public_text)
            self.assertNotIn("h_ssl", public_text)
            self.assertNotIn("hypothesis_ids", sidecar["items"][0])
            self.assertEqual(bundle.provenance.library_db_sha256, adapter._db_sha256)

    def test_retrieval_identity_is_stable_and_request_contract_is_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, source = self._build_library(Path(tmp))
            adapter = MorphologyLibraryAdapter(db, source_manifest=source)
            first = adapter.retrieve_text("basal crypt dilation", limit=2)
            second = adapter.retrieve_text("basal crypt dilation", limit=2)
            self.assertEqual(first.provenance.retrieval_id, second.provenance.retrieval_id)
            self.assertEqual(first.provenance.to_dict(), second.provenance.to_dict())
            request = {
                "schema_version": "reviewer_task_request_v1",
                "request_id": "REQ_A",
                "action_id": "ACT_A",
                "plan_id": "PLAN_A",
                "question_id": "Q_A",
                "snapshot_id": "ledger_v000000",
                "reviewer": "serrated_architecture_reviewer",
                "model_input": {"task_profile": "serrated_architecture", "target_features": ["basal_crypt_dilation"], "primary_roi": {}, "context_views": []},
            }
            keys_before = set(request)
            first.to_reviewer_sidecar(request_id=request["request_id"])
            self.assertEqual(set(request), keys_before)
            self.assertNotIn("morphology_context", request)

    def test_question_adapter_expands_internal_candidate_only_for_retrieval(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, source = self._build_library(Path(tmp))
            adapter = MorphologyLibraryAdapter(db, source_manifest=source)
            question = SimpleNamespace(
                target_feature="basal_crypt_dilation",
                question="Are crypt bases dilated?",
            )
            action = SimpleNamespace(goal="resolve serrated morphology")
            bundle = adapter.retrieve_for_question(
                question,
                action,
                candidate_hypothesis_ids=("H_SSL", "H_HP"),
            )
            self.assertTrue(bundle.items)
            self.assertNotIn("H_SSL", json.dumps(bundle.to_reviewer_sidecar()))
            self.assertNotIn("sessile serrated", json.dumps(bundle.to_reviewer_sidecar()).lower())
            action = SimpleNamespace(goal="basal crypt dilation", target_features=("basal_crypt_dilation",))
            action_bundle = adapter.retrieve_for_action(action)
            self.assertTrue(action_bundle.items)
            request = {"request_id": "REQ_SIDE"}
            self.assertEqual(
                adapter.sidecar_for_request(request, action_bundle)["request_id"],
                "REQ_SIDE",
            )

    def test_image_retrieval_returns_explicit_empty_sidecar_without_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db, source = self._build_library(root)
            query_image = root / "query.png"
            Image.new("RGB", (16, 16), (220, 180, 160)).save(str(query_image))
            adapter = MorphologyLibraryAdapter(db, source_manifest=source)
            bundle = adapter.retrieve_image(query_image)
            self.assertTrue(bundle.empty)
            self.assertIn("No morphology-library result", bundle.limitations[0])

    def test_sidecar_has_its_own_closed_schema_without_changing_reviewer_v1(self):
        try:
            from jsonschema import Draft202012Validator
        except ImportError:
            self.skipTest("jsonschema is optional")
        with tempfile.TemporaryDirectory() as tmp:
            db, source = self._build_library(Path(tmp))
            adapter = MorphologyLibraryAdapter(db, source_manifest=source)
            payload = adapter.retrieve_text("basal crypt dilation", limit=1).to_reviewer_sidecar()
        schema_path = Path(__file__).resolve().parents[1] / "docs" / "model" / "contracts" / "schemas" / "morphology_reviewer_context_v1.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        self.assertEqual(list(Draft202012Validator(schema).iter_errors(payload)), [])


if __name__ == "__main__":
    unittest.main()
