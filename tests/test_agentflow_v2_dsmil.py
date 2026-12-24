import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from adenoma_agent.agentflow.dsmil import (
    DSMIL_CLASS_LABELS,
    DSMILHypothesisAdapter,
    DSMILValidationError,
    MORPHOLOGY_HYPOTHESES,
    canonical_class_map,
    collapse_11class_probabilities,
    deterministic_top3,
    validate_uni_feature_cache,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "agentflow" / "dsmil_11class_v2.json"


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, payload):
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path, rows):
    Path(path).write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _probabilities():
    # Collapsed morphology: SSL=.20, HP=.20, TSA=.10, USA=.10,
    # TA=.10, TVA=.20, inflammatory=.10.
    return [0.05, 0.15, 0.20, 0.03, 0.07, 0.10, 0.05, 0.05, 0.08, 0.12, 0.10]


def _adapter(feature_dim=4):
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config["expected_feature_dim"] = feature_dim
    return DSMILHypothesisAdapter(config)


def _fixture(root, case_id="CASE_001", feature_dim=4):
    root = Path(root)
    manifest = root / "five_x_patch_manifest.jsonl"
    patch_ids = ["patch_000", "patch_001"]
    _write_jsonl(
        manifest,
        [
            {
                "case_id": case_id,
                "patch_id": patch_id,
                "level0_bbox": [index * 2048, 0, (index + 1) * 2048, 2048],
                "target_magnification": "5x",
                "mucosa_coverage": 0.8,
            }
            for index, patch_id in enumerate(patch_ids)
        ],
    )
    cache = root / "uni_cache" / case_id
    cache.mkdir(parents=True)
    np.save(cache / "features.npy", np.arange(2 * feature_dim, dtype=np.float32).reshape(2, feature_dim))
    _write_jsonl(
        cache / "index.jsonl",
        [
            {
                "case_id": case_id,
                "patch_id": patch_id,
                "feature_row": index,
                "manifest_sha256": _sha256(manifest),
            }
            for index, patch_id in enumerate(patch_ids)
        ],
    )
    metadata = {
        "schema_version": "uni_feature_cache_v1",
        "case_id": case_id,
        "item_count": 2,
        "feature_dim": feature_dim,
        "manifest_sha256": _sha256(manifest),
        "features_sha256": _sha256(cache / "features.npy"),
        "index_sha256": _sha256(cache / "index.jsonl"),
        "labels_in_cache": False,
    }
    _write_json(cache / "metadata.json", metadata)
    prediction = root / "predictions.jsonl"
    row = {
        "schema_version": "external_uni_dsmil_prediction_v1",
        "case_id": case_id,
        "patch_ids": patch_ids,
        "manifest_sha256": _sha256(manifest),
        "uni_feature_cache_sha256": metadata["features_sha256"],
        "uni_feature_index_sha256": metadata["index_sha256"],
        "feature_dim": feature_dim,
        "class_map": list(canonical_class_map()),
        "probabilities": _probabilities(),
        "source_model": "UNI-DSMIL",
        "model_version": "fixture-dsmil-v1",
        "checkpoint_sha256": "c" * 64,
        "calibration_status": "uncalibrated_external_validation_only",
        "provenance": {
            "producer": "deterministic-test-plugin",
            "inference_contract": "external_uni_dsmil_prediction_v1",
        },
    }
    _write_jsonl(prediction, [row])
    return {
        "case_id": case_id,
        "manifest": manifest,
        "cache_root": root / "uni_cache",
        "cache": cache,
        "metadata": metadata,
        "prediction": prediction,
        "prediction_row": row,
        "patch_ids": patch_ids,
    }


class AgentFlowV2DSMILTest(unittest.TestCase):
    def test_production_config_locks_the_uni_feature_dimension(self):
        adapter = DSMILHypothesisAdapter.from_json(CONFIG_PATH)
        self.assertEqual(adapter.config["expected_feature_dim"], 1024)

    def test_11_to_7_collapse_keeps_d_suffix_on_independent_axis(self):
        morphology, dysplasia = collapse_11class_probabilities(
            _probabilities(), list(canonical_class_map())
        )
        self.assertEqual(tuple(morphology), MORPHOLOGY_HYPOTHESES)
        self.assertAlmostEqual(morphology["H_SSL"], 0.20)
        self.assertAlmostEqual(morphology["H_TSA"], 0.10)
        self.assertAlmostEqual(morphology["H_TA"], 0.10)
        self.assertAlmostEqual(morphology["H_TVA"], 0.20)
        self.assertAlmostEqual(dysplasia["H_SSL"], 0.15)
        self.assertAlmostEqual(dysplasia["H_TSA"], 0.07)
        self.assertAlmostEqual(dysplasia["H_TA"], 0.05)
        self.assertAlmostEqual(dysplasia["H_TVA"], 0.12)
        self.assertEqual(dysplasia["H_HP"], 0.0)
        self.assertNotIn("SSLD", morphology)
        self.assertNotIn("TVAD", morphology)

    def test_top3_ties_use_canonical_order(self):
        tied = {hypothesis_id: 1.0 / 7.0 for hypothesis_id in MORPHOLOGY_HYPOTHESES}
        ranked = deterministic_top3(tied)
        self.assertEqual(
            tuple(hypothesis_id for hypothesis_id, _score in ranked),
            ("H_SSL", "H_HP", "H_TSA"),
        )

    def test_prediction_jsonl_yields_provenance_rich_hypothesis_seeds(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fixture = _fixture(tmpdir)
            result = _adapter().run(
                fixture["case_id"],
                fixture["manifest"],
                prediction_jsonl_path=fixture["prediction"],
                uni_cache_dir=fixture["cache_root"],
            )
        self.assertEqual(result.status, "available")
        self.assertEqual(tuple(result.dsmil_prediction), DSMIL_CLASS_LABELS)
        self.assertEqual(
            tuple(seed.hypothesis_id for seed in result.seeds),
            ("H_SSL", "H_HP", "H_TVA"),
        )
        self.assertEqual(tuple(seed.rank for seed in result.hypothesis_seeds), (1, 2, 3))
        self.assertAlmostEqual(result.seeds[0].dysplasia_candidate_score, 0.15)
        self.assertAlmostEqual(result.seeds[2].dysplasia_candidate_score, 0.12)
        self.assertTrue(0.0 <= result.normalized_entropy <= 1.0)
        self.assertEqual(result.checkpoint["sha256"], "c" * 64)
        self.assertFalse(result.provenance["fallback_used"])
        self.assertFalse(result.provenance["synthetic_prediction_used"])
        self.assertFalse(result.provenance["hypothesis_seed_is_evidence"])
        serialized = result.to_dict()
        self.assertEqual(serialized["top3_morphology_hypotheses"][0]["hypothesis_id"], "H_SSL")
        self.assertEqual(serialized["hypothesis_seeds"], serialized["top3_morphology_hypotheses"])

    def test_missing_model_inputs_are_explicitly_unavailable_without_fallback(self):
        result = DSMILHypothesisAdapter().run("CASE_MISSING")
        self.assertEqual(result.status, "model_unavailable")
        self.assertEqual(result.seeds, ())
        self.assertEqual(result.morphology_probabilities, {})
        self.assertEqual(result.dsmil_prediction, {})
        self.assertFalse(result.provenance["fallback_used"])
        self.assertFalse(result.provenance["synthetic_prediction_used"])
        self.assertIsNotNone(result.unavailable_reason)
        self.assertEqual(result.to_dict()["top3_morphology_hypotheses"], [])

    def test_missing_class_map_is_model_unavailable(self):
        adapter = DSMILHypothesisAdapter({"source_model": "UNI-DSMIL"})
        result = adapter.run("CASE_MISSING")
        self.assertEqual(result.status, "model_unavailable")
        self.assertIn("class_map_missing", result.unavailable_reason)

    def test_cache_validation_checks_hash_dimension_patch_identity_and_order(self):
        mutations = {
            "manifest hash": lambda fixture: fixture["metadata"].update(
                {"manifest_sha256": "0" * 64}
            ),
            "feature dimension": lambda fixture: fixture["metadata"].update({"feature_dim": 99}),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmpdir:
                fixture = _fixture(tmpdir)
                mutate(fixture)
                _write_json(fixture["cache"] / "metadata.json", fixture["metadata"])
                with self.assertRaises(DSMILValidationError):
                    validate_uni_feature_cache(
                        fixture["cache_root"], fixture["case_id"], fixture["manifest"]
                    )

        with tempfile.TemporaryDirectory() as tmpdir:
            fixture = _fixture(tmpdir)
            rows = [
                json.loads(line)
                for line in (fixture["cache"] / "index.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            rows.reverse()
            for index, row in enumerate(rows):
                row["feature_row"] = index
            _write_jsonl(fixture["cache"] / "index.jsonl", rows)
            fixture["metadata"]["index_sha256"] = _sha256(fixture["cache"] / "index.jsonl")
            _write_json(fixture["cache"] / "metadata.json", fixture["metadata"])
            with self.assertRaisesRegex(DSMILValidationError, "identity/order"):
                validate_uni_feature_cache(
                    fixture["cache_root"], fixture["case_id"], fixture["manifest"]
                )

    def test_feature_label_leakage_is_rejected(self):
        forbidden_fields = (
            ("diagnosis", "SSL"),
            ("ground_truth", "HP"),
            ("class_label", "TSA"),
            ("grade", "high"),
        )
        for field, value in forbidden_fields:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmpdir:
                fixture = _fixture(tmpdir)
                fixture["metadata"][field] = value
                _write_json(fixture["cache"] / "metadata.json", fixture["metadata"])
                with self.assertRaisesRegex(DSMILValidationError, "Feature-label leakage"):
                    validate_uni_feature_cache(
                        fixture["cache_root"], fixture["case_id"], fixture["manifest"]
                    )

    def test_prediction_rejects_identity_hash_class_map_provenance_and_probability_errors(self):
        def wrong_order(row):
            row["patch_ids"] = list(reversed(row["patch_ids"]))

        def wrong_cache_hash(row):
            row["uni_feature_cache_sha256"] = "0" * 64

        def wrong_class_map(row):
            row["class_map"][0]["label"] = "HP"

        def missing_provenance(row):
            row.pop("provenance")

        def invalid_probability(row):
            row["probabilities"][0] = float("nan")

        for name, mutation in (
            ("patch order", wrong_order),
            ("cache hash", wrong_cache_hash),
            ("class map", wrong_class_map),
            ("provenance", missing_provenance),
            ("probability", invalid_probability),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmpdir:
                fixture = _fixture(tmpdir)
                row = fixture["prediction_row"]
                mutation(row)
                _write_jsonl(fixture["prediction"], [row])
                with self.assertRaises(DSMILValidationError):
                    _adapter().run(
                        fixture["case_id"],
                        fixture["manifest"],
                        prediction_jsonl_path=fixture["prediction"],
                        uni_cache_dir=fixture["cache_root"],
                    )

    def test_checkpoint_plugin_mode_uses_validated_features_and_no_label_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fixture = _fixture(tmpdir)
            checkpoint = Path(tmpdir) / "dsmil.ckpt"
            checkpoint.write_bytes(b"trusted-external-dsmil-checkpoint")
            calls = []

            def predictor(*, features, context):
                calls.append((features.shape, dict(context)))
                return {
                    "probabilities": _probabilities(),
                    "source_model": "UNI-DSMIL",
                    "model_version": "fixture-plugin-v1",
                    "checkpoint_sha256": context["checkpoint_sha256"],
                    "provenance": {"plugin_runtime": "fixture"},
                }

            result = _adapter().run(
                fixture["case_id"],
                fixture["manifest"],
                uni_cache_dir=fixture["cache_root"],
                checkpoint_path=checkpoint,
                predictor=predictor,
            )
            self.assertEqual(result.status, "available")
            self.assertEqual(calls[0][0], (2, 4))
            self.assertEqual(calls[0][1]["patch_ids"], fixture["patch_ids"])
            self.assertEqual(result.checkpoint["sha256"], _sha256(checkpoint))
            self.assertEqual(result.provenance["plugin_type"], "injected_callable")

            unavailable = _adapter().run(
                fixture["case_id"],
                fixture["manifest"],
                uni_cache_dir=fixture["cache_root"],
                predictor=predictor,
            )
            self.assertEqual(unavailable.status, "model_unavailable")
            self.assertEqual(unavailable.seeds, ())
            self.assertFalse(unavailable.provenance["fallback_used"])

    def test_python_plugin_path_is_hashed_and_invoked(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fixture = _fixture(tmpdir)
            checkpoint = Path(tmpdir) / "dsmil.ckpt"
            checkpoint.write_bytes(b"trusted-external-dsmil-checkpoint")
            plugin = Path(tmpdir) / "external_dsmil.py"
            plugin.write_text(
                "def predict(*, features, context):\n"
                "    return {\n"
                "        'probabilities': [0.05, 0.15, 0.20, 0.03, 0.07, 0.10, 0.05, 0.05, 0.08, 0.12, 0.10],\n"
                "        'source_model': 'UNI-DSMIL',\n"
                "        'model_version': 'file-plugin-v1',\n"
                "        'checkpoint_sha256': context['checkpoint_sha256'],\n"
                "        'provenance': {'runtime': 'external-file'},\n"
                "    }\n",
                encoding="utf-8",
            )
            result = _adapter().run(
                fixture["case_id"],
                fixture["manifest"],
                uni_cache_dir=fixture["cache_root"],
                checkpoint_path=checkpoint,
                plugin_path=plugin,
            )
            self.assertEqual(result.status, "available")
            self.assertEqual(result.provenance["plugin_type"], "python_module")
            self.assertEqual(result.provenance["plugin_sha256"], _sha256(plugin))


if __name__ == "__main__":
    unittest.main()
