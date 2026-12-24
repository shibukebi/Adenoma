import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from adenoma_agent.agentflow.stages.stage3_retrieval.mucosa import (
    MucosaAwareCandidatePoolBuilder,
    MucosaExtractorAdapter,
)
from adenoma_agent.agentflow.stages.stage3_retrieval.sampling import MucosaSpatialSampler


class MucosaAdapterTest(unittest.TestCase):
    def bundle(self, root):
        slide = root / "slides" / "slide_1"
        slide.mkdir(parents=True)
        np.savez_compressed(
            str(slide / "maps.npz"),
            mucosa_candidate_mask=np.ones((64, 64), dtype=np.uint8),
            valid_mask=np.ones((64, 64), dtype=np.uint8),
        )
        row = {
            "slide_id": "slide_1", "patch_id": "patch_1", "level0_bbox": [0, 0, 2048, 2048],
            "clipped_level0_bbox": [0, 0, 2048, 2048], "target_magnification": "5x",
            "mucosa_coverage": 1.0, "mean_uncertainty": 0.1, "source_component_ids": [1],
            "physical_provenance": {
                "base_magnification": 40.0, "mpp_x": 0.25, "mpp_y": 0.25,
                "requested_magnification": 5.0, "fov_microns": [512.0, 512.0],
                "output_pixel_dimensions": [256, 256],
            },
        }
        (root / "five_x_patch_manifest.jsonl").write_text(json.dumps(row) + "\n")
        manifest = {
            "schema_version": "mucosa_extractor_v1_compact", "run_id": "run1", "status": "complete",
            "model": {"classifier": "PathPrism_CRC100K"},
            "config": {"mask_downsample": 32.0, "mapping_version": "context_mapping_v1.0"},
            "slides": [{"slide_id": "slide_1", "maps": str(slide / "maps.npz"),
                         "level0_window": [0, 0, 2048, 2048], "map_shape": [64, 64],
                         "mask_downsample": 32.0, "base_magnification": 40.0}],
            "files": {"five_x_patch_manifest": str(root / "five_x_patch_manifest.jsonl")},
        }
        (root / "manifest.json").write_text(json.dumps(manifest))
        return root

    def test_adapter_pool_and_deterministic_sampling(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.bundle(Path(directory))
            pool = MucosaAwareCandidatePoolBuilder().build(wsi_id="slide_1", artifact_ref=root)
            self.assertEqual(len(pool.candidates), 7)  # 2.5x/5x/10x plus four 20x children
            result1 = MucosaSpatialSampler().sample(pool, budget=1, seed=7)
            result2 = MucosaSpatialSampler().sample(pool, budget=1, seed=7)
            self.assertEqual(result1.to_dict(), result2.to_dict())
            self.assertIsNone(result1.candidates[0]["retrieval_score"])

    def test_missing_map_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.bundle(Path(directory))
            (root / "slides" / "slide_1" / "maps.npz").unlink()
            with self.assertRaises(ValueError):
                MucosaExtractorAdapter().load_slide_result("slide_1", root)


if __name__ == "__main__":
    unittest.main()
