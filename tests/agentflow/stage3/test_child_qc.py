import tempfile
import unittest
from pathlib import Path

import numpy as np

from adenoma_agent.agentflow.stages.stage3_retrieval.mucosa import (
    BasicROIQCPolicy, MucosaExtractionResult, MucosaExtractorAdapter,
)


class ChildROIQCTest(unittest.TestCase):
    def test_child_bbox_is_measured_against_actual_mask_window(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "maps.npz"
            patch_manifest = Path(directory) / "patches.jsonl"
            patch_manifest.write_text("{}\n")
            # Tissue is concentrated in the lower half; quadrants must differ.
            mucosa = np.zeros((4, 4), dtype=np.uint8)
            mucosa[2:, :] = 1
            valid = np.ones((4, 4), dtype=np.uint8)
            np.savez(path, mucosa_candidate_mask=mucosa, valid_mask=valid)
            result = MucosaExtractionResult(
                wsi_id="slide", extraction_run_id="run", extractor_version="v1",
                model_identity={}, checkpoint_hash=None, configuration_hash=None,
                preprocessing_version=None, artifact_root=directory,
                manifest_reference="manifest", patch_manifest_reference=str(patch_manifest),
                mask_references={"maps_npz": str(path)},
                mask_coordinate_metadata={"level0_window": [0, 0, 40, 40], "map_shape": [4, 4], "mask_downsample": 10},
                physical_resolution={}, qc_reference=None, extraction_status="complete",
                manifest_sha256="a" * 64, patch_manifest_sha256="b" * 64,
            )
            adapter = MucosaExtractorAdapter()
            top = adapter.mask_qc(result, (0, 0, 20, 20))
            bottom = adapter.mask_qc(result, (0, 20, 20, 40))
            self.assertEqual(top["mucosa_fraction"], 0.0)
            self.assertEqual(bottom["mucosa_fraction"], 1.0)
            self.assertNotEqual(top["mucosa_fraction"], bottom["mucosa_fraction"])
            self.assertEqual(bottom["status"], "pass")

    def test_policy_defines_all_roi_roles(self):
        policy = BasicROIQCPolicy()
        self.assertEqual(set(policy.role_thresholds), {"overview", "source", "parent", "child"})
        self.assertLess(policy.thresholds("overview")[0], policy.thresholds("child")[0])


if __name__ == "__main__":
    unittest.main()
