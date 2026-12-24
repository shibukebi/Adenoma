import json
import tempfile
import unittest
from pathlib import Path

from adenoma_agent.agentflow.knowledge import default_knowledge_base
from adenoma_agent.agentflow.planner import QUESTION_FEATURE_BUNDLES
from adenoma_agent.agentflow.roi_candidates import ManifestROICandidateBuilder


def _physical():
    return {
        "base_magnification": 40.0,
        "mpp_x": 0.25,
        "mpp_y": 0.25,
        "requested_magnification": 5.0,
        "fov_microns": [512.0, 512.0],
        "output_pixel_dimensions": [256, 256],
    }


def _manifest_row(patch_id="patch_001", x=4096, coverage=0.8, uncertainty=0.2):
    return {
        "slide_id": "slide_001",
        "patch_id": patch_id,
        "grid_index": [0, 0],
        "level0_bbox": [x, 4096, x + 2048, 6144],
        "clipped_level0_bbox": [x, 4096, x + 2048, 6144],
        "target_magnification": "5x",
        "mucosa_coverage": coverage,
        "mean_uncertainty": uncertainty,
        "quality_score": 0.9,
        "status": "retained",
        "physical_provenance": _physical(),
    }


class ManifestROICandidateBuilderTest(unittest.TestCase):
    def test_builds_physical_multiscale_hierarchy_from_jsonl(self):
        row = _manifest_row()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "five_x_patch_manifest.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")

            candidates = ManifestROICandidateBuilder().build(
                path,
                slide_dimensions=(16384, 12288),
            )

        self.assertEqual(len(candidates), 7)
        self.assertEqual(
            [candidate.scale for candidate in candidates],
            [2.5, 5.0, 10.0, 20.0, 20.0, 20.0, 20.0],
        )
        by_scale = {}
        for candidate in candidates:
            by_scale.setdefault(candidate.scale, []).append(candidate)
            self.assertEqual(candidate.source_patch_ids, ("patch_001",))
            self.assertIsNone(candidate.source_cluster_id)
            self.assertEqual(candidate.pixel_dimensions, (256, 256))
            self.assertAlmostEqual(candidate.mpp, 10.0 / candidate.scale)

        self.assertEqual(by_scale[5.0][0].level0_bbox, tuple(row["level0_bbox"]))
        self.assertEqual(
            by_scale[2.5][0].level0_bbox,
            (3072, 3072, 7168, 7168),
        )
        self.assertEqual(
            by_scale[10.0][0].level0_bbox,
            (4608, 4608, 5632, 5632),
        )
        self.assertEqual(
            [candidate.level0_bbox for candidate in by_scale[20.0]],
            [
                (4608, 4608, 5120, 5120),
                (5120, 4608, 5632, 5120),
                (4608, 5120, 5120, 5632),
                (5120, 5120, 5632, 5632),
            ],
        )
        self.assertEqual(
            by_scale[5.0][0].metadata["parent_roi_id"],
            by_scale[2.5][0].roi_id,
        )
        self.assertEqual(
            by_scale[10.0][0].metadata["parent_roi_id"],
            by_scale[5.0][0].roi_id,
        )
        self.assertTrue(
            all(
                item.metadata["parent_roi_id"] == by_scale[10.0][0].roi_id
                for item in by_scale[20.0]
            )
        )

    def test_candidates_cover_existing_planner_questions_without_findings(self):
        candidates = ManifestROICandidateBuilder().build([_manifest_row()])
        knowledge = default_knowledge_base()
        for question in knowledge.questions:
            targets = set(
                QUESTION_FEATURE_BUNDLES.get(
                    question.question_id,
                    (question.target_feature,),
                )
            )
            compatible = [
                candidate
                for candidate in candidates
                if candidate.scale in question.allowed_scales
                and question.reviewer_id in candidate.allowed_reviewers
                and targets.issubset(set(candidate.candidate_features))
            ]
            self.assertTrue(compatible, question.question_id)

        serialized = json.dumps(
            [candidate.to_dict() for candidate in candidates],
            sort_keys=True,
        )
        for forbidden_key in (
            '"architecture_ratios"',
            '"patch_type"',
            '"cluster_id"',
            '"co_localization"',
            '"heterogeneity"',
        ):
            self.assertNotIn(forbidden_key, serialized)

    def test_order_is_deterministic_and_prediction_fields_are_ignored(self):
        first = _manifest_row("z_patch", x=6144)
        second = _manifest_row("a_patch", x=2048)
        polluted = []
        for row in (first, second):
            item = dict(row)
            item.update(
                {
                    "patch_type": "villous",
                    "architecture": {
                        "serrated": 0.99,
                        "tubular": 0.0,
                        "villous": 0.01,
                    },
                    "architecture_ratios": {"serrated": 1.0},
                    "source_component_ids": [999],
                    "cluster_id": "diagnostic_cluster",
                    "co_localization": 1.0,
                    "mixing": 1.0,
                    "heterogeneity": 1.0,
                }
            )
            polluted.append(item)

        builder = ManifestROICandidateBuilder()
        clean_output = [
            candidate.to_dict()
            for candidate in builder.build([second, first])
        ]
        polluted_output = [
            candidate.to_dict()
            for candidate in builder.build(list(reversed(polluted)))
        ]
        self.assertEqual(clean_output, polluted_output)
        self.assertTrue(clean_output[0]["roi_id"].endswith("a_patch"))

    def test_coverage_uncertainty_and_quality_drive_scores_only(self):
        strong = _manifest_row("strong", x=2048, coverage=0.8, uncertainty=0.2)
        weak = _manifest_row("weak", x=6144, coverage=0.4, uncertainty=0.8)
        weak["quality_score"] = 0.5
        clipped = _manifest_row("clipped", x=8192, coverage=0.8, uncertainty=0.2)
        clipped["clipped_level0_bbox"] = [8192, 4096, 9216, 6144]
        below = _manifest_row("below", x=10240, coverage=0.2, uncertainty=0.0)

        candidates = ManifestROICandidateBuilder().build([weak, below, clipped, strong])
        by_patch = {}
        for candidate in candidates:
            by_patch.setdefault(candidate.source_patch_ids[0], []).append(candidate)

        self.assertEqual(set(by_patch), {"strong", "weak", "clipped"})
        self.assertGreater(
            by_patch["strong"][0].suitability,
            by_patch["weak"][0].suitability,
        )
        self.assertGreater(
            by_patch["strong"][0].spatial_coverage,
            by_patch["clipped"][0].spatial_coverage,
        )
        self.assertAlmostEqual(by_patch["strong"][0].suitability, 0.684)
        self.assertAlmostEqual(by_patch["clipped"][0].metadata["manifest_quality"], 0.45)

    def test_invalid_identity_scale_and_physical_provenance_fail_explicitly(self):
        builder = ManifestROICandidateBuilder()

        missing_physical = _manifest_row()
        missing_physical.pop("physical_provenance")
        with self.assertRaisesRegex(ValueError, "requires physical_provenance"):
            builder.build([missing_physical])

        wrong_scale = _manifest_row()
        wrong_scale["target_magnification"] = "10x"
        with self.assertRaisesRegex(ValueError, "only canonical 5x"):
            builder.build([wrong_scale])

        inconsistent = _manifest_row()
        inconsistent["physical_provenance"] = dict(_physical(), fov_microns=[128.0, 128.0])
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            builder.build([inconsistent])

        duplicate = _manifest_row()
        with self.assertRaisesRegex(ValueError, "Duplicate slide_id/patch_id"):
            builder.build([duplicate, dict(duplicate)])

    def test_case_alias_and_missing_uncertainty_are_supported_without_guessing_type(self):
        row = _manifest_row()
        row.pop("slide_id")
        row["case_alias"] = "safe_case"
        row["mean_uncertainty"] = None
        row.pop("quality_score")
        other_case = _manifest_row("other_patch", x=8192)
        other_case.pop("slide_id")
        other_case["case_id"] = "other_case"

        candidates = ManifestROICandidateBuilder().build_candidates(
            [other_case, row],
            case_id="safe_case",
        )

        self.assertTrue(all(candidate.slide_id == "safe_case" for candidate in candidates))
        self.assertTrue(
            all(
                candidate.metadata["uncertainty_status"] == "missing_neutral_default"
                for candidate in candidates
            )
        )
        self.assertTrue(
            all(candidate.metadata["manifest_mean_uncertainty"] == 0.5 for candidate in candidates)
        )

    def test_output_mpp_uses_scanner_physical_provenance(self):
        row = _manifest_row()
        row["physical_provenance"] = dict(
            _physical(),
            mpp_x=0.26,
            mpp_y=0.28,
            fov_microns=[532.48, 573.44],
        )

        candidates = ManifestROICandidateBuilder().build([row])

        expected_level0_mpp = (0.26 + 0.28) / 2.0
        for candidate in candidates:
            expected = expected_level0_mpp * 40.0 / candidate.scale
            self.assertAlmostEqual(candidate.mpp, expected)
            self.assertAlmostEqual(candidate.metadata["expected_output_mpp"], expected)


if __name__ == "__main__":
    unittest.main()
