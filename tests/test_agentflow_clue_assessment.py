import unittest

from adenoma_agent.agentflow.contracts.stages import Stage2PlanningResult
from adenoma_agent.agentflow.stages.stage3_retrieval.assessment_planner import (
    ClueAssessmentPlanner,
    ClueAssessmentSpec,
)
from adenoma_agent.agentflow.stages.stage3_retrieval.requests import EvidenceRequestAdapter
from adenoma_agent.agentflow.stages.stage3_retrieval.tools import default_retrieval_tool_registry
from adenoma_agent.agentflow.stages.stage3_retrieval.validation import RetrievalPlanValidator
from adenoma_agent.agentflow.stages.stage4_description.assessment import AssessmentDescriptionDispatcher
from adenoma_agent.agentflow.contracts.stages import RetrievalOperation, RetrievalPlan
from adenoma_agent.agentflow.stages.stage3_retrieval.conch import (
    ConchPatchPrediction,
    aggregate_compositional_ratio,
    build_conch_patch_rows,
)
from adenoma_agent.agentflow.stages.stage5_evidence.compositional_ratio import compositional_ratio_to_evidence


class ClueAssessmentContractTest(unittest.TestCase):
    def test_focal_presence_contract(self):
        spec = ClueAssessmentSpec(
            clue_id="C01",
            assessment_type="FOCAL_PRESENCE",
            assessment_question="Is basal crypt dilation clearly present in a local ROI?",
            aggregation_policy="any_adequate_positive",
            minimum_regions=1,
            representative_sampling=False,
            target_components=("basal_crypt_dilation",),
        )
        self.assertEqual(spec.to_dict()["assessment_type"], "FOCAL_PRESENCE")

    def test_compositional_ratio_requires_representative_regions(self):
        spec = ClueAssessmentSpec(
            clue_id="C02",
            assessment_type="COMPOSITIONAL_RATIO",
            assessment_question="What is the relative villous versus tubular composition?",
            aggregation_policy="representative_region_ratio",
            minimum_regions=3,
            representative_sampling=True,
            target_components=("villous_architecture", "tubular_architecture"),
            ratio_definition="Estimate both components across non-overlapping representative regions.",
        )
        self.assertEqual(spec.minimum_regions, 3)
        with self.assertRaises(ValueError):
            ClueAssessmentSpec(
                clue_id="C02",
                assessment_type="COMPOSITIONAL_RATIO",
                assessment_question="ratio",
                aggregation_policy="any_adequate_positive",
                minimum_regions=1,
                representative_sampling=False,
                target_components=("villous", "tubular"),
                ratio_definition="ratio",
            )

    def test_planner_does_not_mutate_morphology_clues(self):
        clues = [{
            "clue_id": "C01",
            "feature_name": "Villous architecture",
            "morphological_definition": "Finger-like projections with fibrovascular cores.",
        }]
        plan = {"morphology_clues": clues}
        original = [dict(clues[0])]
        specs = ClueAssessmentPlanner().plan(plan)
        self.assertEqual(plan["morphology_clues"], original)
        self.assertEqual(specs[0].assessment_type, "FOCAL_PRESENCE")

    def test_stage3_request_carries_assessment_spec(self):
        plan = {
            "morphology_clues": [{
                "clue_id": "C01",
                "feature_name": "basal crypt dilation",
                "morphological_definition": "Dilated crypt bases.",
                "discriminates": ["H1_H2"],
                "supports_if_present": ["H1"],
                "opposes_if_present": ["H2"],
                "retrieval_description": "H&E colorectal mucosa with dilated crypt bases.",
                "observation_requirements": {},
                "priority": "P1",
                "planning_rationale": "Local feature.",
            }],
            "clue_assessment_specs": [{
                "clue_id": "C01",
                "assessment_type": "FOCAL_PRESENCE",
                "assessment_question": "Is basal crypt dilation present?",
                "aggregation_policy": "any_adequate_positive",
                "minimum_regions": 1,
                "representative_sampling": False,
                "target_components": ["basal_crypt_dilation"],
                "ratio_definition": None,
            }],
        }
        result = Stage2PlanningResult("case", 0, "state", "inv", "ready_for_retrieval", plan, {"valid": True})
        request = EvidenceRequestAdapter().from_stage2(result)[0]
        self.assertEqual(request.assessment_spec["assessment_type"], "FOCAL_PRESENCE")

    def test_planner_groups_complementary_villous_and_tubular_clues(self):
        plan = {"morphology_clues": [
            {"clue_id": "C01", "feature_name": "Villous architecture", "morphological_definition": "villous proportion", "retrieval_description": "villous", "priority": "P1"},
            {"clue_id": "C02", "feature_name": "Tubular architecture", "morphological_definition": "tubular proportion", "retrieval_description": "tubular", "priority": "P1"},
        ]}
        tasks, specs = ClueAssessmentPlanner().plan_with_tasks(plan)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].relationship, "complementary")
        self.assertEqual(set(tasks[0].clue_ids), {"C01", "C02"})
        self.assertEqual({spec.assessment_task_id for spec in specs}, {tasks[0].task_id})
        self.assertTrue(all(spec.assessment_type == "COMPOSITIONAL_RATIO" for spec in specs))

    def test_compositional_ratio_aggregates_all_patch_predictions(self):
        result = aggregate_compositional_ratio(
            [
                ConchPatchPrediction("P1", "villous_architecture", 0.9),
                ConchPatchPrediction("P2", "tubular_architecture", 0.8),
                ConchPatchPrediction("P3", "tubular_architecture", 0.7),
            ],
            clue_id="C01",
            target_components=("villous_architecture", "tubular_architecture"),
        )
        self.assertEqual(result.counts["tubular_architecture"], 2)
        self.assertAlmostEqual(result.proportions["villous_architecture"], 1.0 / 3.0)
        self.assertEqual(result.coverage["classified_patch_count"], 3)

    def test_all_patch_rows_use_every_canonical_source_patch(self):
        class Candidate:
            def __init__(self, patch_id, roi_id, scale):
                self.source_patch_ids = (patch_id,)
                self.roi_id = roi_id
                self.scale = scale
                self.level0_bbox = (0, 0, 2, 2)
                self.spatial_coverage = 1.0
                self.metadata = {"mucosa_coverage": 0.9}

        class Prepared:
            def __init__(self, path):
                self.image_path = path

        class Preparer:
            def prepare(self, candidate):
                return Prepared("/tmp/" + candidate.roi_id + ".png")

        rows = build_conch_patch_rows(
            [Candidate("P2", "R2", 5), Candidate("P1", "R1", 5), Candidate("P1", "R1_DUP", 5), Candidate("R20", "R20", 20)],
            Preparer(),
        )
        self.assertEqual([row["patch_id"] for row in rows], ["P1", "P2"])

    def test_ratio_evidence_preserves_measurement_without_threshold_projection(self):
        records = compositional_ratio_to_evidence(
            "case",
            {
                "clue_id": "C01",
                "assessment_type": "COMPOSITIONAL_RATIO",
                "proportions": {"villous_architecture": 0.19, "tubular_architecture": 0.81},
                "counts": {"villous_architecture": 19, "tubular_architecture": 81},
                "coverage": {"classified_patch_count": 100, "area_weighted": False},
            },
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].feature, 'conventional_architecture_composition')
        self.assertEqual(records[0].status, 'measurement')
        self.assertEqual(records[0].value, 0.19)
        self.assertNotIn('threshold', records[0].metadata)

    def test_ratio_route_registers_conch_all_patch_tool(self):
        registry = default_retrieval_tool_registry()
        spec = registry.get("conch_zero_shot_all_patches")
        self.assertIsNotNone(spec)
        self.assertIn("labels", spec.required_parameters)
        self.assertIn("assessment_type", spec.required_parameters)

    def test_focal_route_registers_mucosa_aware_roi_tool(self):
        registry = default_retrieval_tool_registry()
        self.assertEqual(registry.resolve("mucosa_aware_roi_sampling").name, "mucosa_aware_roi_sampling")

    def test_stage4_dispatcher_rejects_ratio_without_conch_client(self):
        class ReviewerStage:
            def run(self, *args, **kwargs):
                raise AssertionError("ratio must not call Reviewer")
        task = type("Task", (), {
            "assessment_route": "conch_zero_shot_all_patches",
            "assessment_spec": {
                "clue_id": "C01",
                "target_components": ["villous_architecture", "tubular_architecture"],
            },
            "provenance": {},
        })()
        with self.assertRaises(RuntimeError):
            AssessmentDescriptionDispatcher(ReviewerStage()).run(task, conch_patches=[])

    def test_stage4_dispatcher_executes_ratio_with_injected_conch_client(self):
        class ReviewerStage:
            def run(self, *args, **kwargs):
                raise AssertionError("ratio must use CONCH")

        class ConchClient:
            def measure_hierarchical(self, patches, **kwargs):
                from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.hierarchical import measure
                class Scores:
                    def gate(self, p): return dict(s_villous=0, s_tubular=0, s_serrated=-1, logit_scale=1)
                    def conventional(self, p, scores): return 'villous' if p['patch_id']=='P1' else 'tubular'
                return measure(patches, Scores(), **kwargs)

        task = type("Task", (), {
            "task_id": "ASSESS_C01_C02",
            "assessment_route": "conch_zero_shot_all_patches",
            "assessment_spec": {
                "clue_id": "C01",
                "target_components": ["villous_architecture", "tubular_architecture"],
            },
            "provenance": {},
        })()
        result = AssessmentDescriptionDispatcher(
            ReviewerStage(), conch_client=ConchClient(),
        ).run(task, conch_patches=[{"patch_id":"P1", "image_path": "/tmp/P1.png"}, {"patch_id":"P2", "image_path": "/tmp/P2.png"}])
        self.assertEqual(result.to_dict()["assessment_type"], "COMPOSITIONAL_RATIO")
        self.assertEqual(result.counts["villous"], 1)
        self.assertEqual(result.counts["tubular"], 1)

    def test_ratio_retrieval_plan_cannot_fall_back_to_single_roi_tool(self):
        request = EvidenceRequestAdapter().from_stage2(Stage2PlanningResult(
            "case", 0, "state", "inv", "ready_for_retrieval", {
                "morphology_clues": [],
                "clue_assessment_specs": [],
            }, {"valid": True}, (),
        ))
        # Construct a request directly so the validator test is independent of
        # the full Stage 2 root contract.
        from adenoma_agent.agentflow.contracts.stages import MorphologyEvidenceRequest
        request = MorphologyEvidenceRequest(
            request_id="REQ_RATIO", case_id="case", origin="stage2_clue",
            objective="estimate composition", source_pointer="/morphology_clues/0",
            clue_id="C01", feature_name="architecture",
            retrieval_description="architecture", assessment_spec={
                "clue_id": "C01", "assessment_type": "COMPOSITIONAL_RATIO",
                "assessment_question": "ratio", "aggregation_policy": "representative_region_ratio",
                "minimum_regions": 3, "representative_sampling": True,
                "target_components": ["villous_architecture", "tubular_architecture"],
                "ratio_definition": "estimate ratio",
            },
        )
        plan = RetrievalPlan("PLAN", "case", 0, "ready_for_execution", ("REQ_RATIO",), (
            RetrievalOperation("OP", "candidate_roi_search", "REQ_RATIO", {"request_id": "REQ_RATIO"}),
        ))
        report = RetrievalPlanValidator(default_retrieval_tool_registry()).validate(plan, (request,))
        self.assertFalse(report["valid"])
        self.assertTrue(any("COMPOSITIONAL_RATIO" in error for error in report["errors"]))


if __name__ == "__main__":
    unittest.main()
