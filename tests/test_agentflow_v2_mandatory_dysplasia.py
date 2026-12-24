import json
import tempfile
import unittest
from pathlib import Path

from adenoma_agent.agentflow.dysplasia import (
    DysplasiaAssessmentStore, MandatoryAssessmentTask, SCREENING_FEATURES,
    validate_task_registry,
)
from adenoma_agent.agentflow.orchestrator_v2 import AgentFlowV2Orchestrator, VirtualROICropper
from adenoma_agent.agentflow.planner import LegacyPlanningAgent as PlanningAgent
from adenoma_agent.agentflow.reviewer import (
    HttpReviewerBackend, ModelUnavailableError, ScriptedReviewerBackend,
)
from adenoma_agent.agentflow.roi_candidates import ManifestROICandidateBuilder
from adenoma_agent.agentflow.state import AgentState
from adenoma_agent.agentflow.chief import RuleBasedChiefAgent
from adenoma_agent.agentflow.dsmil import normalized_entropy
from test_agentflow_v2_runtime import _available_seed, _unavailable_seed, _manifest_row, _write_jsonl


def screening(baseline="present", low="present", high="absent", reactive="absent"):
    return dict(zip(SCREENING_FEATURES, (baseline, low, high, reactive)))


class BrokenPlanner(PlanningAgent):
    def plan(self, *args, **kwargs):
        raise RuntimeError("LLM omitted the mandatory task and Planning failed")


class MandatoryDysplasiaTest(unittest.TestCase):
    def run_case(self, root, response=None, planner=None, seed=None, max_actions=1, backend=None, chief_agent=None):
        manifest = _write_jsonl(root / "manifest.jsonl", [_manifest_row()])
        backend = backend or ScriptedReviewerBackend({
            "Q_MANDATORY_DYSPLASIA": [response or screening()],
        })
        orchestrator = AgentFlowV2Orchestrator(
            reviewer_backend=backend, planner=planner, cropper=VirtualROICropper(),
            max_actions=max_actions, require_contract_validator=True,
            chief_agent=chief_agent,
        )
        result = orchestrator.run(
            "case_001", manifest, output_dir=root / "run", slide_dimensions=(4096, 4096),
            dsmil_result=seed or _available_seed(),
        )
        return result, backend, orchestrator

    def accept(self, root, decision="accepted"):
        store = DysplasiaAssessmentStore("case_001", root / "run")
        row = store.task.observations[-1]
        return store.review(row["observation"]["observation_id"], decision, "test-reviewer", row["sha256"])

    def test_policy_cannot_be_disabled_by_configuration(self):
        for key in ("mandatory", "independent_of_top3", "requires_vlm_observation"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_task_registry({"dysplasia_screening": {key: False}})
        with self.assertRaises(ValueError):
            validate_task_registry({"dysplasia_screening": {"execution_stage": "stage_5"}})
        self.assertTrue(validate_task_registry()["mandatory"])

    def test_explicit_enabled_flag_can_disable_task_without_relaxing_contract(self):
        policy = validate_task_registry({"dysplasia_screening": {"enabled": False}})
        self.assertFalse(policy["enabled"])
        self.assertTrue(policy["mandatory"])
        self.assertTrue(policy["independent_of_top3"])
        self.assertTrue(policy["requires_vlm_observation"])

    def test_screening_precedes_planning_and_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, backend, _ = self.run_case(root)
            self.assertEqual(len(backend.requests), 1)
            request = backend.requests[0]
            self.assertEqual(request.question_id, "Q_MANDATORY_DYSPLASIA")
            self.assertEqual(request.primary_roi.scale, 20)
            self.assertEqual(request.context_views[0][1].scale, 10)
            self.assertNotIn("hypotheses", request.model_input)
            task = result.chief_decision.dysplasia_assessment
            self.assertEqual(task["workflow_status"], "completed")
            self.assertEqual(task["assessment_status"], "resolved")
            self.assertEqual(result.chief_decision.status, "uncertain")
            self.assertEqual(result.chief_decision.label_projection_status, "unavailable")
            self.assertTrue(any(row["dysplasia_role"] != "unresolved" for row in task["subtype_interpretations"]))
            self.assertTrue((root / "run/ledger/evidence.jsonl").exists())

    def test_planning_failure_does_not_skip_screening(self):
        with tempfile.TemporaryDirectory() as directory:
            result, backend, _ = self.run_case(Path(directory), planner=BrokenPlanner(), max_actions=2)
            self.assertEqual(len(backend.requests), 1)
            self.assertEqual(result.plans[-1].termination_status, "failure_stop")
            self.assertIn("Planning failed", result.plans[-1].priority_trace["planner_error"])
            self.assertEqual(result.chief_decision.dysplasia_assessment["workflow_status"], "completed")

    def test_adenoma_and_inflammatory_top3_also_execute_mandatory_screening(self):
        seed = _available_seed()
        seed["dsmil_prediction"] = {key: 0.0 for key in seed["dsmil_prediction"]}
        seed["dsmil_prediction"].update({"Tubular adenoma": 0.55, "Tubulovillous adenoma": 0.30, "Inflammatory": 0.15})
        seed["morphology_probabilities"] = {key: 0.0 for key in seed["morphology_probabilities"]}
        seed["morphology_probabilities"].update({"H_TA": 0.55, "H_TVA": 0.30, "H_INFLAMMATORY": 0.15})
        seed["dysplasia_candidate_scores"] = {key: 0.0 for key in seed["dysplasia_candidate_scores"]}
        seed["normalized_entropy"] = normalized_entropy(seed["morphology_probabilities"])
        for row, hypothesis_id in zip(seed["top3_morphology_hypotheses"], ("H_TA", "H_TVA", "H_INFLAMMATORY")):
            row.update(hypothesis_id=hypothesis_id, score=seed["morphology_probabilities"][hypothesis_id],
                       dysplasia_candidate_score=0.0, seed_id="SEED_" + hypothesis_id)
        with tempfile.TemporaryDirectory() as directory:
            result, backend, _ = self.run_case(Path(directory), seed=seed)
            self.assertEqual(backend.requests[0].question_id, "Q_MANDATORY_DYSPLASIA")
            self.assertEqual(result.chief_decision.dysplasia_assessment["workflow_status"], "completed")

    def test_unusable_view_gets_another_roi_without_manual_review(self):
        response = screening("not_evaluable", "not_evaluable", "not_evaluable", "not_evaluable")
        response["overall_evaluability"] = "not_evaluable"
        backend = ScriptedReviewerBackend({"Q_MANDATORY_DYSPLASIA": [response, screening()]})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, _, _ = self.run_case(root, backend=backend, max_actions=2)
            task = result.chief_decision.dysplasia_assessment
            self.assertEqual(len(task["observation_ids"]), 2)
            self.assertEqual(len(set(task["attempted_roi_ids"])), 2)
            store = DysplasiaAssessmentStore("case_001", root / "run")
            row = store.task.observations[-1]
            store.review(row["observation"]["observation_id"], "accepted", "reviewer", row["sha256"])
            self.assertEqual(store.task.assessment_status, "resolved")
            row = store.task.observations[0]
            store.review(row["observation"]["observation_id"], "accepted", "reviewer", row["sha256"])
            self.assertEqual(store.task.assessment_status, "resolved")

    def test_initialization_failure_still_has_task_observation_and_uncertain_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, backend, _ = self.run_case(root, seed=_unavailable_seed())
            self.assertEqual(len(backend.requests), 1)
            self.assertEqual(result.chief_decision.status, "uncertain")
            self.assertTrue((root / "run/initialization_result.json").exists())
            self.assertTrue(result.chief_decision.dysplasia_assessment["observation_ids"])

    def test_review_is_explicit_hash_bound_and_subtype_specific(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.run_case(root)
            store = DysplasiaAssessmentStore("case_001", root / "run")
            with self.assertRaises(ValueError):
                store.review(store.task.observation_ids[0], "accepted", "reviewer", "0" * 64)
            self.assertEqual(store.task.assessment_status, "resolved")
            task = self.accept(root)
            self.assertEqual(task.assessment_status, "resolved")
            ta = task.interpretation("H_TA")
            self.assertEqual(ta.neoplastic_dysplasia, "identified")
            self.assertEqual(ta.grade, "low_grade")
            self.assertEqual(ta.superimposed_high_grade, "not_identified_in_reviewed_tissue")
            self.assertEqual(ta.requirement, "intrinsic")
            self.assertTrue(task.ready_for("H_TA"))
            self.assertEqual(task.interpretation("H_SSL").grade, "not_applicable")
            self.assertTrue(task.ready_for("H_SSL"))
            self.assertFalse(task.ready_for("H_HP"))
            self.assertEqual(task.interpretation("H_USA").requirement, "required_for_classification")
            self.assertEqual(task.interpretation("H_TSA").requirement, "intrinsic")

    def test_negative_screen_is_not_intrinsic_dysplasia_by_candidate_name(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.run_case(root, screening("absent", "absent", "absent", "present"))
            task = self.accept(root)
            self.assertTrue(task.ready_for("H_HP"))
            for hypothesis_id in ("H_TA", "H_TVA", "H_TSA", "H_USA"):
                self.assertEqual(task.interpretation(hypothesis_id).classification_requirement_status, "not_satisfied")
                self.assertNotEqual(task.interpretation(hypothesis_id).dysplasia_role, "intrinsic")
                self.assertFalse(task.ready_for(hypothesis_id))

    def test_ssl_component_does_not_require_conventional_adenoma_grading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.run_case(root, screening("present", "uncertain", "absent", "absent"))
            task = self.accept(root)
            self.assertTrue(task.ready_for("H_SSL"))
            self.assertEqual(task.interpretation("H_SSL").grade, "not_applicable")
            self.assertFalse(task.ready_for("H_TA"))

    def test_tsa_intrinsic_morphology_and_additional_high_grade_are_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.run_case(root, screening("present", "absent", "absent", "absent"))
            task = self.accept(root)
            tsa = task.interpretation("H_TSA")
            self.assertTrue(task.ready_for("H_TSA"))
            self.assertEqual(tsa.neoplastic_dysplasia, "identified")
            self.assertEqual(tsa.grading_applicability, "superimposed_high_grade_assessment")
            self.assertEqual(tsa.superimposed_high_grade, "not_identified_in_reviewed_tissue")

    def test_uncertain_and_not_evaluable_are_not_negative(self):
        for status in ("uncertain", "not_evaluable"):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                response = screening(status, status, status, status)
                if status == "not_evaluable":
                    response["overall_evaluability"] = "not_evaluable"
                self.run_case(root, response)
                task = self.accept(root)
                self.assertIn(task.assessment_status, ("indeterminate", "not_evaluable"))
                self.assertFalse(task.ready_for("H_HP"))

    def test_replay_reuses_observations_and_reviewed_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, _, _ = self.run_case(root)
            task_id = first.chief_decision.dysplasia_assessment["task_id"]
            self.accept(root)
            unused_backend = ScriptedReviewerBackend({})
            second, _, _ = self.run_case(root, backend=unused_backend)
            self.assertEqual(unused_backend.requests, [])
            task = second.chief_decision.dysplasia_assessment
            self.assertEqual(task["task_id"], task_id)
            self.assertEqual(len(task["vlm_attempt_ids"]), 1)
            self.assertEqual(task["assessment_status"], "resolved")
            latest = json.loads((root / "run/state/latest.json").read_text())["state"]
            state = AgentState.from_dict(latest)
            self.assertEqual(state.dysplasia_assessment.task_id, task_id)
            self.assertIn("reviewer_evidence", (root / "run/ledger/evidence.jsonl").read_text())

    def test_verified_projection_does_not_override_incomplete_diagnostic_scope(self):
        definition = {
            "schema_version": "dysplasia_label_projection_v1",
            "review_status": "verified", "version": "fixture-label-definition-v1",
            "reviewed_by": "fixture-curator",
            "rules": [{
                "hypothesis_id": "H_SSL",
                "neoplastic_dysplasia": "not_identified_in_reviewed_tissue",
                "grade": "not_applicable", "final_label": "SSL",
            }],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            backend = ScriptedReviewerBackend({
                "Q_MANDATORY_DYSPLASIA": [screening("absent", "absent", "absent", "absent")],
                "Q_SSL_HP_CRYPT_BASE": [{
                    "serration_to_crypt_base": "present", "basal_crypt_dilation": "present",
                    "surface_limited_serration": "absent", "straight_crypt_bases": "absent",
                }],
            })
            chief = RuleBasedChiefAgent(dysplasia_label_projection=definition, require_reviewer_evidence=True)
            first, _, _ = self.run_case(root, backend=backend, max_actions=2, chief_agent=chief)
            self.assertEqual(first.chief_decision.status, "uncertain")
            self.assertTrue(any("scope" in reason.lower() for reason in first.chief_decision.unresolved_questions))
            self.accept(root)
            second, _, _ = self.run_case(root, backend=ScriptedReviewerBackend({}), max_actions=2, chief_agent=chief)
            self.assertEqual(second.chief_decision.status, "uncertain", second.chief_decision.unresolved_questions)
            self.assertTrue(any("scope" in reason.lower() for reason in second.chief_decision.unresolved_questions))
            self.assertEqual(second.chief_decision.label_projection_status, "compatible")
            self.assertEqual(second.chief_decision.label_projection_version, definition["version"])

    def test_zero_budget_and_unavailable_backend_block_final(self):
        with tempfile.TemporaryDirectory() as directory:
            result, backend, _ = self.run_case(Path(directory), max_actions=0)
            self.assertEqual(backend.requests, [])
            self.assertEqual(result.chief_decision.dysplasia_assessment["failure_reason"], "budget_exhausted")
        with tempfile.TemporaryDirectory() as directory:
            backend = ScriptedReviewerBackend({"Q_MANDATORY_DYSPLASIA": [ModelUnavailableError("offline")]})
            result, _, _ = self.run_case(Path(directory), backend=backend)
            self.assertEqual(result.chief_decision.dysplasia_assessment["workflow_status"], "failed")
            self.assertEqual(result.chief_decision.status, "uncertain")

    def test_no_20x_roi_is_explicitly_blocked(self):
        class NoCytologyBuilder(ManifestROICandidateBuilder):
            def build(self, *args, **kwargs):
                return [roi for roi in super().build(*args, **kwargs) if roi.scale != 20]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _write_jsonl(root / "manifest.jsonl", [_manifest_row()])
            backend = ScriptedReviewerBackend({})
            result = AgentFlowV2Orchestrator(
                roi_builder=NoCytologyBuilder(), reviewer_backend=backend,
                max_actions=1, cropper=VirtualROICropper(),
            ).run("case_001", manifest, dsmil_result=_available_seed(), output_dir=root / "run")
            self.assertEqual(result.chief_decision.status, "uncertain")
            self.assertEqual(result.chief_decision.dysplasia_assessment["workflow_status"], "blocked")
            self.assertEqual(result.chief_decision.dysplasia_assessment["failure_reason"], "no_evaluable_20x_roi_with_10x_context")

    def test_raw_http_output_is_saved_before_strict_parse_and_no_repair(self):
        raw = '```json\n{"not_a_valid_observation": true}\n```\n'
        class Response:
            content = json.dumps({"text": raw}).encode("utf-8")
            def raise_for_status(self):
                pass
            def json(self):
                return {"text": raw}
        class Session:
            calls = 0
            def post(self, *args, **kwargs):
                self.calls += 1
                return Response()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = Session()
            backend = HttpReviewerBackend("http://fixture/predict", session=session)
            result, _, _ = self.run_case(root, backend=backend)
            self.assertEqual(session.calls, 1)
            outputs = list((root / "run/assessments/dysplasia").glob('*/model_output.txt'))
            self.assertEqual(len(outputs), 1)
            self.assertEqual(outputs[0].read_bytes(), raw.encode("utf-8"))
            self.assertEqual(result.chief_decision.dysplasia_assessment["workflow_status"], "failed")

    def test_completed_task_cannot_be_created_from_only_a_plan(self):
        with self.assertRaises(ValueError):
            MandatoryAssessmentTask("DYS_X", "case", workflow_status="completed")


if __name__ == '__main__':
    unittest.main()
