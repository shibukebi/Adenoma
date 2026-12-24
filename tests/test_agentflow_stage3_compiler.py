import copy
import json
import tempfile
import unittest
from pathlib import Path

from adenoma_agent.agentflow.contracts.stages import MorphologyEvidenceRequest
from adenoma_agent.agentflow.stages.stage3_retrieval.compiler import (
    MorphologyTaskCompiler,
    RawRetrievalCompletion,
    UnavailableRetrievalCompilerBackend,
    compile_assessment,
)
from adenoma_agent.agentflow.stages.stage3_retrieval.scheduler import RetrievalScheduler
from adenoma_agent.agentflow.stages.stage3_retrieval.tools import (
    RetrievalToolRegistry,
    RetrievalToolSpec,
    default_retrieval_tool_registry,
)


class _Backend(object):
    def generate(self, messages, request_id, artifact_dir, generation_config):
        payload = json.loads(messages[1]["content"])
        evidence_request = payload["evidence_requests"][0]["request_id"]
        return RawRetrievalCompletion(json.dumps({
            "plan_id": "RP1",
            "status": "ready_for_execution",
            "request_ids": [evidence_request],
            "rationale": "Use the registered candidate search capability.",
            "limitations": [],
            "operations": [{
                "operation_id": "OP1",
                "tool_name": "candidate_roi_search",
                "request_id": evidence_request,
                "parameters": {"request_id": evidence_request, "scales": [5]},
                "depends_on": [],
                "priority": 0.8,
                "expected_artifacts": ["roi_reference"],
            }],
        }), finish_reason="stop")


class Stage3CompilerTest(unittest.TestCase):
    def test_assessment_router_resolves_protocol_capability(self):
        registry = default_retrieval_tool_registry()
        self.assertEqual(
            compile_assessment({"assessment_type": "FOCAL_PRESENCE"}, registry).name,
            "mucosa_aware_roi_sampling",
        )
        self.assertEqual(
            compile_assessment({"assessment_type": "COMPOSITIONAL_RATIO"}, registry).name,
            "conch_zero_shot_all_patches",
        )

    def request(self):
        return MorphologyEvidenceRequest(
            "REQ1", "case1", "stage2_clue", "inspect the requested morphology",
            "/morphology_clues/0", clue_id="C01", feature_name="free-form feature",
            retrieval_description="visible crypt architecture in intact tissue",
            supports_if_present=("SSL",), opposes_if_present=("HP",),
            observation_requirements={"recommended_magnification":[5]},
        )

    def test_compilation_preserves_request_and_scheduler_executes_registry_tool(self):
        request = self.request()
        registry = default_retrieval_tool_registry(
            roi_handler=lambda **kwargs: {"roi_id": "ROI1", "source": "candidate_pool"}
        )
        original = copy.deepcopy(request.to_dict())
        with tempfile.TemporaryDirectory() as directory:
            compilation = MorphologyTaskCompiler(_Backend(), registry=registry).compile(
                [request], case_id="case1", output_dir=directory,
            )
            self.assertEqual(compilation.plan.status, "ready_for_execution")
            self.assertEqual(request.to_dict(), original)
            execution = RetrievalScheduler(registry).execute(
                compilation.plan, output_dir=directory,
            )
            self.assertEqual(execution.status, "completed")
            self.assertEqual(execution.results[0].status, "completed")
            self.assertTrue(Path(execution.trace_ref).exists())

    def test_unknown_tool_is_rejected_without_fallback(self):
        registry = RetrievalToolRegistry((RetrievalToolSpec("known", ("request_id",), handler=lambda **kwargs: {}),))
        backend = _Backend()
        backend.generate = lambda messages, request_id, artifact_dir, generation_config: RawRetrievalCompletion(json.dumps({
            "plan_id": "RP1", "status": "ready_for_execution", "request_ids": ["REQ1"],
            "operations": [{
                "operation_id": "OP1", "tool_name": "unknown", "request_id": "REQ1",
                "parameters": {"request_id": "REQ1"}, "depends_on": [], "priority": 0.5,
            }],
        }), finish_reason="stop")
        with tempfile.TemporaryDirectory() as directory:
            result = MorphologyTaskCompiler(backend, registry=registry).compile(
                [self.request()], case_id="case1", output_dir=directory,
            )
            self.assertEqual(result.plan.status, "failed")
            self.assertFalse(result.validation["valid"])

    def test_unavailable_backend_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            result = MorphologyTaskCompiler(
                UnavailableRetrievalCompilerBackend(), registry=RetrievalToolRegistry(),
            ).compile([self.request()], case_id="case1", output_dir=directory)
            self.assertEqual(result.plan.status, "failed")
            self.assertTrue(result.validation["errors"])


if __name__ == "__main__":
    unittest.main()
