import tempfile
import time
import unittest
from pathlib import Path

from adenoma_agent.agentflow.runtime.service import (
    AgentFlowRunRequest,
    AgentFlowService,
    PlanningServiceRequest,
    create_app,
)
from adenoma_agent.agentflow.stages.stage2_planning.transport import RawPlanningCompletion


class _PlanningBackend:
    def generate(self, messages, request_id, artifact_dir, generation_config):
        (Path(artifact_dir) / "model_output.txt").write_text('{"status":"ok"}', encoding="utf-8")
        return RawPlanningCompletion(
            raw_text='{"status":"ok"}',
            answer_span=(0, len('{"status":"ok"}')),
            model_id="fixture-planner",
            model_version="fixture-v1",
            finish_reason="stop",
            usage={"completion_tokens": 1},
            metadata={"answer_derivation": "fixture"},
        )


class AgentFlowServiceTest(unittest.TestCase):
    def test_request_requires_one_manifest_source(self):
        request = AgentFlowRunRequest(case_id="case_001", five_x_manifest="manifest.jsonl")
        request.validate_sources()
        with self.assertRaises(ValueError):
            AgentFlowRunRequest(
                case_id="case_001",
                five_x_manifest="manifest.jsonl",
                mucosa_output_dir="mucosa",
            ).validate_sources()
        with self.assertRaises(ValueError):
            AgentFlowRunRequest(case_id="case_001").validate_sources()

    def test_raw_planning_contract_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            service = AgentFlowService(output_root=directory, planning_backend=_PlanningBackend())
            payload = service.planning(
                PlanningServiceRequest(
                    request_id="request-001",
                    messages=[{"role": "user", "content": "plan"}],
                )
            )
            self.assertEqual(payload["service_contract"], "planning_raw_v1")
            self.assertFalse(payload["normalization_applied"])
            self.assertFalse(payload["fallback_used"])
            self.assertEqual(payload["raw_text"], payload["answer_text"])
            service.close()

    def test_failed_run_is_observable_without_blocking_submit(self):
        with tempfile.TemporaryDirectory() as directory:
            service = AgentFlowService(output_root=directory)
            started = time.monotonic()
            job = service.submit(
                AgentFlowRunRequest(
                    case_id="case_001",
                    five_x_manifest=str(Path(directory) / "missing.jsonl"),
                    reviewer_backend="unavailable",
                )
            )
            self.assertLess(time.monotonic() - started, 1.0)
            for _ in range(50):
                if job.status == "failed":
                    break
                time.sleep(0.02)
            self.assertEqual(job.status, "failed")
            self.assertIn("native group-capable backend", job.error)  # New default rejects unavailable/legacy backends before retrieval.
            service.close()

    def test_app_exposes_control_plane_routes(self):
        with tempfile.TemporaryDirectory() as directory:
            service = AgentFlowService(output_root=directory, planning_backend=_PlanningBackend())
            app = create_app(service=service)
            paths = {route.path for route in app.routes}
            self.assertIn("/healthz", paths)
            self.assertIn("/v1/planning", paths)
            self.assertIn("/v1/runs", paths)
            self.assertIn("/v1/runs/{run_id}", paths)
            service.close()


if __name__ == "__main__":
    unittest.main()
