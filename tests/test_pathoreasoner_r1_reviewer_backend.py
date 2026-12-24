import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from adenoma_agent.agentflow.stages.stage4_description.reviewer import PathoReasonerR1ReviewerBackend


class PathoReasonerR1BackendTest(unittest.TestCase):
    def test_local_runner_preserves_raw_output_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "roi.png"
            image.write_bytes(b"fixture")
            artifacts = Path(directory) / "attempt"
            backend = PathoReasonerR1ReviewerBackend(
                "/env/bin/python", "/runner.py", model_id="local/pathoreasoner", cuda_visible_devices="0"
            )
            request = SimpleNamespace(model_input={
                "primary_roi": {"image_ref": str(image)}, "context_views": [],
            })
            with patch(
                "adenoma_agent.agentflow.stages.stage4_description.reviewer.run_command",
                return_value={"returncode": 0, "stdout": '{"schema_version":"reviewer_observation_v1"}', "stderr": "", "latency_ms": 12},
            ) as run:
                raw, metadata = backend._call(request, "return JSON", artifacts)
            self.assertIn("schema_version", raw)
            self.assertEqual(metadata["backend"], "patho_r1_3b_local")
            self.assertTrue((artifacts / "model_output.txt").exists())
            self.assertIn("/env/bin/python", str(run.call_args))
            self.assertIn("--model-id", run.call_args[0][0])


if __name__ == "__main__":
    unittest.main()
