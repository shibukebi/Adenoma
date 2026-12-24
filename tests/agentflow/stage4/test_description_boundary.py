import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from adenoma_agent.agentflow.stages.stage4_description import HttpReviewerBackend, ScriptedReviewerBackend
from agentflow.fixtures import stage_case


class DescriptionBoundaryTest(unittest.TestCase):
    def test_observation_does_not_write_case_evidence(self):
        backend = ScriptedReviewerBackend({'Q_SSL_HP_CRYPT_BASE': [{'default': 'present'}]})
        with tempfile.TemporaryDirectory() as directory:
            runtime, state, ledger, _, _, retrieval = stage_case(Path(directory), backend=backend)
            with patch.object(ledger, 'append_many', side_effect=AssertionError('Stage 4 wrote evidence')):
                result = runtime.stage4.run(retrieval).results[0]
            self.assertIsNotNone(result.observation)
            self.assertEqual(result.review_status, 'pending')
            self.assertFalse(ledger.snapshot().records)
            model_input = result.request.model_input
            for field in ('hypotheses', 'ranking_score', 'supports_if_present', 'opposes_if_present'):
                self.assertNotIn(field, json.dumps(model_input))

    def test_invalid_http_text_is_durable_before_validation_without_repair(self):
        raw = '  {"incomplete": true}\n'
        class Response:
            content = json.dumps({'text': raw}).encode()
            def raise_for_status(self): pass
            def json(self): return {'text': raw}
        class Session:
            calls = 0
            def post(self, *args, **kwargs):
                self.calls += 1
                return Response()
        session = Session()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime, _, ledger, _, _, retrieval = stage_case(root, backend=HttpReviewerBackend('http://fixture/predict', session=session))
            runtime.stage4.output_dir = root / 'run'
            result = runtime.stage4.run(retrieval).results[0]
            self.assertIsNone(result.observation)
            self.assertFalse(result.repair_attempted)
            self.assertEqual(session.calls, 1)
            files = list((root / 'run/reviewers/raw').rglob('model_output.txt'))
            self.assertEqual(len(files), 1)
            self.assertEqual(files[0].read_bytes(), raw.encode())
            self.assertEqual((files[0].parent / 'response.body').read_bytes(), Response.content)
            self.assertFalse(ledger.snapshot().records)

    def test_request_persistence_failure_prevents_backend_call(self):
        backend = ScriptedReviewerBackend({'Q_SSL_HP_CRYPT_BASE': [{'default': 'present'}]})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime, _, _, _, _, retrieval = stage_case(root, backend=backend)
            runtime.stage4.output_dir = root / 'run'
            with patch('adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.service._append', side_effect=OSError('disk full')):
                with self.assertRaises(OSError): runtime.stage4.run(retrieval)
            self.assertFalse(backend.requests)

    def test_repeated_request_keeps_each_invocation_without_overwriting(self):
        backend = ScriptedReviewerBackend({'Q_SSL_HP_CRYPT_BASE': [{'default': 'present'}, {'default': 'absent'}]})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime, _, _, _, _, retrieval = stage_case(root, backend=backend)
            runtime.stage4.output_dir = root / 'run'
            first = runtime.stage4.run(retrieval).results[0]
            first_path = Path(first.artifacts['artifact_dir']) / 'returned_observation.json'
            original = first_path.read_bytes()
            second = runtime.stage4.run(retrieval).results[0]
            self.assertNotEqual(second.artifacts['artifact_dir'], first.artifacts['artifact_dir'])
            self.assertEqual(first_path.read_bytes(), original)
