"""Offline unified contract and retry provenance regression checks."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from adenoma_agent.agentflow.contracts.dysplasia_planning import validate_dysplasia_plan
from adenoma_agent.agentflow.stages.stage2_planning import PlanningAgent
from adenoma_agent.agentflow.stages.stage2_planning.transport import RawPlanningCompletion
from test_agentflow_v2_llm_planning import ScriptedPlanningBackend, planning_input, valid_plan

ROOT = Path(__file__).resolve().parents[3]
PROMPT = ROOT / 'projects/agentflow/prompts/differential_diagnosis_planner_unified.md'
PROFILE = 'standard_colorectal_dysplasia_presence_v1'


def example():
    text = PROMPT.read_text()
    start = text.index('{', text.index('Use the following structure:'))
    return json.JSONDecoder().raw_decode(text[start:])[0]['dysplasia_assessment']


class UnifiedRetryTest(unittest.TestCase):
    def test_prompt_and_contract(self):
        text = PROMPT.read_text()
        self.assertGreaterEqual(text.count(PROFILE), 3)
        obj = example()
        self.assertEqual(validate_dysplasia_plan(obj), (True, None))
        for key, value in [('assessment_profile', None), ('assessment_profile', 'wrong'), ('required', False)]:
            bad = copy.deepcopy(obj)
            if value is None:
                bad.pop(key)
            else:
                bad[key] = value
            self.assertFalse(validate_dysplasia_plan(bad)[0])
        for i in range(1):
            bad = copy.deepcopy(obj)
            bad['assessment_targets'].pop(i)
            self.assertFalse(validate_dysplasia_plan(bad)[0], i)

    def run_retry(self, first, second):
        backend = ScriptedPlanningBackend([first, second])
        with tempfile.TemporaryDirectory() as directory:
            result = PlanningAgent(backend, prompt_path=PROMPT,
                require_dysplasia_assessment=True,
                require_standard_dysplasia_profile=True).plan(
                    planning_input(), case_id='offline', output_dir=directory)
            self.assertEqual(len(backend.calls), 2)
            self.assertEqual(backend.calls[0], backend.calls[1][:2])
            for index, attempt in enumerate(result.attempts):
                folder = Path(attempt['artifact_dir'])
                messages = json.loads((folder / 'request.json').read_text())['messages']
                metadata = json.loads((folder / 'metadata.json').read_text())
                self.assertEqual(messages, backend.calls[index])
                self.assertEqual(metadata['messages_sha256'], hashlib.sha256(
                    json.dumps(messages, ensure_ascii=False).encode()).hexdigest())
            raw = (Path(result.attempts[0]['artifact_dir']) / 'model_output.txt').read_text()
            self.assertEqual(raw, first.raw_text if isinstance(first, RawPlanningCompletion) else json.dumps(first, ensure_ascii=False) if isinstance(first, dict) else first)
            return result, backend.calls[1][-1]['content']

    def good(self):
        plan = valid_plan()
        plan['dysplasia_assessment'] = example()
        return plan

    def test_length_feedback_only_and_success(self):
        first = RawPlanningCompletion('{', finish_reason='length', metadata={'reasoning_content': 'SECRET'})
        result, feedback = self.run_retry(first, self.good())
        self.assertEqual(result.status, 'ready_for_retrieval')
        self.assertIn('finish_reason=length', feedback)
        self.assertNotIn('assessment_profile', feedback)
        self.assertNotIn('SECRET', feedback)

    def test_profile_is_no_longer_a_retry_trigger(self):
        missing = self.good()
        missing['dysplasia_assessment'].pop('assessment_profile')
        with tempfile.TemporaryDirectory() as directory:
            backend = ScriptedPlanningBackend([missing])
            result = PlanningAgent(backend, prompt_path=PROMPT, require_dysplasia_assessment=True).plan(
                planning_input(), case_id='offline', output_dir=directory)
            self.assertEqual(result.parsed_plan, missing)
            self.assertEqual(len(backend.calls), 1)

    def test_parse_feedback(self):
        result, feedback = self.run_retry('{', self.good())
        self.assertEqual(result.status, 'ready_for_retrieval')
        self.assertIn('Expecting', feedback)
        self.assertIn('one strict JSON object', feedback)
