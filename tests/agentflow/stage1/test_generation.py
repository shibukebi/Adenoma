import unittest
from unittest.mock import patch
from adenoma_agent.agentflow.stages.stage1_hypothesis import HypothesisGenerationStage
from test_agentflow_v2_runtime import _available_seed, _unavailable_seed


class HypothesisStageTest(unittest.TestCase):
    def test_default_initialization_has_no_planning_templates_or_evidence(self):
        result = HypothesisGenerationStage().run('case_001', None, dsmil_result=_available_seed())
        self.assertEqual(result.status, 'initialized', result.failure_reason)
        self.assertEqual(len(result.state.hypotheses), 11)
        self.assertEqual(result.state.candidate_hypothesis_ids, ('H_HP', 'H_SSL', 'H_SSLD'))
        self.assertFalse(result.state.discriminators)
        self.assertFalse(result.state.evidence_history)
        self.assertTrue(all(h.evidence_score == 0 for h in result.state.hypotheses))

    def test_stage1_does_not_require_stage5_engine(self):
        with patch('adenoma_agent.agentflow.stages.stage5_evidence.engine.EvidenceEngine.initialize_state', side_effect=AssertionError('cross-stage call')):
            self.assertEqual(HypothesisGenerationStage().run('case_001', None, dsmil_result=_available_seed()).status, 'initialized')

    def test_unavailable_is_an_explicit_result_without_invented_top3(self):
        result = HypothesisGenerationStage().run('case_001', None, dsmil_result=_unavailable_seed())
        self.assertEqual(result.status, 'failed')
        self.assertIsNone(result.state)
        self.assertTrue(result.failure_reason)
