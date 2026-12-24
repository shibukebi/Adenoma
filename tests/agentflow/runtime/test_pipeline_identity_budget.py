import tempfile
import unittest
from pathlib import Path

from adenoma_agent.agentflow.contracts.domain import ReviewerAction
from adenoma_agent.agentflow.contracts.pipeline import PIPELINE_DYSPLASIA, PIPELINE_MORPHOLOGY
from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
from adenoma_agent.agentflow.stages.stage3_retrieval.cropper import VirtualROICropper
from adenoma_agent.agentflow.stages.stage4_description import ScriptedReviewerBackend
from agentflow.fixtures import _available_seed, _manifest_row, _write_jsonl
from test_agentflow_v2_runtime import _available_seed as runtime_seed


class IdentityBudgetTest(unittest.TestCase):
    def test_pipeline_identity_is_contract_based_and_reviewer_name_is_shared(self):
        from adenoma_agent.agentflow.contracts.tasks import MandatoryAssessmentTask

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = AgentFlowV2Orchestrator(cropper=VirtualROICropper(), reviewer_backend=ScriptedReviewerBackend({}))
            candidates = runtime.roi_builder.build(
                _write_jsonl(root / 'manifest.jsonl', [_manifest_row()]),
                slide_dimensions=(4096, 4096), case_id='case_001',
            )
            roi = next(item for item in candidates if item.scale == 20)
            parent = next(item for item in candidates if item.roi_id == roi.metadata['parent_roi_id'])
            dysplasia_task = runtime.stage3.prepare_mandatory(
                MandatoryAssessmentTask('DYS_CASE', 'case_001'), roi, parent, 'ATTEMPT_01',
            ).tasks[0]
            self.assertEqual(dysplasia_task.action.reviewer_id, 'DysplasiaReviewer')
            self.assertEqual(dysplasia_task.pipeline_id, PIPELINE_DYSPLASIA)
            self.assertEqual(dysplasia_task.assessment_id, 'DYS_CASE')
            self.assertEqual(dysplasia_task.task_profile, 'mandatory_dysplasia_screening')

            subtype_roi = next(item for item in candidates if item.scale == 20)
            subtype_action = ReviewerAction(
                'A_SUBTYPE', 'Q_SUBTYPE', 'DysplasiaReviewer', 'subtype_cytology_differential',
                subtype_roi.roi_id, 20, ('nuclear_stratification',), 'Subtype cytology', 1, {},
            )
            plan = type('Plan', (), {
                'stop': False, 'selected_actions': (subtype_action,), 'selected_question': None,
                'plan_id': 'P', 'snapshot_id': 'S', 'priority_trace': {
                    'selected_action_traces': [{'action_id': 'A_SUBTYPE', 'stage2_clue_id': 'C01'}],
                }, 'unexecuted': (),
            })()
            # Use the real task constructor through a minimal retrieval plan only
            # to verify the identity projection; reviewer name remains identical.
            from adenoma_agent.agentflow.contracts.stages import ObservationTask
            task = ObservationTask(
                'A_SUBTYPE', 'case_001', 0, 'llm_plan', 'P', 'S', subtype_action,
                subtype_roi, task_profile='subtype_cytology_differential',
            )
            self.assertEqual(task.pipeline_id, PIPELINE_MORPHOLOGY)
            self.assertEqual(task.assessment_id, None)

    def test_split_budgets_allow_morphology_after_one_dysplasia_action(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _write_jsonl(root / 'manifest.jsonl', [_manifest_row()])
            reviewer = ScriptedReviewerBackend({'Q_MANDATORY_DYSPLASIA': [{'default': 'uncertain'}]})
            runtime = AgentFlowV2Orchestrator(
                cropper=VirtualROICropper(), reviewer_backend=reviewer,
                morphology_max_actions=1, dysplasia_max_actions=1,
                max_planning_rounds=2,
                task_registry={'dysplasia_screening': {'enabled': True, 'mandatory': True,
                    'independent_of_top3': True, 'execution_stage': 'stage_3',
                    'requires_vlm_observation': True}},
            )
            result = runtime.run('case_001', manifest, dsmil_result=runtime_seed(), output_dir=root / 'run')
            state = __import__('adenoma_agent.agentflow.storage.state', fromlist=['StateStore']).StateStore.for_output_dir(
                'case_001', root / 'run', replay=True,
            ).latest
            budget = state.budget
            self.assertEqual(budget['morphology_max_actions'], 1)
            self.assertEqual(budget['dysplasia_max_actions'], 1)
            self.assertEqual(budget['dysplasia_actions_used'], 0)
            self.assertIn('morphology_actions_used', budget)
            self.assertIn('planning_rounds_used', budget)
            self.assertIsNone(runtime.last_dysplasia_assessment)
            self.assertFalse(any(r.question_id=='Q_MANDATORY_DYSPLASIA' for r in reviewer.requests))
            self.assertLessEqual(budget['morphology_actions_used'],1)
            self.assertEqual(runtime.max_planning_rounds,1)


if __name__ == '__main__':
    unittest.main()
