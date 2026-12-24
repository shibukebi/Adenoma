import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from adenoma_agent.agentflow.contracts.domain import PlanDecision, ReviewerAction
from agentflow.fixtures import stage_case
from adenoma_agent.agentflow.stages.stage3_retrieval.selection import roi_supports_question


class RetrievalBoundaryTest(unittest.TestCase):
    def test_plan_decision_normalizes_single_action_and_batch_projection(self):
        action_a = ReviewerAction('A', 'Q_A', 'SerratedArchitectureReviewer', 'ssl_hp_discrimination',
                                  'ROI_A', 5, ('basal_crypt_dilation',), 'A', 1, {})
        action_b = ReviewerAction('B', 'Q_B', 'SerratedArchitectureReviewer', 'ssl_hp_discrimination',
                                  'ROI_B', 5, ('surface_limited_serration',), 'B', 1, {})
        single = PlanDecision('P1', 'S1', 'invoke_reviewer', (), None, action_a, False, None)
        self.assertEqual(single.selected_actions, (action_a,))
        batch = PlanDecision('P2', 'S1', 'invoke_reviewer', (), None, None, False, None,
                             selected_actions=(action_a, action_b))
        self.assertIs(batch.selected_action, action_a)
        self.assertEqual(batch.selected_actions, (action_a, action_b))

    def test_stage3_prepares_all_selected_actions_in_one_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime, state, ledger, plan, candidates, _ = stage_case(Path(directory))
            first = plan.selected_action
            second = ReviewerAction('ACTION_BATCH_2', 'Q_CLUE_C02', first.reviewer_id,
                                    first.task_profile, first.roi_id, first.scale,
                                    first.target_features, 'Second batch clue', 1, {})
            batch_plan = PlanDecision(
                'PLAN_BATCH', ledger.snapshot().snapshot_id, 'invoke_reviewer', (), None, first, False, None,
                input_state_id=state.state_id, selected_actions=(first, second),
                priority_trace={
                    'stage2_clue_ids': ['C01', 'C02'],
                    'selected_action_traces': [
                        {'action_id': first.action_id, 'stage2_clue_id': 'C01'},
                        {'action_id': second.action_id, 'stage2_clue_id': 'C02'},
                    ],
                },
            )
            retrieval = runtime.stage3.run(batch_plan, case_id=state.case_id, round_id=0,
                                           candidates=candidates, origin='legacy')
            self.assertEqual(len(retrieval.tasks), 2)
            self.assertEqual([task.action.action_id for task in retrieval.tasks], [first.action_id, second.action_id])
            self.assertEqual([task.provenance['stage2_clue_id'] for task in retrieval.tasks], ['C01', 'C02'])
    def test_candidate_features_are_advisory_for_current_reviewer_route(self):
        question = SimpleNamespace(allowed_scales=(5.0,), reviewer_id='ConventionalArchitectureReviewer')
        roi = SimpleNamespace(scale=5.0, allowed_reviewers=('ConventionalArchitectureReviewer',), candidate_features=('villous_component_present',))
        self.assertTrue(roi_supports_question(question, roi, ('tubular_architecture', 'villous_component_present')))
        self.assertFalse(roi_supports_question(
            question, roi, ('tubular_architecture', 'villous_component_present'), strict_feature_match=True
        ))

    def test_pending_observation_is_not_retrieved_again_as_new_work(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime, state, ledger, plan, candidates, retrieval = stage_case(Path(directory))
            action = plan.selected_action
            history = ({'roi_id': action.roi_id, 'reviewer': action.reviewer_id,
                        'task_profile': action.task_profile, 'target_features': list(action.target_features),
                        'review_status': 'pending'},)
            repeated = runtime.stage3.run(plan, case_id=state.case_id, round_id=1, candidates=candidates, history=history)
            self.assertFalse(repeated.tasks)
            self.assertEqual(repeated.unexecuted[0]['reason'], 'already_observed_pending_review')
            self.assertFalse(ledger.snapshot().records)

    def test_roi_preparation_is_reused_without_duplicate_crop(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime, _, _, plan, candidates, retrieval = stage_case(Path(directory))
            first = retrieval.tasks[0].primary_roi
            crops_before = len(runtime.cropper.crops)
            self.assertIs(runtime.stage3.preparer.prepare(first), first)
            self.assertEqual(len(runtime.cropper.crops), crops_before)
            self.assertTrue(first.image_sha256)
            self.assertEqual(first.metadata['image_hash_scope'], 'reference_only_synthetic')

    def test_mandatory_task_has_system_identity_and_real_parent_context(self):
        from adenoma_agent.agentflow.contracts.tasks import MandatoryAssessmentTask
        with tempfile.TemporaryDirectory() as directory:
            runtime, *_rest, candidates, retrieval = stage_case(Path(directory))
            roi, parent = runtime.stage3.mandatory_candidates(candidates)[0]
            task = runtime.stage3.prepare_mandatory(MandatoryAssessmentTask('DYS_CASE', 'case_001'), roi, parent, 'ATTEMPT_01').tasks[0]
            self.assertEqual(task.origin, 'system_mandatory')
            self.assertNotIn('stage2_clue_id', task.provenance)
            self.assertEqual(task.context_views[0][1].roi_id, parent.roi_id)
            self.assertEqual(task.primary_roi.scale, 20)
