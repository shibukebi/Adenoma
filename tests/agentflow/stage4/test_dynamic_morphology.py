import hashlib
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from PIL import Image

from adenoma_agent.agentflow.contracts.domain import ReviewerAction
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import (
    ReviewerContractError, build_reviewer_request, default_reviewer_registry,
)
from agentflow.fixtures import stage_case


class DynamicMorphologyReviewerTest(unittest.TestCase):
    def test_unregistered_target_uses_dynamic_contract_and_neutral_prompt_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / 'roi.png'
            Image.new('RGB', (16, 16), 'pink').save(image)
            runtime, state, _ledger, plan, candidates, _retrieval = stage_case(root, 'legacy')
            base = next(item for item in candidates if item.scale == 5.0)
            roi = replace(base, allowed_reviewers=('SerratedArchitectureReviewer',), image_path=str(image), image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(), pixel_dimensions=(16, 16))
            action = ReviewerAction(
                'A_DYNAMIC', 'Q_DYNAMIC', 'SerratedArchitectureReviewer',
                'free_morphology_observation', roi.roi_id, roi.scale,
                ('unregistered_architecture_feature',),
                'Assess lateral crypt growth', 1.0, {},
            )
            request = build_reviewer_request(
                state.state_id, plan.plan_id, action, None, roi,
                default_reviewer_registry(), clue_id='C_DYNAMIC',
                observation_goal='Assess lateral crypt growth',
                morphological_definition='Crypt bases extend laterally within intact mucosa.',
            )
            self.assertEqual(request.model_input['observation_mode'], 'dynamic_morphology')
            self.assertEqual(request.model_input['clue_id'], 'C_DYNAMIC')
            self.assertEqual(request.target_features, ('unregistered_architecture_feature',))

    def test_dynamic_request_rejects_missing_definition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime, state, _ledger, plan, candidates, _retrieval = stage_case(root, 'legacy')
            roi = replace(next(item for item in candidates if item.scale == 5.0), allowed_reviewers=('SerratedArchitectureReviewer',))
            action = ReviewerAction(
                'A_DYNAMIC', 'Q_DYNAMIC', 'SerratedArchitectureReviewer',
                'free_morphology_observation', roi.roi_id, roi.scale,
                ('unregistered_architecture_feature',), 'Assess morphology', 1.0, {},
            )
            with self.assertRaises(ReviewerContractError):
                build_reviewer_request(state.state_id, plan.plan_id, action, None, roi,
                                       default_reviewer_registry(), clue_id='C_DYNAMIC',
                                       observation_goal='Assess morphology',
                                       morphological_definition='')
