"""Offline unified executor contracts; no model calls."""
import hashlib
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from PIL import Image
from agentflow.fixtures import stage_case
from adenoma_agent.agentflow.contracts.domain import ReviewerAction
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import (
    build_reviewer_request, default_reviewer_registry, ReviewerContractError,
    _reviewer_observation_from_payload, MORPHOLOGY_ALIASES,
)


class UnifiedMorphologyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        runtime, self.state, ledger, self.plan, candidates, retrieval = stage_case(root, 'legacy')
        image = root / 'crop.png'
        Image.new('RGB', (16, 16), 'pink').save(image)
        self.roi = replace(next(r for r in candidates if r.scale == 5),
                           allowed_reviewers=('SerratedArchitectureReviewer',), image_path=str(image),
                           image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(), pixel_dimensions=(16,16))
        self.registry = default_reviewer_registry()
        self.action = ReviewerAction('UNIFIED', 'Q', 'MorphologyReviewer', 'free_morphology_observation',
                                    self.roi.roi_id, 5, ('brand_new_target',), 'Determine presence', 1, {})
        self.requirements = dict(requested_scales=[5], anatomical_context='Intact crypt bases',
                                 context_requirements=[], stage2_clue_pointer='/morphology_clues/0',
                                 source_target_features=['brand_new_target'])

    def request(self, **changes):
        args = dict(clue_id='C01', observation_goal='Determine whether lateral branching is present',
                    morphological_definition='Lateral crypt branches within intact mucosa',
                    task_requirements=self.requirements)
        args.update(changes)
        return build_reviewer_request(self.state.state_id, self.plan.plan_id, self.action, None,
                                      self.roi, self.registry, **args)

    def test_new_target_and_source_requirements(self):
        r = self.request()
        self.assertEqual(r.reviewer_id, 'MorphologyReviewer')
        self.assertEqual(r.model_input['task_requirements'], self.requirements)
        self.assertNotIn('supports_if_present', r.model_input)
        self.assertEqual(r.prompt_id, 'morphology_reviewer')

    def test_scale_failure(self):
        with self.assertRaises(ReviewerContractError):
            self.request(task_requirements=dict(self.requirements, requested_scales=[20]))

    def test_context_failure(self):
        with self.assertRaises(ReviewerContractError):
            self.request(task_requirements=dict(self.requirements, context_requirements=[
                dict(view_role='parent_architecture', allowed_magnifications=[10])]))

    def test_unauthorized_roi(self):
        self.roi = replace(self.roi, allowed_reviewers=('QualityMucosaReviewer',))
        with self.assertRaises(ReviewerContractError): self.request()

    def test_no_image(self):
        self.roi = replace(self.roi, image_path=None)
        with self.assertRaises(ReviewerContractError): self.request()

    def test_missing_output_not_repaired(self):
        with self.assertRaises(ReviewerContractError):
            _reviewer_observation_from_payload({'quality': {}}, self.request())

    def test_legacy_dynamic_aliases_share_one_capability(self):
        for name in MORPHOLOGY_ALIASES:
            self.assertIs(self.registry.profile(name, 'free_morphology_observation'),
                          self.registry.profile('MorphologyReviewer', 'free_morphology_observation'))

    def test_target_mismatch_rejected(self):
        with self.assertRaises(ReviewerContractError):
            self.request(task_requirements=dict(self.requirements, source_target_features=['basal_crypt_dilation']))

    def test_missing_corrupt_and_changed_image_rejected(self):
        original = self.roi
        for changes in ({'image_path': '/missing/crop.png'}, {'image_sha256': None},
                        {'image_sha256': '0' * 64}, {'pixel_dimensions': (32,32)}):
            with self.subTest(changes=changes):
                self.roi = replace(original, **changes)
                with self.assertRaises(ReviewerContractError): self.request()
        self.roi = original
        Path(self.roi.image_path).write_bytes(b'not an image')
        self.roi = replace(self.roi, image_sha256=hashlib.sha256(b'not an image').hexdigest())
        with self.assertRaises(ReviewerContractError): self.request()

    def test_local_backend_rejects_context_before_execution(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import PathoReasonerR1ReviewerBackend
        backend = PathoReasonerR1ReviewerBackend('/unused/python', '/unused/runner')
        request = SimpleNamespace(model_input={'primary_roi': {'image_ref': self.roi.image_path},
            'context_views': [{'roi': {'image_ref': self.roi.image_path}}]})
        with patch('adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer.run_command') as run:
            with self.assertRaises(ReviewerContractError): backend._call(request, 'observe')
            run.assert_not_called()

    def test_context_spatial_relation_and_qc(self):
        from adenoma_agent.agentflow.stages.stage3_retrieval.cropper import context_matches
        primary = replace(self.roi, level0_bbox=(100,100,200,200), metadata={'parent_roi_id': 'P'})
        parent = replace(self.roi, roi_id='P', scale=2.5, level0_bbox=(0,0,300,300), metadata={'roi_qc_status':'pass'})
        self.assertTrue(context_matches(primary, parent, 'parent_architecture'))
        self.assertFalse(context_matches(primary, replace(parent, level0_bbox=(400,400,700,700)), 'parent_architecture'))
        self.assertFalse(context_matches(primary, replace(parent, metadata={'roi_qc_status':'fail'}), 'parent'))
        adjacent = replace(parent, roi_id='N', level0_bbox=(200,100,300,200))
        self.assertTrue(context_matches(primary, adjacent, 'adjacent_mucosa'))
        self.assertFalse(context_matches(primary, replace(adjacent, level0_bbox=(400,100,500,200)), 'adjacent_mucosa'))

    def test_output_diagnoses_rejected_in_all_text_fields(self):
        from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import ScriptedReviewerBackend
        request = self.request()
        observation = ScriptedReviewerBackend({'Q':[{'default':'present'}]}).invoke(request)
        self.registry.validate_observation(request, observation)
        for text in ('hyperplastic polyp', 'ADENOCARCINOMA', '诊断为腺瘤'):
            variants = [replace(observation, limitations=(text,)),
                        replace(observation, quality=dict(observation.quality, limitations=[text])),
                        replace(observation, findings=(replace(observation.findings[0], evidence_text=text),)),
                        replace(observation, findings=(replace(observation.findings[0], limitations=(text,)),))]
            for variant in variants:
                with self.subTest(text=text):
                    with self.assertRaises(ReviewerContractError): self.registry.validate_observation(request, variant)

    def test_explicit_dysplasia_purpose_and_mapping_boundary(self):
        from types import SimpleNamespace as NS
        from adenoma_agent.agentflow.stages.stage5_evidence.service import _finding_evidence_group, EvidenceUpdateStage
        task = NS(provenance={'evidence_group':'dysplasia_evidence'})
        self.assertEqual(_finding_evidence_group(task, NS(pipeline_id='MORPHOLOGY'), 'nuclear_stratification'), 'dysplasia_evidence')
        kb = NS(hypotheses=[NS(hypothesis_id='H')], feature_rules=lambda _: [NS(feature_id='basal_crypt_dilation')])
        stage = EvidenceUpdateStage(NS(knowledge_base=kb))
        record = NS(feature='basal_crypt_dilation', metadata={'finding_group':'target'})
        request = NS(reviewer_id='MorphologyReviewer')
        self.assertFalse(stage._has_mapping(task, request, record))
        task.provenance['registered_target_features'] = ['basal_crypt_dilation']
        self.assertTrue(stage._has_mapping(task, request, record))
        record.metadata['finding_group'] = 'incidental'
        self.assertFalse(stage._has_mapping(task, request, record))

    def test_stage3_targets_come_from_stage2_not_selector(self):
        import copy
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from adenoma_agent.agentflow.contracts.stages import Stage2PlanningResult
        from adenoma_agent.agentflow.stages.stage3_retrieval.service import PatchRetrievalStage
        from adenoma_agent.agentflow.stages.stage3_retrieval.cropper import ExistingImageROICropper
        from test_agentflow_v2_llm_planning import valid_plan
        parsed = valid_plan()
        original = copy.deepcopy(parsed)
        result = Stage2PlanningResult('case',0,self.state.state_id,'I','ready_for_retrieval',parsed,{})
        action = replace(self.action, target_features=('basal_crypt_dilation',))
        plan = replace(self.plan, selected_action=action, selected_actions=(action,), stop=False,
                       input_state_id=self.state.state_id, priority_trace={'stage2_clue_id':'C01'})
        stage = PatchRetrievalStage(self.registry, ExistingImageROICropper(), selector=NS(select=lambda *a,**kw: plan))
        with patch.object(stage, '_augment_image_qc', side_effect=lambda c:c), patch.object(stage, '_rerank_focal_action', side_effect=lambda p,r,c:p):
            selected = stage.select_plan(result, state=self.state, snapshot=NS(snapshot_id=plan.snapshot_id),
                candidates=(self.roi,), ranked=plan.ranked_hypotheses, round_index=0, max_actions=8, availability={})
        self.assertEqual(selected.selected_actions[0].target_features, ('clue:C01',))
        self.assertEqual(parsed, original)
        retrieval = stage.run(selected, case_id='case', round_id=0, candidates=(self.roi,))
        self.assertEqual(retrieval.tasks[0].provenance['source_target_features'], ['clue:C01'])
        from adenoma_agent.agentflow.stages.stage3_retrieval.assessment_planner import ClueAssessmentPlanner
        spec = ClueAssessmentPlanner().plan(parsed)[0].to_dict()
        spec['target_components'] = ['basal_crypt_dilation']
        parsed['clue_assessment_specs'] = [spec]
        with patch.object(stage, '_augment_image_qc', side_effect=lambda c:c), patch.object(stage, '_rerank_focal_action', side_effect=lambda p,r,c:p):
            mapped = stage.select_plan(result, state=self.state, snapshot=NS(snapshot_id=plan.snapshot_id),
                candidates=(self.roi,), ranked=plan.ranked_hypotheses, round_index=0, max_actions=8, availability={})
        self.assertEqual(mapped.selected_actions[0].target_features, ('basal_crypt_dilation',))
        self.assertEqual(mapped.priority_trace['selected_action_traces'][0]['registered_target_features'], ['basal_crypt_dilation'])
        parsed['morphology_clues'][0].update(feature_name='Dysplasia presence',
            morphological_definition='Assess dysplasia presence and high-grade foci')
        with patch.object(stage, '_augment_image_qc', side_effect=lambda c:c), patch.object(stage, '_rerank_focal_action', side_effect=lambda p,r,c:p):
            dysplasia = stage.select_plan(result, state=self.state, snapshot=NS(snapshot_id=plan.snapshot_id),
                candidates=(self.roi,), ranked=plan.ranked_hypotheses, round_index=0, max_actions=8, availability={})
        trace = dysplasia.priority_trace['selected_action_traces'][0]
        self.assertEqual(trace['pipeline_id'], 'MORPHOLOGY')
        self.assertEqual(trace['evidence_group'], 'subtype_evidence')
