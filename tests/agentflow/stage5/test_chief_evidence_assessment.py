"""Offline contracts for automatic acceptance and research-only Chief effects."""
import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from agentflow.stage5 import test_assessment_pipeline as fixtures
observation = fixtures.observation
from adenoma_agent.agentflow.stages.stage5_evidence.chief_assessment import ChiefEvidenceAssessor
from adenoma_agent.agentflow.stages.stage5_evidence.configuration import stage5_configuration
from adenoma_agent.agentflow.stages.stage5_evidence.normalization import EvidenceNormalizer


class Backend:
    def __init__(self, mutate=None, hypothesis_id="H_TVA"):
        self.hypothesis_id = hypothesis_id
        self.calls = 0
        self.mutate = mutate

    def generate(self, messages, *args):
        self.calls += 1
        payload = json.loads(messages[-1]['content'])
        rows = []
        for a in payload['assessment_context']:
            rows.append({'assessment_id': a['assessment_id'], 'evidence_ids': a['evidence_ids'],
                         'hypothesis_id': self.hypothesis_id, 'feature_id': a['feature'] or a['metadata']['assessment_key'],
                         'direction': 'support', 'strength': 'moderate', 'scope': a['scope'],
                         'rationale': 'Limited sampled morphology supports the candidate.',
                         'limitations': ['Representative lesion sampling unavailable']})
        result = {'assessment_id': payload['input_id'], 'assessment_status': 'validated',
                  'evidence_assessments': rows, 'unresolved_questions': []}
        if self.mutate:
            self.mutate(result)
        return SimpleNamespace(answer=lambda: json.dumps(result))


class ChiefAssessmentTest(unittest.TestCase):
    def initial(self, root, mutate=None):
        engine, ledger, state = fixtures.AssessmentPipelineTest().initial()
        backend = Backend(mutate)
        engine.chief_evidence_assessor = ChiefEvidenceAssessor(backend, root)
        record = replace(observation('DYNAMIC'), feature='new_morphology', metadata={
            'mapping_status': 'unmapped', 'review_status': 'accepted_unmapped',
            'evidence_group': 'subtype_evidence'})
        ledger.append(record)
        return engine, ledger, state, backend

    def test_legal_unmapped_produces_research_effect_with_policy_trace(self):
        with tempfile.TemporaryDirectory() as root:
            engine, ledger, state, backend = self.initial(root)
            updated = engine.update(state, ledger.snapshot())
            self.assertEqual(len(updated.evidence_effects), 1)
            effect = updated.evidence_effects[0]
            self.assertEqual(effect.metadata['source'], 'chief_inferred')
            self.assertEqual(effect.metadata['clinical_validation_status'], 'unavailable')
            self.assertEqual(effect.metadata['source_evidence_ids'], ['DYNAMIC'])
            self.assertTrue(effect.metadata['policy_hash'])
            self.assertAlmostEqual(updated.hypothesis('H_TVA').evidence_score, 0.18)

    def test_replay_recomputes_without_accumulation_and_reuses_assessment(self):
        with tempfile.TemporaryDirectory() as root:
            engine, ledger, state, backend = self.initial(root)
            first = engine.update(state, ledger.snapshot())
            poisoned = replace(first, hypotheses=tuple(replace(h, evidence_score=999) for h in first.hypotheses))
            second = engine.update(poisoned, ledger.snapshot())
            self.assertEqual(first.evidence_effects, second.evidence_effects)
            self.assertEqual([(h.hypothesis_id, h.evidence_score, h.ranking_score) for h in first.hypotheses],
                             [(h.hypothesis_id, h.evidence_score, h.ranking_score) for h in second.hypotheses])
            self.assertEqual(backend.calls, 1)

    def test_saved_raw_hash_mismatch_is_rejected_without_new_call(self):
        with tempfile.TemporaryDirectory() as root:
            engine, ledger, state, backend = self.initial(root)
            engine.update(state, ledger.snapshot())
            path = next(Path(root).rglob('model_output.txt'))
            raw = json.loads(path.read_text())
            raw['evidence_assessments'][0]['strength'] = 'strong'
            path.write_text(json.dumps(raw))
            engine.chief_evidence_assessor = ChiefEvidenceAssessor(backend, root)
            updated = engine.update(state, ledger.snapshot())
            self.assertFalse(updated.evidence_effects)
            self.assertEqual(backend.calls, 1)

    def test_duplicate_json_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            engine, ledger, state, backend = self.initial(root)
            original = backend.generate
            def duplicate(*args):
                completion = original(*args)
                raw = completion.answer()
                return SimpleNamespace(answer=lambda: raw[:-1] + ', "assessment_status": "validated"}')
            backend.generate = duplicate
            updated = engine.update(state, ledger.snapshot())
            self.assertFalse(updated.evidence_effects)

    def test_malformed_and_out_of_boundary_assessments_are_rejected(self):
        mutations=[lambda r:r.update(final_label='TVA'),lambda r:r.update(ranking=[]),lambda r:r.update(confidence=1),lambda r:r['evidence_assessments'][0].update(evidence_ids=[]),lambda r:r['evidence_assessments'][0].update(evidence_ids=['INVENTED']),lambda r:r['evidence_assessments'][0].update(scope='whole_wsi')]
        for mutation in mutations:
            with tempfile.TemporaryDirectory() as root:
                engine,ledger,state,_=self.initial(root,mutation)
                updated=engine.update(state,ledger.snapshot())
                self.assertEqual(len(updated.evidence_effects),1)
        with tempfile.TemporaryDirectory() as root:
            engine,ledger,state,_=self.initial(root,lambda r:r['evidence_assessments'][0].update(hypothesis_id='H_OUTSIDE'))
            self.assertEqual(engine.update(state,ledger.snapshot()).evidence_effects,())

    def test_insufficient_is_not_converted_to_support(self):
        with tempfile.TemporaryDirectory() as root:
            engine, ledger, state, _ = self.initial(root, lambda r: r['evidence_assessments'][0].update(direction='insufficient'))
            updated = engine.update(state, ledger.snapshot())
            self.assertEqual(updated.evidence_effects, ())
            self.assertTrue(all(h.evidence_score == 0 for h in updated.hypotheses))

    def test_unmapped_without_chief_preserves_assessment_without_effect(self):
        with tempfile.TemporaryDirectory() as root:
            engine, ledger, state, _ = self.initial(root)
            engine.chief_evidence_assessor = None
            updated = engine.update(state, ledger.snapshot())
            self.assertEqual(len(updated.assessment_results), 1)
            self.assertEqual(updated.evidence_effects, ())

    def test_fixed_mapping_is_excluded_from_chief(self):
        with tempfile.TemporaryDirectory() as root:
            engine,ledger,state,backend=self.initial(root)
            ledger.append(observation('FIXED',metadata=dict(hypothesis_id='H_SSL',relation='support')))
            updated=engine.update(state,ledger.snapshot())
            own=[e for e in updated.evidence_effects if e.metadata.get('source')=='explicit_model_stance']
            self.assertEqual(len(own),1)
            self.assertEqual(own[0].contribution,1)
            self.assertTrue(all(e.feature_id!='basal_crypt_dilation' for e in updated.evidence_effects if e.metadata.get('source')=='chief_inferred'))

    def test_correction_revokes_old_chief_effect(self):
        with tempfile.TemporaryDirectory() as root:
            engine,ledger,state,backend=self.initial(root)
            ledger.append(replace(ledger.snapshot().records[0],evidence_id='FIX',status='absent',correction_of_evidence_id='DYNAMIC'))
            updated=engine.update(state,ledger.snapshot())
            self.assertEqual(set(updated.active_evidence_ids),{'DYNAMIC','FIX'})
            self.assertEqual(updated.superseded_evidence_ids,())

    def test_dysplasia_never_becomes_subtype_effect(self):
        with tempfile.TemporaryDirectory() as root:
            engine, ledger, state, backend = self.initial(root)
            ledger.append(replace(observation('DYS'), feature='dysplasia_presence', metadata={'evidence_group': 'dysplasia_evidence'}))
            updated = engine.update(state, ledger.snapshot())
            self.assertTrue(all('DYS' not in e.metadata['source_evidence_ids'] for e in updated.evidence_effects))

    def test_rejected_invalidated_and_pending_are_excluded(self):
        for status in ('pending','rejected_contract','invalidated'):
            normalized=EvidenceNormalizer().normalize((observation('R',metadata={'review_status':status}),))
            self.assertEqual(len(normalized.records),1)
            self.assertEqual(normalized.excluded,())

    def test_config_supports_legacy_and_enforces_recompute(self):
        self.assertEqual(stage5_configuration({})[0], 'automated')
        self.assertEqual(stage5_configuration({'evidence_review': {'mode': 'model_only_research'}})[0], 'automated')
        self.assertEqual(stage5_configuration({'evidence_review': {'mode': 'human_review'}})[0], 'human_review')
        with self.assertRaises(ValueError):
            stage5_configuration({'stage5': {'evidence_update': {'recompute_from_active_ledger': False}}})

    def test_direct_runtime_assesses_once_then_explanation_failure_preserves_prediction(self):
        from agentflow.fixtures import stage_case
        from adenoma_agent.agentflow.stages.stage4_description import ScriptedReviewerBackend
        from adenoma_agent.agentflow.stages.stage5_evidence.deepseek import DeepSeekStage5Diagnosis
        from test_agentflow_v2_runtime import _available_seed
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            runtime, _, _, plan, _, retrieval = stage_case(root, backend=ScriptedReviewerBackend(
                {'Q_SSL_HP_CRYPT_BASE': [{'default': 'present'}]}))
            from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
            runtime=AgentFlowV2Orchestrator(reviewer_backend=runtime.reviewer_backend,cropper=runtime.cropper)
            runtime.stage5_mode = 'direct'
            runtime.task_policy['enabled'] = False
            runtime.stage2_planner = SimpleNamespace()
            planning_calls = []
            def once(*args, **kwargs):
                planning_calls.append(True)
                return plan
            runtime._plan_with_stage2 = once
            runtime.stage3.run = lambda *args, **kwargs: retrieval
            backend = Backend(lambda r: r['evidence_assessments'][0].update(direction='insufficient'))
            runtime.stage5_diagnosis = DeepSeekStage5Diagnosis(backend)
            runtime.chief_evidence_assessor = ChiefEvidenceAssessor(backend, root)
            result = runtime.run('case_001', root / 'manifest.jsonl', dsmil_result=_available_seed(),
                                 output_dir=root / 'run')
            self.assertEqual(len(planning_calls), 1)
            self.assertEqual(runtime.chief_evidence_assessor.last_result['assessment_status'], 'validated')
            self.assertEqual(result.chief_decision.subtype_interpretation['explanation_status'], 'generation_failed')
            self.assertEqual(result.chief_decision.morphology_result['research_prediction']['status'], 'available')
            self.assertIsNone(result.chief_decision.morphology_result['research_prediction']['calibrated_confidence'])


class AutomatedAcceptanceTest(unittest.TestCase):
    def fixture(self, root, dynamic=False):
        import hashlib
        from PIL import Image
        from agentflow.fixtures import stage_case
        from adenoma_agent.agentflow.stages.stage4_description import ScriptedReviewerBackend
        runtime, state, ledger, _, _, retrieval = stage_case(root, backend=ScriptedReviewerBackend(
            {'Q_SSL_HP_CRYPT_BASE': [{'default': 'present'}]}))
        state = replace(state, evidence_processing_version="assessment_v1")
        if dynamic:
            task = retrieval.tasks[0]
            path = root / 'actual.png'
            Image.new('RGB', (32, 32), 'pink').save(path)
            roi = replace(task.primary_roi, image_path=str(path),
                          image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), pixel_dimensions=(32, 32))
            action = replace(task.action, reviewer_id='MorphologyReviewer', task_profile='free_morphology_observation',
                             target_features=('new_morphology',))
            task = replace(task, action=action, task_profile=action.task_profile, primary_roi=roi, context_views=(), provenance=dict(task.provenance,
                observation_mode='dynamic_morphology', stage2_clue_id='C99', stage2_feature_name='Crypt branching',
                stage2_invocation_id='FIXTURE', stage2_observation_goal='Identify lateral branches',
                stage2_morphological_definition='A lateral branch within an intact crypt',
                source_target_features=['new_morphology'], registered_target_features=[],
                requested_scales=[roi.scale], anatomical_context='Intact mucosa', context_requirements=[],
                observation_requirements={}, stage2_clue_pointer='/morphology_clues/0'))
            retrieval = replace(retrieval, tasks=(task,))
        return runtime, state, ledger, runtime.stage4.run(retrieval)

    def test_registered_observation_is_accepted_automated(self):
        with tempfile.TemporaryDirectory() as root:
            runtime, state, ledger, descriptions = self.fixture(Path(root))
            update = runtime.stage5.run(descriptions, state=state, ledger=ledger)
            self.assertTrue(update.evidence)
            self.assertTrue(all(r.metadata['review_status'] == 'accepted_automated' for r in update.evidence))
            self.assertFalse(any(r.get('review_status') == 'pending' for r in update.state.review_history))

    def test_dynamic_observation_is_accepted_unmapped_without_effect(self):
        with tempfile.TemporaryDirectory() as root:
            runtime, state, ledger, descriptions = self.fixture(Path(root), dynamic=True)
            self.assertIsNotNone(descriptions.results[0].observation, descriptions.results[0].failure)
            update = runtime.stage5.run(descriptions, state=state, ledger=ledger)
            self.assertEqual(len(update.evidence), 1)
            self.assertEqual(update.evidence[0].metadata['review_status'], 'accepted_unmapped')
            self.assertEqual(update.evidence[0].metadata['mapping_status'], 'unmapped')
            self.assertEqual(update.state.evidence_effects, ())

    def test_dynamic_acceptance_to_chief_effect_to_state(self):
        with tempfile.TemporaryDirectory() as root:
            runtime, state, ledger, descriptions = self.fixture(Path(root), dynamic=True)
            candidate = state.candidate_hypothesis_ids[0]
            runtime.evidence_engine.chief_evidence_assessor = ChiefEvidenceAssessor(
                Backend(hypothesis_id=candidate), root)
            update = runtime.stage5.run(descriptions, state=state, ledger=ledger)
            self.assertEqual(len(update.state.evidence_effects), 1)
            effect = update.state.evidence_effects[0]
            self.assertEqual(effect.source, 'chief_inferred')
            self.assertEqual(effect.assessment_id, update.state.assessment_results[0].assessment_id)
            self.assertEqual(effect.source_evidence_ids, (update.evidence[0].evidence_id,))
            self.assertAlmostEqual(update.state.hypothesis(candidate).evidence_score, effect.contribution)
            self.assertGreater(effect.contribution, 0)
            self.assertEqual(update.evidence[0].metadata['mapping_status'], 'unmapped')

    def test_tampered_identity_is_rejected_before_aggregation(self):
        with tempfile.TemporaryDirectory() as root:
            runtime, state, ledger, descriptions = self.fixture(Path(root))
            result = descriptions.results[0]
            result = replace(result, observation=replace(result.observation, request_id='OTHER_REQUEST'))
            update = runtime.stage5.run(replace(descriptions, results=(result,)), state=state, ledger=ledger)
            self.assertEqual(update.evidence[0].metadata['review_status'], 'rejected_contract')
            self.assertFalse(update.state.assessment_results)
            self.assertFalse(update.state.evidence_effects)

    def test_strict_http_rejects_prose_think_wrapper_missing_fields_and_diagnosis(self):
        from adenoma_agent.agentflow.stages.stage4_description import HttpReviewerBackend
        from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import ReviewerContractError
        with tempfile.TemporaryDirectory() as root:
            runtime, state, ledger, descriptions = self.fixture(Path(root))
            request = descriptions.results[0].request
            observation = descriptions.results[0].observation
            original = observation.to_dict()
            original.pop('model_version', None)
            original.pop('prompt_version', None)
            bad = ["prose", '<think>reasoning</think>' + json.dumps(original),
                   'Output: ' + json.dumps(original), '```json\n' + json.dumps(original) + '\n```',
                   json.dumps(dict(original, final_label='HP')), json.dumps({'schema_version': 'reviewer_observation_v1'})]
            class Response:
                def raise_for_status(self): pass
                def json(self): return {'text': self.raw}
            class Session:
                def post(self, *args, **kwargs): return self.response
            for raw in bad:
                response = Response(); response.raw = raw
                session = Session(); session.response = response
                backend = HttpReviewerBackend('http://fixture', session=session)
                with self.subTest(raw=raw), self.assertRaises((ReviewerContractError, ValueError)):
                    backend.invoke_unmodified(request)
            diagnosis = replace(observation, findings=tuple(replace(f, evidence_text='Final diagnosis: adenoma') for f in observation.findings))
            result = replace(descriptions.results[0], observation=diagnosis)
            update = runtime.stage5.run(replace(descriptions, results=(result,)), state=state, ledger=ledger)
            self.assertEqual(update.evidence[0].metadata['review_status'], 'rejected_contract')
            self.assertFalse(update.state.evidence_effects)
