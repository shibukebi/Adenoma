"""Synthetic calibration/queue fixtures test software, never clinical accuracy."""
import copy
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from adenoma_agent.agentflow.chief import RuleBasedChiefAgent, enforce_mandatory_assessment
from adenoma_agent.agentflow.contracts import PlanDecision
from adenoma_agent.agentflow.contracts.tasks import MandatoryAssessmentTask
from adenoma_agent.agentflow.stages.stage5_evidence.confidence import DiagnosticConfidencePolicy, TemperatureCalibrator, CalibrationError, digest
from adenoma_agent.agentflow.stages.stage5_evidence.engine import EvidenceEngine
from adenoma_agent.agentflow.stages.stage5_evidence.service import EvidenceUpdateStage
from adenoma_agent.agentflow.stages.stage5_evidence.evidence_queue import context_fingerprints, validate_queue
from adenoma_agent.agentflow.storage.ledger import EvidenceLedger
from adenoma_agent.agentflow.termination import BehavioralStopPolicy, RuntimeTerminationPolicy
from adenoma_agent.agentflow.stages.stage2_planning.validation import validate_morphology_plan
from test_agentflow_v2_state import HYPOTHESIS_SCORES, _seed, _generic_roi
from test_agentflow_v2_llm_planning import valid_plan, planning_input
from agentflow.stage5.test_assessment_pipeline import observation

EPS = 1e-8


def artifact(stage, classes, binding, temperature=1.0):
    # Entirely synthetic metadata, only constructed in tests.
    return {'schema_version': 'agentflow_temperature_calibration_v1', 'method': 'temperature_scaling',
            'calibration_id': 'SYNTHETIC_FIXTURE_' + stage, 'version': 'fixture-v1',
            'target': 'morphology_7class', 'stage': stage, 'class_order': list(classes),
            'temperature': temperature, 'input_binding': binding,
            'fit': {'dataset_sha256': 'a'*64, 'split_id': 'fixture-fit', 'sample_count': 100},
            'validation': {'dataset_sha256': 'b'*64, 'split_id': 'fixture-validation', 'sample_count': 50,
                           'case_disjoint_from_fit': True, 'scope': 'hypothesis_loop_decisions', 'metrics': {'nll': 0.1}},
            'review': {'status': 'validated', 'reviewed_by': 'SYNTHETIC_TEST_ONLY', 'reviewed_at': 'fixture'}}


def policy_for(engine, model='checkpoint-v2', prior_temperature=1.0, temperature=1.0, beta=1.0, threshold=0.85):
    classes = tuple(HYPOTHESIS_SCORES)
    prior = artifact('prior_7class', classes, {'model_version': model, 'checkpoint_sha256': 'c'*64, 'epsilon': EPS}, prior_temperature)
    prior = TemperatureCalibrator(prior, digest(prior))
    final = artifact('fused_7class', classes, {'evidence_policy_sha256': engine.policy_fingerprint,
        'prior_calibrator_sha256': prior.sha256, 'beta': beta, 'epsilon': EPS,
        'acquisition_policy_id': 'fixture-value-v1', 'decision_policy_version': 'two_condition_v1'}, temperature)
    return DiagnosticConfidencePolicy({'beta': beta, 'confidence_threshold': threshold, 'acquisition_policy_id': 'fixture-value-v1'},
        prior_calibrator=prior, confidence_calibrator=TemperatureCalibrator(final, digest(final)))


def fixture(high=True, **policy_kwargs):
    engine, ledger = EvidenceEngine(), EvidenceLedger('case')
    engine.decision_policy = policy_for(engine, **policy_kwargs)
    priors = dict(HYPOTHESIS_SCORES)
    if high:
        priors.update(H_TA=0.88, H_TVA=0.05, H_INFLAMMATORY=0.02, H_SSL=0.02, H_HP=0.01, H_TSA=0.01, H_USA=0.01)
    seeds = tuple(_seed('S'+str(index), key, priors[key], index)
                  for index, key in enumerate(sorted(priors, key=priors.get, reverse=True)[:3], 1))
    state = engine.initialize_state('case', include_legacy_discriminators=False, hypothesis_seed_scores=priors,
        hypothesis_seeds=seeds, hypothesis_seed_status='available', ledger_snapshot_id=ledger.snapshot().snapshot_id,
        case_context={'calibration_binding': {'checkpoint_sha256': 'c'*64}})
    stage = EvidenceUpdateStage(engine)
    return engine, ledger, stage.evaluate_decision(state, recompute_confidence=True)


def queue_for(state, tasks=(), clues=(), **changes):
    context = context_fingerprints(state, (_generic_roi(),), {})
    value = dict(context, planning_invocation_id='INV_FIXTURE', value_policy_id='fixture-value-v1',
        tasks=list(tasks), critical_questions=[], evaluated_clue_ids=list(clues),
        complete=True, planning_evaluated=True, roi_novelty_evaluated=True, capabilities_evaluated=True,
        provenance={'evaluator_version': 'SYNTHETIC_TEST_ONLY', 'rationale': 'Fixture novelty/value assessment'})
    value.update(changes)
    return validate_queue(value, context=context, planning_result=SimpleNamespace(invocation_id='INV_FIXTURE',
        parsed_plan={'morphology_clues': [{'clue_id': key} for key in clues]}),
        candidates=(_generic_roi(),), value_policy_id='fixture-value-v1')


def task(value=0.9, status='pending', **changes):
    result = {'task_id': 'T1', 'clue_id': 'C01', 'status': status, 'origin': 'llm_plan',
              'expected_value': value, 'actionable': True, 'critical': False,
              'value_rationale': 'Fixture ROI adds discriminating morphology', 'roi_ids': ['ROI_V2_GENERIC']}
    result.update(changes)
    return result


class TwoConditionDecisionTest(unittest.TestCase):
    def test_exact_log_prior_plus_beta_group_evidence(self):
        engine, ledger, state = fixture(beta=2.0)
        scores = {row.hypothesis_id: row.evidence_score for row in state.hypotheses}
        scores['H_TVA'] = 1.2
        report = engine.decision_policy.evaluate(state, scores, engine.policy_fingerprint)
        for key, prior in report['calibrated_prior'].items():
            self.assertAlmostEqual(report['fusion_scores'][key], math.log(prior+EPS)+2*scores[key])
        self.assertEqual(report['status'], 'calibrated')
        self.assertAlmostEqual(sum(report['probabilities'].values()), 1)

    def test_confidence_keeps_seven_class_denominator(self):
        _, _, state = fixture(high=False)
        confidence = state.diagnostic_confidence['probabilities']
        self.assertAlmostEqual(confidence['H_TA'], .52, places=6)
        self.assertLess(sum(confidence[key] for key in state.candidate_hypothesis_ids), 1)
        self.assertNotAlmostEqual(confidence['H_TA'], .52/(.52+.31+.05))

    def test_post_fusion_calibration_is_distinct_from_ranking_softmax(self):
        _, _, state = fixture(temperature=2.0)
        self.assertLess(state.diagnostic_confidence['probabilities']['H_TA'], .85)
        self.assertAlmostEqual(state.hypothesis('H_TA').ranking_score, .88, places=6)
        self.assertFalse(state.diagnostic_readiness['condition1']['satisfied'])

    def test_missing_calibration_is_unavailable_not_a_probability(self):
        engine, _, state = fixture()
        engine.decision_policy = DiagnosticConfidencePolicy({'acquisition_policy_id': 'fixture-value-v1'})
        state = EvidenceUpdateStage(engine).evaluate_decision(state, recompute_confidence=True)
        self.assertEqual(state.diagnostic_confidence['status'], 'unavailable')
        self.assertIsNone(state.diagnostic_readiness['condition1']['confidence'])
        self.assertFalse(state.diagnostic_readiness['diagnostic_ready'])

    def test_invalid_model_checkpoint_or_policy_binding_prevents_confidence(self):
        for field, value in [('model_version', 'other-model'), ('checkpoint_sha256', 'd'*64)]:
            engine, _, state = fixture()
            if field == 'model_version':
                state = replace(state, hypothesis_seeds=tuple(dict(row, model_version=value) for row in state.hypothesis_seeds))
            else:
                state = replace(state, case_context={'calibration_binding': {field: value}})
            report = engine.decision_policy.evaluate(state, {row.hypothesis_id: 0 for row in state.hypotheses}, engine.policy_fingerprint)
            self.assertEqual(report['status'], 'unavailable', field)
        engine, _, state = fixture()
        engine.decision_policy.beta = 3
        report = engine.decision_policy.evaluate(state, {row.hypothesis_id: 0 for row in state.hypotheses}, engine.policy_fingerprint)
        self.assertTrue(report['fusion_scores'])
        self.assertEqual(report['status'], 'unavailable')

    def test_validation_split_or_review_cannot_be_omitted(self):
        engine, _, _ = fixture()
        saved = engine.decision_policy.prior_calibrator.artifact
        for key in ('review', 'validation', 'fit'):
            bad = copy.deepcopy(saved); bad.pop(key)
            with self.assertRaises(CalibrationError):
                TemperatureCalibrator(bad, digest(bad))
        bad = copy.deepcopy(saved)
        bad['validation']['dataset_sha256'] = bad['fit']['dataset_sha256']
        with self.assertRaises(CalibrationError):
            TemperatureCalibrator(bad, digest(bad))

    def test_two_condition_truth_table(self):
        for high in (False, True):
            for more in (False, True):
                engine, _, state = fixture(high=high)
                queue = queue_for(state, [task()] if more else [], ['C01'] if more else [])
                result = EvidenceUpdateStage(engine).evaluate_decision(state, queue).diagnostic_readiness
                self.assertEqual(result['condition1']['satisfied'], high)
                self.assertEqual(result['condition2']['satisfied'], not more)
                self.assertEqual(result['diagnostic_ready'], high and not more)

    def test_optional_low_value_clues_need_not_all_execute(self):
        engine, _, state = fixture()
        queue = queue_for(state, [task(.1)], ['C01'])
        updated = EvidenceUpdateStage(engine).evaluate_decision(state, queue)
        self.assertTrue(updated.diagnostic_readiness['diagnostic_ready'])
        self.assertTrue(updated.hypothesis('H_TA').missing_required_assessments)
        policy = RuntimeTerminationPolicy(BehavioralStopPolicy(), engine.decision_policy)
        self.assertTrue(policy.evidence_ready(updated, (), None))

    def test_blocked_tool_failed_or_unreviewed_task_is_not_exhaustion(self):
        engine, _, state = fixture()
        for status in ('blocked', 'failed', 'pending_review'):
            queue = queue_for(state, [task(status=status, actionable=False)], ['C01'])
            report = EvidenceUpdateStage(engine).evaluate_decision(state, queue).diagnostic_readiness
            self.assertFalse(report['condition2']['satisfied'], status)
            self.assertTrue(report['condition2']['blockers'])

    def test_empty_unknown_queue_cannot_satisfy_condition2(self):
        _, _, state = fixture()
        self.assertTrue(state.diagnostic_readiness['condition1']['satisfied'])
        self.assertFalse(state.diagnostic_readiness['condition2']['satisfied'])
        self.assertEqual(state.diagnostic_readiness['condition2']['status'], 'unknown')

    def test_critical_question_and_enabled_mandatory_block(self):
        engine, _, state = fixture()
        queue = queue_for(state, critical_questions=[{'question_id': 'Q1', 'question': 'Resolve actual differential', 'status': 'open', 'source': 'reviewed_observation:O1'}])
        self.assertFalse(EvidenceUpdateStage(engine).evaluate_decision(state, queue).diagnostic_readiness['condition2']['satisfied'])
        state = replace(state, dysplasia_assessment=MandatoryAssessmentTask('DYS_CASE','case'))
        queue = queue_for(state)
        self.assertFalse(EvidenceUpdateStage(engine).evaluate_decision(state, queue).diagnostic_readiness['diagnostic_ready'])

    def test_stale_queue_after_new_observation_cannot_end_loop(self):
        engine, _, state = fixture()
        queue = queue_for(state)
        state = replace(state, review_history=({'action_id': 'A_NEW','review_status': 'pending'},))
        report = EvidenceUpdateStage(engine).evaluate_decision(state, queue).diagnostic_readiness
        self.assertIn('evidence_queue_stale', report['condition2']['unknown_reasons'])

    def test_queue_rejects_omitted_clue_unknown_roi_and_wrong_source(self):
        _, _, state = fixture()
        for kwargs in ({'tasks': [], 'clues': ['C01']},
                       {'tasks': [task(roi_ids=['FAKE'])], 'clues': ['C01']},
                       {'roi_index_sha256': 'wrong'}):
            with self.assertRaises(ValueError): queue_for(state, **kwargs)

    def test_completion_requires_accepted_observation(self):
        engine, _, state = fixture()
        queue = queue_for(state, [task(status='completed')], ['C01'])
        result = EvidenceUpdateStage(engine).evaluate_decision(state, queue).diagnostic_readiness
        self.assertFalse(result['condition2']['satisfied'])
        self.assertTrue(any('completion_without_reviewed' in text for text in result['condition2']['unknown_reasons']))

    def test_group_deduplication_preserves_fused_scores_and_correction_retracts(self):
        engine,ledger,state=fixture()
        ledger.append(observation('R1',patch_id='p',metadata=dict(hypothesis_id='H_SSL',relation='support')))
        first=engine.update(state,ledger.snapshot())
        ledger.append(observation('R2',patch_id='p',metadata=dict(hypothesis_id='H_SSL',relation='support')))
        second=engine.update(first,ledger.snapshot())
        self.assertEqual(first.diagnostic_confidence['fusion_scores'],second.diagnostic_confidence['fusion_scores'])
        ledger.append(observation('FIX','absent',patch_id='p',metadata=dict(hypothesis_id='H_SSL',relation='not_observed')))
        third=engine.update(second,ledger.snapshot())
        self.assertEqual(third.hypothesis('H_SSL').evidence_score,0)
        self.assertLess(third.hypothesis('H_SSL').fusion_score,second.hypothesis('H_SSL').fusion_score)

    def test_empty_plan_not_checked_by_stage2_in_either_mode(self):
        data = planning_input(); data['planning_mode'] = 'incremental'
        plan = valid_plan(data); plan['morphology_clues'] = []
        self.assertTrue(validate_morphology_plan(plan,data)['valid'])
        data['planning_mode'] = 'full'
        self.assertFalse(validate_morphology_plan(plan,data)['validation_performed'])

    def test_chief_preserves_calibrated_morphology_confidence_with_unavailable_grade(self):
        engine, ledger, state = fixture()
        stage = EvidenceUpdateStage(engine)
        state = stage.evaluate_decision(state, queue_for(state))
        _, ranked = stage.assess(state, ledger.snapshot())
        plan = PlanDecision('FINAL',ledger.snapshot().snapshot_id,'stop',ranked,None,None,True,'diagnostic_ready',
                            termination_status='sufficient_evidence_stop',input_state_id=state.state_id)
        chief = RuleBasedChiefAgent(decision_policy=engine.decision_policy)
        decision = chief.decide(plan,ledger.snapshot(),agent_state=state)
        self.assertEqual(decision.morphology_result['status'], 'final')
        self.assertEqual(decision.morphology_result['target'], 'morphology_7class')
        self.assertEqual(decision.status, 'uncertain')
        self.assertIsNone(decision.final_label)
        self.assertAlmostEqual(decision.diagnostic_confidence, .88, places=6)

    def test_stored_outputs_include_calibration_and_queue(self):
        engine, ledger, state = fixture()
        with tempfile.TemporaryDirectory() as directory:
            stage = EvidenceUpdateStage(engine, directory)
            state = engine.update(state, ledger.snapshot())
            stage._save_assessments(state)
            folder = Path(directory)/'assessments/evidence_groups/state_000001'
            self.assertEqual(json.loads((folder/'confidence.json').read_text())['payload']['status'], 'calibrated')
            self.assertTrue((folder/'evidence_queue.json').is_file())

    def test_global_seven_class_top_outside_active_top3_blocks_final(self):
        engine,ledger,state=fixture()
        state=replace(state,hypotheses=tuple(replace(row,evidence_score=12) if row.hypothesis_id=='H_HP' else row for row in state.hypotheses))
        stage=EvidenceUpdateStage(engine)
        state=stage.evaluate_decision(state,recompute_confidence=True)
        state=stage.evaluate_decision(state,queue_for(state))
        self.assertEqual(state.diagnostic_readiness['condition1']['global_top_hypothesis_id'],'H_HP')
        self.assertFalse(state.diagnostic_readiness['diagnostic_ready'])
        self.assertTrue(any(row['reason']=='calibrated_top_outside_active_candidates' for row in state.diagnostic_readiness['condition2']['blockers']))

    def test_malformed_queue_value_is_unknown_and_never_satisfied(self):
        engine,_,state=fixture()
        queue=queue_for(state,[task()],['C01'])
        queue['tasks'][0]['expected_value']=float('nan')
        report=EvidenceUpdateStage(engine).evaluate_decision(state,queue).diagnostic_readiness
        self.assertEqual(report['condition2']['status'],'unknown')

    def test_new_plan_cannot_drop_unfinished_historical_task(self):
        _,_,state=fixture()
        old=queue_for(state,[task()],['C01'])
        state=replace(state,evidence_queue=old)
        new=queue_for(state)
        context=context_fingerprints(state,(_generic_roi(),),{})
        with self.assertRaisesRegex(ValueError,'unfinished previous'):
            validate_queue(new,context=context,planning_result=SimpleNamespace(invocation_id='INV_FIXTURE',parsed_plan={'morphology_clues':[]}),
                           candidates=(_generic_roi(),),value_policy_id='fixture-value-v1',state=state)

if __name__ == '__main__': unittest.main()
