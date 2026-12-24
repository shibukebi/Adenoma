import json
import copy
import tempfile
import unittest
from pathlib import Path
from adenoma_agent.agentflow.stages.stage2_planning import DifferentialPlanningStage
from adenoma_agent.agentflow.stages.stage2_planning.context import build_planning_input, validate_planning_input
from test_agentflow_v2_llm_planning import ScriptedPlanningBackend, planning_input, valid_plan
from agentflow.fixtures import stage_case


class PlanningBoundaryTest(unittest.TestCase):
    def test_h1_anchored_plan_reaches_stage3_without_adding_h2_h3(self):
        from adenoma_agent.agentflow.stages.stage3_retrieval.requests import EvidenceRequestAdapter
        plan = valid_plan()
        plan['differential_pairs'] = plan['differential_pairs'][:2]
        for clue in plan['morphology_clues']:
            clue['discriminates'] = ['H1_H2', 'H1_H3']
        original = copy.deepcopy(plan)
        with tempfile.TemporaryDirectory() as directory:
            result = DifferentialPlanningStage(ScriptedPlanningBackend([plan])).run(
                planning_input(), case_id='case', output_dir=directory)
            self.assertEqual(result.status, 'ready_for_retrieval', result.validation)
            self.assertEqual(result.parsed_plan, original)
            self.assertEqual(len(EvidenceRequestAdapter().from_stage2(result)), len(plan['morphology_clues']))
        from adenoma_agent.agentflow.stages.stage2_planning.validation import validate_morphology_plan
        report = validate_morphology_plan(plan, planning_input(), validation_mode='research')
        self.assertTrue(report['valid'], report)
        self.assertEqual(plan['differential_pairs'], original['differential_pairs'])
        self.assertTrue(all('H2_H3' not in c['discriminates'] for c in plan['morphology_clues']))

    def test_h1_pair_coverage_is_prompt_only(self):
        from adenoma_agent.agentflow.stages.stage2_planning.validation import validate_morphology_plan
        plan = valid_plan()
        plan['differential_pairs'] = plan['differential_pairs'][:2]
        self.assertFalse(validate_morphology_plan(plan, planning_input())['validation_performed'])
        for clue in plan['morphology_clues']:
            clue['discriminates'] = ['H1_H2']
        plan['differential_pairs'] = plan['differential_pairs'][:1]
        self.assertFalse(validate_morphology_plan(plan, planning_input())['validation_performed'])

    def test_scope_and_visual_options_survive_stage2_validation(self):
        from adenoma_agent.agentflow.stages.stage2_planning.validation import validate_morphology_plan
        plan = valid_plan()
        plan['differential_pairs'] = plan['differential_pairs'][:2]
        for clue in plan['morphology_clues']:
            clue['discriminates'] = ['H1_H2', 'H1_H3']
            clue.update(evaluation_scope='partial', scope_rationale='Evaluate individual intact crypt fields.',
                        visual_options=[
                            dict(option_id='OPT_BASELINE', category='baseline_normal', visual_text='Straight narrow crypts.', supports=[], opposes=['H1']),
                            dict(option_id='OPT_TARGET', category='target_hallmark', visual_text='Laterally dilated crypt bases.', supports=['H1'], opposes=['H2']),
                            dict(option_id='OPT_UNASSESSABLE', category='unassessable', visual_text='Crypt bases are obscured.', supports=[], opposes=[]),
                        ])
        original = copy.deepcopy(plan)
        self.assertTrue(validate_morphology_plan(plan, planning_input())['valid'])
        self.assertEqual(plan, original)
        validate_morphology_plan(plan, planning_input(), validation_mode='research')
        for actual, expected in zip(plan['morphology_clues'], original['morphology_clues']):
            for key in ('evaluation_scope', 'scope_rationale', 'visual_options'):
                self.assertEqual(actual[key], expected[key])
        with tempfile.TemporaryDirectory() as directory:
            result = DifferentialPlanningStage(ScriptedPlanningBackend([original])).run(
                planning_input(), case_id='case', output_dir=directory)
            self.assertEqual(result.status, 'ready_for_retrieval', result.validation)
            self.assertEqual(result.parsed_plan, original)
            artifact = Path(result.attempts[0]['artifact_dir'])
            self.assertEqual(json.loads((artifact / 'parsed_plan.json').read_text()), original)

    def test_direct_planning_preserves_model_fields_without_contract_retries(self):
        prompt = Path(__file__).resolve().parents[3] / 'projects/agentflow/prompts/differential_diagnosis_planner_direct_11class.md'
        for mode in ('strict', 'research'):
            for count in (0, 2, 4):
                with self.subTest(mode=mode, count=count), tempfile.TemporaryDirectory() as directory:
                    plan = valid_plan()
                    plan['morphology_clues'] = plan['morphology_clues'][:count]
                    plan.pop('planning_summary')
                    plan['extra'] = {'source': 'planner'}
                    backend = ScriptedPlanningBackend([plan])
                    planner = DifferentialPlanningStage(backend, prompt_path=prompt, morphology_clue_count=3)
                    planner.validation_mode = mode
                    result = planner.run(planning_input(), case_id='case', output_dir=directory)
                    self.assertEqual(len(backend.calls), 1)
                    self.assertEqual(result.status, 'ready_for_retrieval')
                    self.assertFalse(result.validation['validation_performed'])
                    self.assertEqual(plan, result.parsed_plan)
                    artifact = Path(result.attempts[0]['artifact_dir'])
                    for name in ('parsed_plan.json','normalized_plan.json'):
                        self.assertEqual(json.loads((artifact/name).read_text()),plan)

    def test_stage3_request_preserves_scope_and_options(self):
        from adenoma_agent.agentflow.stages.stage3_retrieval.requests import EvidenceRequestAdapter
        plan = valid_plan()
        plan['morphology_clues'] = plan['morphology_clues'][:3]
        for c in plan['morphology_clues']:
            c.update(evaluation_scope='partial', scope_rationale='Individual crypt fields', visual_options=[
                dict(option_id='OPT_H1', visual_text='Narrow straight crypts', supports=['H1'], opposes=[])])
        with tempfile.TemporaryDirectory() as directory:
            result = DifferentialPlanningStage(ScriptedPlanningBackend([plan]), morphology_clue_count=3).run(
                planning_input(), case_id='case', output_dir=directory)
            requests = EvidenceRequestAdapter().from_stage2(result)
            self.assertEqual(len(requests), 3)
            for request, clue in zip(requests, plan['morphology_clues']):
                for key in ('evaluation_scope', 'scope_rationale', 'visual_options'):
                    self.assertEqual(request.metadata[key], clue[key])
            requests[0].metadata['visual_options'][0]['supports'].append('H3')
            self.assertEqual(plan['morphology_clues'][0]['visual_options'][0]['supports'], ['H1'])

    def test_flexible_polarity_and_ungrounded_pairs_are_valid(self):
        from adenoma_agent.agentflow.stages.stage2_planning.validation import validate_morphology_plan
        plan = valid_plan()
        plan['differential_pairs'] = plan['differential_pairs'][:2]
        plan['morphology_clues'] = plan['morphology_clues'][:3]
        for c in plan['morphology_clues']:
            c.update(discriminates=['H1_H2', 'H1_H3'], supports_if_present=['H1'],
                     opposes_if_present=['H2', 'H3'], absence_significance='focal_ancillary')
        original = copy.deepcopy(plan)
        self.assertTrue(validate_morphology_plan(plan, planning_input())['valid'])
        self.assertEqual(plan, original)
        # Ungrounded H1_H3 remains valid when no polarity entry names H3.
        for c in plan['morphology_clues']:
            c['opposes_if_present'] = ['H2']
        self.assertTrue(validate_morphology_plan(plan, planning_input())['valid'])
        # No forced H1 support either.
        for c in plan['morphology_clues']:
            c.update(supports_if_present=['H2'], opposes_if_present=['H1', 'H3'])
        self.assertTrue(validate_morphology_plan(plan, planning_input())['valid'])
        with tempfile.TemporaryDirectory() as directory:
            result = DifferentialPlanningStage(ScriptedPlanningBackend([plan]), morphology_clue_count=3).run(
                planning_input(), case_id='case', output_dir=directory)
            self.assertEqual(result.status, 'ready_for_retrieval', result.validation)
            self.assertEqual(result.parsed_plan, plan)
        # No Stage 2 polarity or hypothesis-reference gate.
        plan['morphology_clues'][0]['opposes_if_present'] = ['H2']
        self.assertFalse(validate_morphology_plan(plan, planning_input())['validation_performed'])
        plan['morphology_clues'][0].update(opposes_if_present=['H4'])
        self.assertFalse(validate_morphology_plan(plan, planning_input())['validation_performed'])

    def test_absence_significance_survives_spec_grouping(self):
        from adenoma_agent.agentflow.stages.stage3_retrieval.assessment_planner import ClueAssessmentPlanner
        plan = valid_plan()
        plan['clue_assessment_specs'] = [dict(clue_id=c['clue_id'], assessment_type='FOCAL_PRESENCE',
            assessment_question='Inspect the requested morphology', aggregation_policy='any_adequate_positive',
            minimum_regions=1, representative_sampling=False, target_components=['target_'+c['clue_id']],
            ratio_definition=None, absence_significance='focal_ancillary') for c in plan['morphology_clues']]
        specs = ClueAssessmentPlanner().plan(plan)
        self.assertTrue(specs)
        self.assertTrue(all(s.absence_significance=='focal_ancillary' for s in specs))

    def test_ratio_normalization_keeps_raw_output_and_clears_binary_polarity(self):
        from adenoma_agent.agentflow.stages.stage2_planning.validation import normalize_ratio_clues
        plan = valid_plan()
        for scope_trigger in (True, False):
            candidate = copy.deepcopy(plan)
            clue = candidate['morphology_clues'][0]
            clue.update(absence_significance='focal_ancillary', visual_options=[{'option_id':'bad'}])
            if scope_trigger:clue['evaluation_scope']='global'
            candidate['clue_assessment_specs']=[dict(clue_id=clue['clue_id'],assessment_type='COMPOSITIONAL_RATIO',
                ratio_definition='villous >=25% supports H1; <25% supports H3')]
            original=copy.deepcopy(candidate)
            with tempfile.TemporaryDirectory() as directory:
                result=DifferentialPlanningStage(ScriptedPlanningBackend([candidate])).run(
                    planning_input(),case_id='case',output_dir=directory)
                self.assertEqual(result.status,'ready_for_retrieval',result.validation)
                path=Path(result.attempts[0]['artifact_dir'])
                self.assertEqual(json.loads((path/'parsed_plan.json').read_text()),original)
                normalized=json.loads((path/'normalized_plan.json').read_text())
                ratio=normalized['morphology_clues'][0]
                self.assertEqual(ratio['supports_if_present'],[])
                self.assertEqual(ratio['opposes_if_present'],[])
                self.assertIsNone(ratio['visual_options'])
                self.assertEqual(ratio['absence_significance'],'defining')
                self.assertEqual(normalized['morphology_clues'][1:],original['morphology_clues'][1:])
                self.assertEqual(normalized['clue_assessment_specs'][0]['ratio_definition'],original['clue_assessment_specs'][0]['ratio_definition'])
                self.assertTrue(any(isinstance(w,dict) and w.get('code')=='ratio_clue_normalized' for w in result.validation['warnings']))
                self.assertEqual(normalize_ratio_clues(normalized),[])

    def test_subtype_only_plan_without_dysplasia_tasks_reaches_stage3(self):
        from adenoma_agent.agentflow.stages.stage3_retrieval.requests import EvidenceRequestAdapter

        plan = valid_plan()
        plan.pop('dysplasia_assessment',None)
        original = copy.deepcopy(plan)
        backend = ScriptedPlanningBackend([plan])
        with tempfile.TemporaryDirectory() as directory:
            result = DifferentialPlanningStage(backend).run(
                planning_input(), case_id='case', output_dir=directory,
            )
            self.assertEqual(result.status, 'ready_for_retrieval', result.validation)
            self.assertEqual(len(backend.calls), 1)
            self.assertNotIn('dysplasia_assessment', result.parsed_plan)
            self.assertEqual(result.parsed_plan, original)
            requests = EvidenceRequestAdapter().from_stage2(result)
            self.assertEqual(len(requests), len(plan['morphology_clues']))
            self.assertTrue(all(request.origin == 'stage2_clue' for request in requests))

    def test_legacy_dysplasia_metadata_is_preserved(self):
        from adenoma_agent.agentflow.stages.stage2_planning.validation import validate_morphology_plan

        plan = valid_plan()
        original = copy.deepcopy(plan)
        report = validate_morphology_plan(plan, planning_input())
        self.assertTrue(report['valid'], report)
        self.assertEqual(plan, original)
        self.assertNotIn('dysplasia_assessment',plan)
        plan['dysplasia_assessment'] = None
        self.assertFalse(validate_morphology_plan(plan, planning_input())['validation_performed'])

    def test_pair_specific_atypia_is_still_accepted_in_subtype_plans(self):
        from adenoma_agent.agentflow.stages.stage2_planning.validation import validate_morphology_plan

        data = planning_input()
        data['hypotheses'] = [{'id': 'H1', 'diagnosis': 'TA'},
                              {'id': 'H2', 'diagnosis': 'TVA'},
                              {'id': 'H3', 'diagnosis': 'HP'}]
        plan = valid_plan(data)
        plan.pop('dysplasia_assessment',None)
        plan['morphology_clues'][0].update(
            feature_name='Nuclear pseudostratification with mucin depletion',
            morphological_definition='Elongated crowded nuclei with reduced apical mucin.',
            discriminates=['H1_H3', 'H2_H3'],
            supports_if_present=['H1', 'H2'], opposes_if_present=['H3'],
            retrieval_description='Crypt epithelium with elongated overlapping nuclei and reduced apical mucin.',
            planning_rationale='Separates the two conventional adenoma candidates from HP; does not grade dysplasia.',
        )
        original = copy.deepcopy(plan)
        self.assertTrue(validate_morphology_plan(plan, data)['valid'])
        self.assertEqual(plan, original)

    def test_legacy_flags_do_not_require_root_dysplasia_assessment(self):
        from adenoma_agent.agentflow.stages.stage2_planning.validation import validate_morphology_plan
        plan = valid_plan()
        plan.pop('dysplasia_assessment', None)
        report = validate_morphology_plan(plan, planning_input(), require_dysplasia_assessment=True)
        self.assertFalse(report['validation_performed'])
        self.assertNotIn('dysplasia_assessment', plan)
        plan['dysplasia_assessment'] = {
            'required': True,
            'assessment_targets': ['neoplastic dysplasia presence', 'applicable grade', 'high-grade focus', 'reactive/regenerative atypia differential'],
            'retrieval_descriptions': [
                'Glandular epithelium with nuclear stratification and hyperchromasia.',
                'Epithelial polarity, mucin, and cytologic atypia suitable for grade assessment.',
                'A focused area with marked pleomorphism, atypical mitoses, or solid growth.',
                'Epithelium with preserved polarity and regenerative change in an inflammatory context.',
            ],
            'important_differential': 'Neoplastic dysplasia versus reactive/regenerative atypia.',
        }
        report = validate_morphology_plan(plan, planning_input(), require_dysplasia_assessment=True)
        self.assertTrue(report['valid'], report)

    def test_missing_stage2_dysplasia_field_does_not_disable_independent_runtime_task(self):
        from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
        from adenoma_agent.agentflow.stages.stage3_retrieval.cropper import VirtualROICropper
        from adenoma_agent.agentflow.stages.stage4_description import ScriptedReviewerBackend
        from test_agentflow_v2_runtime import _available_seed, _manifest_row, _write_jsonl

        plan = valid_plan()
        plan.pop('dysplasia_assessment',None)
        planner = DifferentialPlanningStage(ScriptedPlanningBackend([plan]))
        backend = ScriptedReviewerBackend({'Q_MANDATORY_DYSPLASIA': [{'default': 'uncertain'}]})
        runtime = AgentFlowV2Orchestrator(
            stage2_planner=planner, reviewer_backend=backend,
            cropper=VirtualROICropper(), max_actions=2,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _write_jsonl(root / 'manifest.jsonl', [_manifest_row()])
            result = runtime.run('case_001', manifest, dsmil_result=_available_seed(), output_dir=root / 'run')
            self.assertEqual(runtime.last_stage2_result.status, 'ready_for_retrieval')
            self.assertNotIn('dysplasia_assessment', runtime.last_stage2_result.parsed_plan)
            self.assertFalse(any(r.question_id=='Q_MANDATORY_DYSPLASIA' for r in backend.requests))
            self.assertIsNone(runtime.last_dysplasia_assessment)

    def test_stage_entry_keeps_raw_model_output_and_original_priorities(self):
        raw = '\n ' + json.dumps(valid_plan(), ensure_ascii=False) + ' \n'
        with tempfile.TemporaryDirectory() as directory:
            result = DifferentialPlanningStage(ScriptedPlanningBackend([raw])).run(planning_input(), case_id='case', output_dir=directory)
            self.assertEqual(result.status, 'ready_for_retrieval')
            artifact = Path(result.attempts[0]['artifact_dir'])
            self.assertEqual((artifact / 'model_output.txt').read_bytes(), raw.encode())
            self.assertEqual(json.loads((artifact / 'parsed_plan.json').read_text()), valid_plan())

    def test_state_projection_never_serializes_seed_or_evidence_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime, state, ledger, *_ = stage_case(Path(directory))
            projected = build_planning_input(state, ledger.snapshot())
            text = json.dumps(projected)
            for field in ('ranking_score', 'evidence_score', 'prior_score', 'dysplasia_candidate_score', 'discriminators'):
                self.assertNotIn(field, text)
            self.assertFalse(projected['previous_plans'])
            self.assertFalse(projected['observed_evidence'])

    def test_nested_global_context_cannot_reintroduce_prediction_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            _, state, ledger, *_ = stage_case(Path(directory))
            projected = build_planning_input(state, ledger.snapshot())
            projected['global_morphology'] = [{'description': 'Observed crypts', 'provenance': {'prior_score': 0.9}}]
            with self.assertRaisesRegex(ValueError, 'prediction scores'):
                validate_planning_input(projected)
