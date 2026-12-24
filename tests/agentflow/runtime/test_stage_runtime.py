import ast
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from adenoma_agent.agentflow.contracts.domain import PlanDecision, ReviewerAction
from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
from adenoma_agent.agentflow.stages.stage2_planning import DifferentialPlanningStage
from agentflow.fixtures import RasterFixtureCropper as VirtualROICropper
from adenoma_agent.agentflow.stages.stage4_description import ScriptedReviewerBackend
from adenoma_agent.agentflow.storage.state import StateStore
from test_agentflow_v2_llm_planning import ScriptedPlanningBackend
from test_agentflow_v2_runtime import _available_seed, _manifest_row, _write_jsonl

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / 'src/adenoma_agent/agentflow'


class RepeatingSelector:
    def __init__(self): self.calls = 0

    def select(self, result, **context):
        self.calls += 1
        state, snapshot = context['agent_state'], context['snapshot']
        roi = next(roi for roi in context['roi_candidates'] if roi.scale == 5)
        action = ReviewerAction('ACTION_' + str(self.calls), 'Q_CLUE_C01', 'SerratedArchitectureReviewer',
                                'ssl_hp_discrimination', roi.roi_id, 5, ('basal_crypt_dilation',),
                                'Observe selected clue', 1, {})
        return PlanDecision('PLAN_' + str(self.calls), snapshot.snapshot_id, 'invoke_reviewer', (), None,
                            action, False, None, input_state_id=state.state_id,
                            priority_trace={'stage2_clue_id': 'C01'})


class RuntimeBoundaryTest(unittest.TestCase):
    def test_runtime_executes_all_feasible_actions_from_one_plan(self):
        class BatchSelector:
            def select(self, result, **context):
                state, snapshot = context['agent_state'], context['snapshot']
                candidates = [row for row in context['roi_candidates'] if row.scale == 5]
                candidates = candidates + candidates[:1]
                actions = tuple(
                    ReviewerAction('BATCH_' + str(index), 'Q_C0' + str(index),
                                   'SerratedArchitectureReviewer', 'ssl_hp_discrimination',
                                   row.roi_id, 5, ('basal_crypt_dilation',),
                                   'Batch clue ' + str(index), 1, {})
                    for index, row in enumerate(candidates[:2], 1)
                )
                return PlanDecision('PLAN_BATCH', snapshot.snapshot_id, 'invoke_reviewer', (), None,
                                    actions[0], False, None, input_state_id=state.state_id,
                                    selected_actions=actions,
                                    priority_trace={
                                        'stage2_clue_ids': ['C01', 'C02'],
                                        'selected_action_traces': [
                                            {'action_id': action.action_id, 'stage2_clue_id': clue}
                                            for action, clue in zip(actions, ('C01', 'C02'))
                                        ],
                                    })

        backend = ScriptedReviewerBackend({'Q_MANDATORY_DYSPLASIA': [{'default': 'uncertain'}],
                                           'Q_C01': [{'basal_crypt_dilation': 'present'}],
                                           'Q_C02': [{'basal_crypt_dilation': 'present'}]})
        runtime = AgentFlowV2Orchestrator(
            stage2_planner=DifferentialPlanningStage(ScriptedPlanningBackend()),
            stage3_selector=BatchSelector(), reviewer_backend=backend,
            cropper=VirtualROICropper(), max_actions=2,
            task_registry={'dysplasia_screening': {'enabled': False, 'mandatory': True,
                'independent_of_top3': True, 'execution_stage': 'stage_3',
                'requires_vlm_observation': True}},
        )
        from agentflow.fixtures import install_mock_focal_retrieval
        install_mock_focal_retrieval(runtime)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _write_jsonl(root / 'manifest.jsonl', [_manifest_row()])
            result = runtime.run('case_001', manifest, dsmil_result=_available_seed(),
                                 output_dir=root / 'run')
            self.assertFalse(result.plans[0].stop)
            self.assertEqual(len(result.plans[0].selected_actions), 2)
            self.assertEqual(len(backend.requests), 2)
            self.assertEqual(result.final_state_id, StateStore.for_output_dir('case_001', root / 'run').latest.state_id)
    def test_compatibility_paths_reexport_the_same_implementations(self):
        for old, new, symbol in (
            ('dsmil', 'stages.stage1_hypothesis.dsmil', 'DSMILHypothesisAdapter'),
            ('planner', 'stages.stage2_planning.service', 'PlanningAgent'),
            ('roi_candidates', 'stages.stage3_retrieval.candidates', 'ManifestROICandidateBuilder'),
            ('reviewer', 'stages.stage4_description.roi_retrieval_vlm.reviewer', 'HttpReviewerBackend'),
            ('evidence', 'stages.stage5_evidence.engine', 'EvidenceEngine'),
            ('orchestrator_v2', 'runtime.orchestrator', 'AgentFlowV2Orchestrator'),
            ('state', 'storage.state', 'StateStore'),
            ('dysplasia', 'contracts.tasks', 'MandatoryAssessmentTask'),
        ):
            with self.subTest(old=old):
                prefix = 'adenoma_agent.agentflow.'
                self.assertIs(getattr(importlib.import_module(prefix + old), symbol),
                              getattr(importlib.import_module(prefix + new), symbol))

    def test_dependency_boundaries(self):
        for path in (PACKAGE / 'contracts').glob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    self.assertFalse(any((node.module or '').startswith('adenoma_agent.agentflow.' + part)
                                         for part in ('runtime', 'stages', 'storage', 'knowledge')), path)
        # These two files contain re-exports only, retained for existing callers.
        shims = {'stage2_planning/assessment.py', 'stage3_retrieval/conch.py', 'stage0_preprocessing/pipeline.py'}
        for path in (PACKAGE / 'stages').rglob('*.py'):
            relative = path.relative_to(PACKAGE / 'stages')
            if str(relative) in shims: continue
            stage = relative.parts[0]
            for node in ast.walk(ast.parse(path.read_text())):
                if not isinstance(node, ast.ImportFrom): continue
                module = node.module or ''
                if '.stages.' in module:
                    self.assertEqual(module.split('.stages.')[1].split('.')[0], stage, path)
                if stage == 'stage2_planning':
                    self.assertFalse(any(part in module.split('.') for part in ('knowledge', 'legacy', 'morphology_library', 'engine')), path)
        runtime_source = (PACKAGE / 'runtime/orchestrator.py').read_text()
        self.assertNotIn('ledger.append', runtime_source)
        self.assertNotIn('reviewer_backend.invoke', runtime_source)
        self.assertNotIn('cropper.crop(', runtime_source)

    def test_mandatory_and_normal_share_stage_instances(self):
        backend = ScriptedReviewerBackend({'Q_MANDATORY_DYSPLASIA': [{'default': 'uncertain'}],
                                          'Q_SSL_HP_CRYPT_BASE': [{'default': 'present'}]})
        runtime = AgentFlowV2Orchestrator(reviewer_backend=backend, cropper=VirtualROICropper(), max_actions=2)
        from agentflow.fixtures import install_mock_focal_retrieval
        install_mock_focal_retrieval(runtime)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _write_jsonl(root / 'manifest.jsonl', [_manifest_row()])
            with patch.object(runtime.stage4, 'run', wraps=runtime.stage4.run) as describe, \
                 patch.object(runtime.stage5, 'complete_assessment', wraps=runtime.stage5.complete_assessment) as mandatory, \
                 patch.object(runtime.stage5, 'run', wraps=runtime.stage5.run) as normal:
                runtime.run('case_001', manifest, dsmil_result=_available_seed(), output_dir=root / 'run')
            self.assertEqual(describe.call_count, normal.call_count)
            self.assertEqual(mandatory.call_count, 0)
            self.assertEqual(normal.call_count, 0)
            self.assertFalse(any(r.question_id=='Q_MANDATORY_DYSPLASIA' for r in backend.requests))
            self.assertIsNone(runtime.last_dysplasia_assessment)

    def test_accepted_duplicate_stops_and_resume_does_not_reset_budget(self):
        planning = ScriptedPlanningBackend()
        backend = ScriptedReviewerBackend({'Q_MANDATORY_DYSPLASIA': [{'default': 'uncertain'}],
                                          'Q_CLUE_C01': [{'basal_crypt_dilation': 'present'}]})
        runtime = AgentFlowV2Orchestrator(
            stage2_planner=DifferentialPlanningStage(planning), stage3_selector=RepeatingSelector(),
            reviewer_backend=backend, cropper=VirtualROICropper(), max_actions=4,
        )
        from agentflow.fixtures import install_mock_focal_retrieval
        install_mock_focal_retrieval(runtime)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _write_jsonl(root / 'manifest.jsonl', [_manifest_row()])
            inputs = dict(case_id='case_001', five_x_manifest_path=manifest,
                          dsmil_result=_available_seed(), output_dir=root / 'run')
            result = runtime.run(**inputs)
            self.assertTrue(result.plans[-1].stop or result.plans[-1].priority_trace.get('conch_focal_retrieval'))
            self.assertGreaterEqual(len(backend.requests), 2)
            self.assertGreaterEqual(len(planning.calls), 2)

            before = StateStore.for_output_dir('case_001', root / 'run').latest
            self.assertGreaterEqual(before.budget['actions_used'], 1)
            self.assertTrue(before.evidence_history)
            runtime.max_actions = 1
            resumed = runtime.run(**inputs)
            after = StateStore.for_output_dir('case_001', root / 'run').latest
            self.assertGreaterEqual(after.budget['actions_used'], before.budget['actions_used'])
            self.assertEqual(resumed.plans[-1].termination_status, 'budget_stop')
            self.assertGreaterEqual(len(backend.requests), 2)
            self.assertGreaterEqual(len(planning.calls), 2)

    def test_unknown_runtime_version_is_rejected_before_model_invocation(self):
        backend = ScriptedReviewerBackend({})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            root.joinpath('run_manifest.json').write_text(json.dumps({'stage_runtime_version': 'unknown'}))
            runtime = AgentFlowV2Orchestrator(reviewer_backend=backend)
            with self.assertRaisesRegex(ValueError, 'runtime version'):
                runtime.run('case_001', root / 'missing_manifest', output_dir=root)
            self.assertFalse(backend.requests)
