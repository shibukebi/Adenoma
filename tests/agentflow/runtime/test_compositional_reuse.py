"""Offline regression for shared all-patch inference across clue rounds."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from adenoma_agent.agentflow.contracts import PlanDecision, ReviewerAction
from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
from adenoma_agent.agentflow.stages.stage2_planning import DifferentialPlanningStage
from adenoma_agent.agentflow.stages.stage3_retrieval.cropper import VirtualROICropper
from adenoma_agent.agentflow.stages.stage4_description import ScriptedReviewerBackend
from adenoma_agent.agentflow.stages.stage4_description.assessment import AssessmentDescriptionDispatcher
from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.conch import ConchZeroShotAllPatchClient
from adenoma_agent.agentflow.stages.stage5_evidence.service import EvidenceUpdateStage
from adenoma_agent.agentflow.storage.state import StateStore
from test_agentflow_v2_llm_planning import ScriptedPlanningBackend, valid_plan
from test_agentflow_v2_runtime import _available_seed, _manifest_row, _write_jsonl


class FixtureClient(ConchZeroShotAllPatchClient):
    def measure_hierarchical(self, patches, **kwargs):
        from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.hierarchical import measure
        self.session.calls.append({'patches': list(patches)})
        class Scores:
            def gate(self, p): return dict(s_villous=0, s_tubular=0, s_serrated=-1, logit_scale=1)
            def conventional(self, p, scores): return 'villous'
        return measure(patches, Scores(), **kwargs)


COMPONENTS = ('villous_architecture', 'tubular_architecture')


class ConchSession:
    def __init__(self):
        self.calls = []

    def post(self, endpoint, *, json, timeout):
        self.calls.append(copy.deepcopy(json))
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {
            'predictions': [{'label': json['labels'][0], 'confidence': .9}
                            for _ in json['image_paths']],
        })


class RatioPlanningBackend(ScriptedPlanningBackend):
    def generate(self, messages, request_id, artifact_dir, generation_config):
        plan = valid_plan(json.loads(messages[1]['content']))
        for index, feature in enumerate(('Villous architecture', 'Tubular architecture')):
            plan['morphology_clues'][index].update(feature_name=feature)
        plan['clue_assessment_specs'] = [dict(clue_id='C0'+str(i+1), assessment_type='COMPOSITIONAL_RATIO', assessment_question='Measure architecture composition', aggregation_policy='representative_region_ratio', minimum_regions=3, representative_sampling=True, target_components=list(COMPONENTS), ratio_definition='patch count fractions') for i in range(2)]
        self.responses.append(plan)
        return super().generate(messages, request_id, artifact_dir, generation_config)


class RatioSelector:
    def select(self, result, **context):
        state, snapshot = context['agent_state'], context['snapshot']
        used = {row.get('clue_id') for row in state.review_history}
        clue_id = next((clue for clue in ('C01', 'C02') if clue not in used), None)
        if clue_id is None:
            return PlanDecision('STOP_' + result.invocation_id, snapshot.snapshot_id, 'stop', (),
                None, None, True, 'no_useful_action', input_state_id=state.state_id,
                termination_status='unresolved_stop')
        roi = next(row for row in context['roi_candidates'] if row.scale == 5)
        action = ReviewerAction('ACTION_' + clue_id, 'Q_' + clue_id, 'SerratedArchitectureReviewer',
            'ssl_hp_discrimination', roi.roi_id, 5, ('basal_crypt_dilation',), 'Fixture clue', 1, {})
        return PlanDecision('PLAN_' + result.invocation_id, snapshot.snapshot_id, 'invoke_reviewer', (),
            None, action, False, None, input_state_id=state.state_id,
            priority_trace={'stage2_clue_id': clue_id})


class GlobalVirtualCropper(VirtualROICropper):
    def crop_context(self, roi, output_dir, magnification, pixels, mark_roi):
        from dataclasses import replace
        assert magnification == 2.5 and pixels == 256 and mark_roi is False
        return replace(roi, scale=magnification, pixel_dimensions=(pixels, pixels), mpp=4.)


class CompositionalReuseTest(unittest.TestCase):
    def runtime(self, session, *, max_actions=3):
        runtime = AgentFlowV2Orchestrator(
            stage2_planner=DifferentialPlanningStage(RatioPlanningBackend()),
            stage3_selector=RatioSelector(), cropper=GlobalVirtualCropper(),
            reviewer_backend=ScriptedReviewerBackend({}), max_actions=max_actions,
            conch_client=FixtureClient(session=session, model_version='fixture-v1'),
            task_registry={'dysplasia_screening': {'enabled': False, 'mandatory': True,
                'independent_of_top3': True, 'execution_stage': 'stage_3', 'requires_vlm_observation': True}},
        )

        runtime.stage3._augment_image_qc = lambda candidates: candidates
        return runtime

    def run_case(self, runtime, root):
        manifest = root / 'manifest.jsonl'
        if not manifest.exists():
            _write_jsonl(manifest, [_manifest_row()])
        return runtime.run('case_001', manifest, dsmil_result=_available_seed(), output_dir=root / 'run')

    def assert_shared_measurement(self, root):
        state = StateStore.for_output_dir('case_001', root / 'run').latest
        first, second = state.review_history
        self.assertEqual([first['clue_id'], second['clue_id']], ['C01', 'C02'])
        self.assertEqual(first['execution_status'], 'observed')
        self.assertEqual(second['execution_status'], 'reused')
        self.assertFalse(second['model_invoked'])
        self.assertEqual(first['evidence_ids'], second['evidence_ids'])
        self.assertEqual(first['inference_key'], second['inference_key'])
        self.assertEqual(second['inference_task_id'], first['task_id'])
        self.assertEqual(set(first['clue_ids']), {'C01', 'C02'})
        self.assertEqual(len(state.evidence_history), 1)
        self.assertEqual(state.assessment_results[0].observation_count, 1)
        # Existing action budgets count selected clue steps, including reuse.
        self.assertEqual(state.budget['actions_used'], 2)
        rows = [json.loads(line) for line in (root / 'run/ledger/evidence.jsonl').read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        result = json.loads((root / 'run/retrieval/conch_ratio/ACTION_C02.json').read_text())
        self.assertFalse(result['provenance']['model_invoked'])
        traces = [json.loads(line) for line in (root / 'run/trace/events.jsonl').read_text().splitlines()]
        self.assertTrue(any(row.get('action') == 'reuse_conch_compositional_ratio' for row in traces))

    def test_two_clues_across_rounds_make_one_http_call_and_one_measurement(self):
        session = ConchSession()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = self.run_case(self.runtime(session), root)
            self.assertEqual(len(session.calls), 1)
            self.assertEqual(result.plans[-1].termination_status, 'unresolved_stop')
            self.assert_shared_measurement(root)

    def test_fresh_runtime_reuses_persisted_measurement_after_resume(self):
        first_session, resumed_session = ConchSession(), ConchSession()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.run_case(self.runtime(first_session, max_actions=1), root)
            self.run_case(self.runtime(resumed_session), root)
            self.assertEqual(len(first_session.calls), 1)
            self.assertFalse(resumed_session.calls)
            self.assert_shared_measurement(root)

    @staticmethod
    def task(clue_id='C01', case_id='case_001', lesion_id=None):
        return SimpleNamespace(case_id=case_id, task_id='TASK_' + clue_id,
            assessment_route='conch_zero_shot_all_patches',
            assessment_spec={'clue_id': clue_id, 'target_components': COMPONENTS},
            primary_roi=SimpleNamespace(metadata={'lesion_id': lesion_id}), provenance={})

    def test_input_changes_trigger_new_inference_even_when_clue_id_is_reused(self):
        for change in ('case', 'lesion', 'device', 'patch', 'magnification', 'image'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'patch.png'
                path.write_bytes(b'original fixture image bytes')
                patches = [{'patch_id': 'P1', 'image_path': str(path), 'magnification': 5}]
                session = ConchSession()
                client = FixtureClient(session=session, model_version='fixture-v1')
                dispatcher = AssessmentDescriptionDispatcher(None, client)
                task = self.task()
                first = dispatcher.run(task, conch_patches=patches)
                if change == 'case': task.case_id = 'different_case'
                if change == 'lesion': task.primary_roi.metadata['lesion_id'] = 'L2'
                if change == 'device': client.hierarchical_device = 'cpu'
                if change == 'endpoint': client.endpoint = 'http://localhost:9999/predict'
                if change == 'labels': task.assessment_spec['target_components'] = ('other', 'components')
                if change == 'patch': patches[0]['patch_id'] = 'P2'
                if change == 'magnification': patches[0]['magnification'] = 10
                if change == 'image': path.write_bytes(b'changed bytes at the same path')
                second = dispatcher.run(task, conch_patches=patches, previous_results=(first.to_dict(),))
                self.assertEqual(len(session.calls), 2)
                self.assertTrue(second.provenance['model_invoked'])
                self.assertNotEqual(first.provenance['inference_key'], second.provenance['inference_key'])

    def test_unverified_paths_are_not_reused(self):
        session = ConchSession()
        dispatcher = AssessmentDescriptionDispatcher(None, FixtureClient(session=session))
        patches = [{'patch_id': 'P1', 'image_path': '/nonexistent/unverified-fixture.png'}]
        first = dispatcher.run(self.task(), conch_patches=patches)
        second = dispatcher.run(self.task('C02'), conch_patches=patches, previous_results=(first.to_dict(),))
        self.assertIsNone(first.provenance['inference_key'])
        self.assertTrue(second.provenance['model_invoked'])
        self.assertEqual(len(session.calls), 2)

    def test_historical_results_without_input_fingerprint_are_not_assumed_identical(self):
        session = ConchSession()
        dispatcher = AssessmentDescriptionDispatcher(None, FixtureClient(session=session))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'patch.png'
            path.write_bytes(b'fixture')
            patches = [{'patch_id': 'P1', 'image_path': str(path)}]
            first = dispatcher.run(self.task(), conch_patches=patches).to_dict()
            first['provenance'].pop('inference_key')
            second = dispatcher.run(self.task('C02'), conch_patches=patches, previous_results=(first,))
            self.assertTrue(second.provenance['model_invoked'])
            self.assertEqual(len(session.calls), 2)

    def test_inactive_or_unaccepted_measurements_are_not_reuse_candidates(self):
        row = SimpleNamespace(evidence_id='MEASUREMENT', evidence_type='conch_compositional_ratio',
            status='measurement', metadata={'review_status': 'accepted'})
        state = SimpleNamespace(active_evidence_ids=('MEASUREMENT',))
        snapshot = SimpleNamespace(records=(row,))
        self.assertEqual(EvidenceUpdateStage.compositional_measurements(state, snapshot), (row,))
        state.active_evidence_ids = ()
        self.assertFalse(EvidenceUpdateStage.compositional_measurements(state, snapshot))
        state.active_evidence_ids = ('MEASUREMENT',)
        for status in ('pending', 'rejected'):
            row.metadata['review_status'] = status
            self.assertFalse(EvidenceUpdateStage.compositional_measurements(state, snapshot))


if __name__ == '__main__':
    unittest.main()


def test_partial_retry_supersedes_previous_measurement(tmp_path):
    from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.hierarchical import measure
    harness=CompositionalReuseTest()
    runtime=harness.runtime(ConchSession())
    calls=[]
    def classify(patches, **kwargs):
        calls.append(1)
        class Scores:
            def gate(self,p):
                if len(calls)==1 and p['patch_id']=='patch_002': raise ValueError('transient failure')
                return dict(s_villous=0,s_tubular=0,s_serrated=-1,logit_scale=1)
            def conventional(self,p,s): return 'villous'
        return measure(patches,Scores(),**kwargs)
    runtime.conch_client.measure_hierarchical=classify
    second=dict(_manifest_row(),patch_id='patch_002')
    _write_jsonl(tmp_path/'manifest.jsonl',[_manifest_row(),second])
    harness.run_case(runtime,tmp_path)
    state=StateStore.for_output_dir('case_001',tmp_path/'run').latest
    assert len(calls)==2
    assert [x['coverage']['status'] for x in state.review_history]==['partial','complete']
    rows=[json.loads(line) for line in (tmp_path/'run/ledger/evidence.jsonl').read_text().splitlines()]
    assert len(rows)==2
    assert rows[0]['record']['evidence_id'] in state.active_evidence_ids
    assert rows[1]['record']['evidence_id'] in state.active_evidence_ids
    assert len(state.assessment_results)==2 and all(a.observation_count==1 for a in state.assessment_results)


def test_runtime_ratio_uses_canonical_image_qc(tmp_path):
    from dataclasses import replace
    harness=CompositionalReuseTest(); session=ConchSession(); runtime=harness.runtime(session)
    def qc(candidates):
        return tuple(replace(c,metadata=dict(c.metadata,roi_qc_status='fail' if c.scale==5 and c.source_patch_ids==('patch_002',) else 'pass')) for c in candidates)
    runtime.stage3._augment_image_qc=qc
    _write_jsonl(tmp_path/'manifest.jsonl',[_manifest_row(),dict(_manifest_row(),patch_id='patch_002')])
    harness.run_case(runtime,tmp_path)
    payload=json.loads((tmp_path/'run/retrieval/conch_ratio/ACTION_C01.json').read_text())
    assert payload['coverage']['source_patch_count']==2
    # The production low-power path uses a fresh physical grid, with its own QC.
    assert payload['coverage']['source_patch_count']==payload['coverage']['qc_pass_count']+payload['coverage']['qc_excluded_count']
    assert payload['coverage']['classified_patch_count']==payload['coverage']['qc_pass_count']
