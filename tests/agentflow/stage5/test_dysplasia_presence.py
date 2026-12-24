"""Synthetic presence protocol fixtures, never real model validation."""
import copy
import json
import tempfile
from dataclasses import replace
from pathlib import Path
import pytest
from agentflow.fixtures import stage_case
from adenoma_agent.agentflow.contracts.tasks import MandatoryAssessmentTask, payload_hash
from adenoma_agent.agentflow.contracts.dysplasia_planning import validate_dysplasia_plan
from adenoma_agent.agentflow.stages.stage2_planning.validation import validate_morphology_plan
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import ScriptedReviewerBackend, ReviewerContractError, HttpReviewerBackend
from adenoma_agent.agentflow.stages.stage5_evidence.dysplasia_interpreter import interpret_task
from adenoma_agent.agentflow.runtime.tasks import run_mandatory_screening
from adenoma_agent.agentflow.storage.assessments import DysplasiaAssessmentStore
from test_agentflow_v2_llm_planning import planning_input, valid_plan

PROFILE = 'standard_colorectal_dysplasia_presence_v1'

def plan():
    return {'required': True, 'assessment_profile': PROFILE, 'assessment_targets': ['dysplasia_presence'],
            'retrieval_descriptions': ['Crowded epithelium with elongated stratified nuclei and reduced polarity.']}

def case(root, status='present'):
    backend = ScriptedReviewerBackend({'Q_MANDATORY_DYSPLASIA': [{'dysplasia_presence': status}]})
    runtime, state, ledger, _, candidates, _ = stage_case(root, backend=backend)
    store = DysplasiaAssessmentStore('case_001', initial_task=MandatoryAssessmentTask('presence-synthetic', 'case_001',
        assessment_profile=PROFILE, source_pointer='/dysplasia_assessment'))
    pairs = runtime.stage3.mandatory_candidates(candidates)
    roi, parent = pairs[0]
    task = runtime.stage3.prepare_mandatory(store.task, roi, parent, 'synthetic-attempt').tasks[0]
    return runtime, state, ledger, store, candidates, task, backend


def test_new_and_explicit_legacy_plan_dispatch():
    p = valid_plan(); p['dysplasia_assessment'] = plan()
    assert validate_dysplasia_plan(p['dysplasia_assessment'])[0]
    for key, value in [('assessment_profile', 'wrong'), ('assessment_targets', ['high_grade_focus']), ('assessment_targets', []), ('retrieval_descriptions', [])]:
        bad = copy.deepcopy(p); bad['dysplasia_assessment'][key] = value
        assert not validate_dysplasia_plan(bad['dysplasia_assessment'])[0]
        assert not validate_morphology_plan(bad, planning_input())['validation_performed']
    old = {'required': True, 'assessment_profile': 'standard_colorectal_dysplasia_v1',
           'assessment_targets': ['neoplastic dysplasia presence', 'low high grade', 'high grade focus', 'reactive regenerative'],
           'retrieval_descriptions': ['Intact epithelium.'], 'important_differential': 'Reactive atypia'}
    p['dysplasia_assessment'] = old
    assert validate_dysplasia_plan(old)[0]
    assert not validate_morphology_plan(p, planning_input())['validation_performed']


@pytest.mark.parametrize('status,assessment,presence', [('present','resolved','present'),
    ('absent','resolved','absent_in_reviewed_tissue'), ('uncertain','indeterminate','indeterminate'),
    ('not_evaluable','not_evaluable','not_evaluable')])
def test_observe_interpret_serialize_without_subtype_effect(status, assessment, presence):
    with tempfile.TemporaryDirectory() as root:
        runtime, state, ledger, store, candidates, task, backend = case(Path(root), status)
        updated, used = run_mandatory_screening(store, candidates, runtime.stage3.preparer.prepare,
            backend, runtime.registry, runtime.schema_validator, 1,
            stage3=runtime.stage3, stage4=runtime.stage4, stage5=runtime.stage5)
        assert used == 1
        assert updated.workflow_status == 'completed', updated.failure_reason
        assert updated.assessment_status == assessment
        assert updated.dysplasia_presence == presence
        assert updated.grade_status == 'not_assessed' and updated.extent_status == 'not_quantified'
        assert updated.scope == 'reviewed_tissue'
        request = backend.requests[0]
        assert request.target_features == ('dysplasia_presence',)
        assert request.task_profile == 'dysplasia_presence_screening'
        assert task.provenance['source_pointer'] == '/dysplasia_assessment'
        assert request.primary_roi.scale == 20 and request.context_views[0][1].scale == 10
        runtime.stage5.ingest_assessment(updated, ledger)
        after = runtime.evidence_engine.update(replace(state, dysplasia_assessment=updated), ledger.snapshot())
        assert all(h.evidence_score == state.hypothesis(h.hypothesis_id).evidence_score for h in after.hypotheses)
        assert not after.evidence_effects
        assert MandatoryAssessmentTask.from_dict(updated.to_dict()) == updated
        assert all(x.grade is None and x.superimposed_high_grade == 'not_assessed' for x in updated.subtype_interpretations)
        if status in ('uncertain','not_evaluable'):
            assert not updated.ready_for('H_TA')


@pytest.mark.parametrize('max_actions,candidates_empty', [(0,False),(1,True)])
def test_no_observation_is_unassessed(max_actions, candidates_empty):
    with tempfile.TemporaryDirectory() as root:
        runtime, _, _, store, candidates, _, backend = case(Path(root))
        task, used = run_mandatory_screening(store, () if candidates_empty else candidates, runtime.stage3.preparer.prepare,
            backend, runtime.registry, runtime.schema_validator, max_actions,
            stage3=runtime.stage3,stage4=runtime.stage4,stage5=runtime.stage5)
        assert task.workflow_status == 'blocked' and task.assessment_status == 'unassessed'
        assert not task.observations and used == 0


def test_strict_targets_and_grade_rejection():
    with tempfile.TemporaryDirectory() as root:
        runtime, _, _, _, _, task, backend = case(Path(root))
        request = runtime.stage4.prepare_request(task)
        observation = backend.invoke(request)
        for findings in ((), observation.findings*2, (replace(observation.findings[0], feature_id='high_grade_focus'),)):
            with pytest.raises(ReviewerContractError):
                runtime.registry.validate_observation(request, replace(observation, findings=findings))
        with pytest.raises(ReviewerContractError):
            runtime.registry.validate_observation(request, replace(observation, findings=(replace(observation.findings[0], evidence_text='High-grade dysplasia present.'),)))
        prompt = HttpReviewerBackend._prompt(request)
        assert 'Evaluate only dysplasia_presence' in prompt
        assert 'Do not return grades' in prompt


def test_protocol_cache_identity_and_refuse_reinterpretation():
    from adenoma_agent.agentflow.runtime.tasks import register_mandatory_tasks
    with tempfile.TemporaryDirectory() as root:
        old = register_mandatory_tasks('case')
        new = register_mandatory_tasks('case', assessment_profile=PROFILE)
        assert old.task.task_id != new.task.task_id
        assert old.task.target_features != new.task.target_features
        with pytest.raises(ValueError, match='protocol changed'):
            old.save(replace(old.task, assessment_profile=PROFILE), 'invalid-reinterpretation')


def test_chief_presence_cannot_add_grading_or_extent():
    from adenoma_agent.agentflow.stages.stage5_evidence.deepseek import DeepSeekChiefValidator
    payload = {'dysplasia_evidence': {'assessment_profile': PROFILE}, 'candidate_hypotheses': []}
    valid = {'rationale': 'Presence is uncertain within the reviewed ROI.', 'claims': []}
    validator = DeepSeekChiefValidator()
    assert validator.validate(valid, payload=payload)['explanation_status'] == 'validated'
    for bad in (dict(valid, grade='low_grade'), dict(valid, extent=0.5),
                dict(valid, rationale='High-grade dysplasia present.'),
                dict(valid, rationale='Whole-slide negative.')):
        assert validator.validate(bad, payload=payload)['explanation_status'] == 'validation_failed'


def test_call_failure_not_not_evaluable_observation():
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import UnavailableReviewerBackend
    with tempfile.TemporaryDirectory() as root:
        runtime, _, _, store, candidates, _, _ = case(Path(root))
        runtime.stage4.backend = UnavailableReviewerBackend()
        task, _ = run_mandatory_screening(store, candidates, runtime.stage3.preparer.prepare,
            runtime.stage4.backend, runtime.registry, runtime.schema_validator, 1,
            stage3=runtime.stage3,stage4=runtime.stage4,stage5=runtime.stage5)
        assert task.workflow_status == 'failed'
        assert task.assessment_status == 'unassessed' and not task.observations


def test_direct_without_root_executes_presence_in_single_pass():
    from agentflow.runtime.test_two_condition_runtime import runtime, run
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory)
        r=runtime(dysplasia_max_actions=0,task_registry={'dysplasia_screening':{'enabled':True}})
        result=run(r,root)
        assert r.last_dysplasia_assessment is None
        assert not (root/'run/dysplasia/unified_handoff.json').exists()
        assert not (root/'run/assessments/dysplasia/latest.json').exists()
        assert result.chief_decision.dysplasia_decision=={}
        assert result.chief_decision.research_prediction['status']=='available'


@pytest.mark.parametrize('text,valid', [
    ('It does not establish whole-slide absence of dysplasia.', True),
    ('Grade was not assessed; cannot determine high-grade dysplasia.', True),
    ('Only reviewed ROI; grade not assessed.', True),
    ('Whole-slide negative.', False),
    ('High-grade dysplasia present.', False),
    ('It does not establish whole-slide absence of dysplasia, but high-grade dysplasia is present.', False),
    ('Cannot determine high-grade dysplasia, but whole-slide negative.', False),
])
def test_presence_bounded_limitations(text, valid):
    from adenoma_agent.agentflow.stages.stage5_evidence.deepseek import DeepSeekChiefValidator
    result = DeepSeekChiefValidator().validate({'rationale': text, 'claims': []},
        payload={'dysplasia_evidence': {'assessment_profile': PROFILE}})
    assert (result['explanation_status'] == 'validated') == valid


def test_presence_never_implies_candidate_requirement_or_conflict():
    with tempfile.TemporaryDirectory() as root:
        runtime, _, _, store, candidates, _, backend = case(Path(root), 'absent')
        task, _ = run_mandatory_screening(store, candidates, runtime.stage3.preparer.prepare,
            backend, runtime.registry, runtime.schema_validator, 1,
            stage3=runtime.stage3, stage4=runtime.stage4, stage5=runtime.stage5)
        assert task.workflow_status == 'completed' and task.assessment_status == 'resolved'
        assert task.dysplasia_presence == 'absent_in_reviewed_tissue'
        assert all(x.context_consistency == 'indeterminate' for x in task.subtype_interpretations)
        assert all(not task.ready_for(x.hypothesis_id) for x in task.subtype_interpretations)
        row = task.observations[0]
        other = copy.deepcopy(row)
        other['observation']['findings'][0]['status'] = 'present'
        other['observation']['observation_id'] += '_other'
        other['sha256'] = payload_hash(other['observation'])
        conflict = interpret_task(replace(task, observations=(row, other), observation_ids=(row['observation']['observation_id'], other['observation']['observation_id'])))
        assert conflict.assessment_status == 'conflicting'
        other['observation']['primary_roi_id'] += '_other'
        other['sha256'] = payload_hash(other['observation'])
        assert interpret_task(replace(task, observations=(row, other), observation_ids=(row['observation']['observation_id'], other['observation']['observation_id']))).assessment_status == 'resolved'


@pytest.mark.parametrize('finding,valid', [('absent', True), ('absent_in_reviewed_tissue', True),
    ('not_identified_in_reviewed_tissue', True), ('uncertain', False), ('not_evaluable', False)])
def test_presence_finding_equivalence(finding, valid):
    from adenoma_agent.agentflow.stages.stage5_evidence.deepseek import DeepSeekChiefValidator
    payload={'dysplasia_evidence': {'assessment_profile': PROFILE,
        'accepted_assessment_results': [{'evidence_id':'E','feature':'dysplasia_presence','status':'absent'}]}}
    result=DeepSeekChiefValidator().validate({'rationale':'Local observation.', 'claims':[
        {'feature':'dysplasia_presence','observed_finding':finding,'evidence_ids':['E'],
         'observation_scope':'reviewed_tissue','claim_type':'limitation'}]},payload=payload)
    assert (result['explanation_status']=='validated') == valid
    if not valid:
        assert result['validation_errors'][0]['json_pointer']=='/claims/0/observed_finding'


@pytest.mark.parametrize('mode,status', [('validation','validation_failed'), ('transport','generation_failed'),
    ('length','incomplete_generation'), ('json','json_parse_failed')])
def test_explanation_attempt_failure_audit(mode,status):
    from types import SimpleNamespace
    from adenoma_agent.agentflow.stages.stage5_evidence.deepseek import DeepSeekDirectChiefAgent
    class Backend:
        def generate(self,*args):
            if mode=='transport': raise RuntimeError('transport unavailable')
            return SimpleNamespace(answer=lambda: 'invalid' if mode=='json' else json.dumps({'rationale':'Whole-slide negative.'}),
                finish_reason='length' if mode=='length' else 'stop',usage={'output_tokens':10})
    with tempfile.TemporaryDirectory() as root:
        raw, actual=DeepSeekDirectChiefAgent(Backend()).call({'dysplasia_evidence':{'assessment_profile':PROFILE}},
            case_id='synthetic',output_dir=root)
        assert actual==status
        attempts=list((Path(root)/'stage5_chief').glob('explanation_attempt_*'))
        assert len(attempts)==2
        for attempt in attempts:
            report=json.loads((attempt/'validation.json').read_text())
            assert report['explanation_status']==status
            if mode=='validation': assert report['validation_failures'] and report['validation_errors']
            assert json.loads((attempt/'attempt_status.json').read_text())['status']==status
