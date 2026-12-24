import pytest
from adenoma_agent.agentflow.stages.stage5_evidence.global_argmax import *
from adenoma_agent.agentflow.stages.stage1_hypothesis.dsmil import DSMIL_CLASS_LABELS


def mil():
    p = dict.fromkeys(DSMIL_CLASS_LABELS, 0.)
    p.update(SSL=.3, SSLD=.3, HP=.4)
    return p


def run(result=None, saved=None, **kw):
    return prediction(result or dict(status='available', source='stage5_probability_fusion_v1', probabilities=mil()),
                      saved, source_snapshot='snapshot', candidates=['H_HP'], **kw)


def test_direct_global_classes_are_independent():
    p=run()
    assert p['morphology_label']=='H_HP' and p['scores']['H_SSL']==.3 and p['scores']['H_SSLD']==.3
    assert p['dataset_prediction']['label']=='HP'
    assert p['calibration_status']=='unavailable'
    assert p['active_candidate_coverage']['winner_in_active_candidates']
    assert 'dysplasia' not in p


def test_unique_source_and_tie():
    scores=dict.fromkeys(ORDER, 0.)
    scores.update(H_SSL=.5,H_HP=.5)
    assert select(scores,'uncalibrated_probability')==('H_SSL',['H_SSL','H_HP'])
    scores['H_TVA']=10
    assert select(scores,'ranking_score')[0]=='H_TVA'
    with pytest.raises(ValueError):select(scores,'uncalibrated_probability')


@pytest.mark.parametrize('bad', [None, {}, {'SSL':1}, dict.fromkeys(DSMIL_CLASS_LABELS,float('nan')), dict.fromkeys(DSMIL_CLASS_LABELS,float('inf')), dict.fromkeys(DSMIL_CLASS_LABELS,-1), dict.fromkeys(DSMIL_CLASS_LABELS,1)])
def test_invalid_results_unavailable(bad):
    p=run(dict(status='available',source='stage5_probability_fusion_v1',probabilities=bad),bad)
    assert p['status']=='unavailable' and p['morphology_label'] is None


@pytest.mark.parametrize('reason',['no_valid_evidence','fusion_failed','chief_explanation_failed'])
def test_exact_fallback_preserves_failure(reason):
    p=run(dict(status='unavailable',failure_reason=reason),mil(),limitations=['task failed','warning'])
    assert p['source']=='mil_only_fallback'
    assert p['dataset_prediction']['probabilities']==mil()
    assert p['fusion_failure']==reason
    assert 'task failed' in p['limitations']
    assert p['termination_status']=='single_pass_completed'


def test_provenance_required():
    p=prediction({},mil(),source_snapshot=None)
    assert p['status']=='unavailable'


def test_termination_roundtrip():
    from adenoma_agent.agentflow.contracts.state import TerminationState
    t=TerminationState(decision='single_pass_completed',reason='sealed')
    assert TerminationState(**t.to_dict())==t


@pytest.mark.parametrize('status', ['cancelled', 'running', 'pending'])
def test_incomplete(status):
    assert run(execution_status=status)['status']=='unavailable'


def test_runtime_and_resume(tmp_path):
    import json
    from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
    from adenoma_agent.agentflow.stages.stage5_evidence.deepseek import DeepSeekStage5Diagnosis
    from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import read_prediction
    from agentflow.stage5.test_probability_fusion import Backend
    from agentflow.fixtures import RasterFixtureCropper
    from test_agentflow_v2_runtime import _available_seed, _manifest_row, _write_jsonl
    chief=DeepSeekStage5Diagnosis(Backend(),mode='probability_fusion',evidence_assessment_enabled=False)
    runtime=AgentFlowV2Orchestrator(stage5_mode='direct',stage5_diagnosis=chief,
        output_policy=VERSION,cropper=RasterFixtureCropper(),max_actions=0,
        task_registry={'dysplasia_screening':{'enabled':False,'mandatory':True,'independent_of_top3':True,
        'execution_stage':'stage_3','requires_vlm_observation':True}})
    manifest=_write_jsonl(tmp_path/'manifest.jsonl',[_manifest_row()])
    result=runtime.run('case_001',manifest,dsmil_result=_available_seed(),output_dir=tmp_path/'run')
    decision=json.loads((tmp_path/'run/chief/final_decision.json').read_text())
    saved=json.loads((tmp_path/'run/run_manifest.json').read_text())
    p=read_prediction(decision)
    assert p==saved['research_prediction']==result.chief_decision.research_prediction
    assert p['status']=='available' and p['termination_status']=='single_pass_completed'
    assert chief.agent.backend.calls==0
    legacy=AgentFlowV2Orchestrator(stage5_mode='direct',max_actions=0)
    with pytest.raises(ValueError,match='policy|fingerprint'):
        legacy.run('case_001',manifest,dsmil_result=_available_seed(),output_dir=tmp_path/'run')
