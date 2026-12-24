"""Direct workflow replaces calibrated two-condition iteration with single-pass fusion.

Legacy mathematical policy unit coverage remains in stage5/test_two_condition_decision.py.
"""
import json
from dataclasses import replace
from types import SimpleNamespace as NS
import pytest
from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
from adenoma_agent.agentflow.stages.stage5_evidence.deepseek import DeepSeekStage5Diagnosis
from adenoma_agent.agentflow.storage.state import StateStore
from agentflow.fixtures import RasterFixtureCropper
from agentflow.test_direct_11class import direct_fixture
from test_agentflow_v2_runtime import _manifest_row, _write_jsonl


def runtime(**kwargs):
    chief=DeepSeekStage5Diagnosis(NS(generate=lambda *a:pytest.fail('No evidence must not invoke a model')),mode='score_fusion',evidence_assessment_enabled=False)
    return AgentFlowV2Orchestrator(stage5_mode='direct',stage5_diagnosis=chief,
        output_policy='single_pass_global_argmax_v1',cropper=RasterFixtureCropper(),max_actions=0,**kwargs)


def run(r,tmp_path):
    return r.run('case',_write_jsonl(tmp_path/'manifest.jsonl',[_manifest_row()]),dsmil_result=direct_fixture(),output_dir=tmp_path/'run')


def test_direct_uses_original_uncalibrated_mil(tmp_path):
    result=run(runtime(),tmp_path)
    p=result.chief_decision.research_prediction
    assert p['dataset_prediction']['probabilities']==direct_fixture().dsmil_prediction
    assert p['hypothesis_id']=='H_TAD'
    assert p['score_type']=='uncalibrated_probability'


def test_direct_caps_planning_rounds():
    assert runtime(max_planning_rounds=100).max_planning_rounds==1


def test_no_independent_task_even_with_enabled_legacy_registry(tmp_path):
    r=runtime(task_registry={'dysplasia_screening':{'enabled':True}})
    run(r,tmp_path)
    assert r.last_dysplasia_assessment is None
    assert not (tmp_path/'run/assessments/dysplasia').exists()


def test_zero_dysplasia_budget_does_not_change_distribution(tmp_path):
    result=run(runtime(dysplasia_max_actions=0),tmp_path)
    assert result.chief_decision.research_prediction['dataset_prediction']['label']=='TAD'


def test_resume_preserves_complete_eleven_class_state(tmp_path):
    first=run(runtime(),tmp_path);second=run(runtime(),tmp_path)
    assert first.chief_decision.research_prediction==second.chief_decision.research_prediction
    state=StateStore.for_output_dir('case',tmp_path/'run').latest
    assert len(state.hypotheses)==11 and state.dysplasia_assessment is None


def test_workflow_fingerprint_rejects_legacy_resume(tmp_path):
    run(runtime(),tmp_path)
    with pytest.raises(ValueError,match='workflow|policy|fingerprint'):
        run(runtime(workflow_mode='unified_stage1_5_dysplasia'),tmp_path)


def test_final_prediction_has_no_static_assessment_gate(tmp_path):
    result=run(runtime(),tmp_path)
    assert result.chief_decision.research_prediction['status']=='available'
    assert result.chief_decision.dysplasia_decision=={}
