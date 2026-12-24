from types import SimpleNamespace
import json
import pytest
from adenoma_agent.agentflow.stages.stage1_hypothesis.dsmil import (
    DSMIL_CLASS_LABELS, DSMILAdapterResult, DSMILHypothesisSeed,
    direct_11class_probabilities, deterministic_top3, normalized_entropy)
from adenoma_agent.agentflow.stages.stage1_hypothesis.early_exit import evaluate, validate_config


def fixture(top=.91):
    p=dict.fromkeys(DSMIL_CLASS_LABELS,0.)
    p.update(TAD=top, **{'Tubular adenoma': round(1-top, 12)})
    mapped=direct_11class_probabilities(p)
    seeds=tuple(DSMILHypothesisSeed('s'+str(i),'UNI-DSMIL','offline',h,v,i,'fixture','uncalibrated')
                for i,(h,v) in enumerate(deterministic_top3(mapped),1))
    return DSMILAdapterResult('case','available',p,mapped,seeds,normalized_entropy(mapped),
        {'model_version':'offline','id':'/tmp/checkpoint'}, {'source':'fixture'},'uncalibrated').to_dict()


adapter=SimpleNamespace(config=dict(source_model='UNI-DSMIL',model_version='offline',checkpoint_path='/tmp/checkpoint'))


@pytest.mark.parametrize('top,hit',[(.9,False),(.899,False),(.90001,True),(.81,False),(.91,True)])
def test_strict_margin(top,hit):
    result=evaluate(validate_config({'enabled':True}),fixture(top),adapter,'direct_11class')
    assert bool(result)==hit
    if result:
        assert len(result['probabilities'])==11
        assert result['top2']['label']=='Tubular adenoma'


def test_disabled_and_identity():
    assert evaluate(validate_config(None),fixture(),adapter,'direct_11class') is None
    payload=fixture();payload['checkpoint']['model_version']='wrong'
    with pytest.raises(ValueError,match='version mismatch'):
        evaluate(validate_config({'enabled':True}),payload,adapter,'direct_11class')


def test_runtime_zero_downstream_and_resume(tmp_path):
    from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
    from agentflow.fixtures import RasterFixtureCropper
    from test_agentflow_v2_runtime import _manifest_row, _write_jsonl
    runtime=AgentFlowV2Orchestrator(cropper=RasterFixtureCropper(),stage1_early_exit={'enabled':True})
    runtime.dsmil_adapter.config=adapter.config
    for stage,method in [(runtime.planner,'plan'),(runtime.stage3,'run'),(runtime.stage4,'run'),(runtime.chief_agent,'decide')]:
        setattr(stage,method,lambda *a,**kw:pytest.fail('Downstream must not execute'))
    manifest=_write_jsonl(tmp_path/'manifest.jsonl',[_manifest_row()])
    for _ in range(2):
        result=runtime.run('case',manifest,dsmil_result=fixture(),output_dir=tmp_path/'run')
        assert result.plans==()
        assert result.chief_decision.final_label=='TAD'
        assert result.chief_decision.validated_decision['status']=='not_validated'
        json.dumps(result.to_dict())
    saved=json.loads((tmp_path/'run/run_manifest.json').read_text())
    assert saved['stage_execution']['chief']=='not_run'


@pytest.mark.parametrize('change',[{'TAD':float('nan')},{'TAD':1.1},{'TAD':.95}])
def test_invalid_raw_never_exits(change):
    payload=fixture();payload['dsmil_prediction'].update(change)
    with pytest.raises(ValueError):
        evaluate(validate_config({'enabled':True}),payload,adapter,'direct_11class')


@pytest.mark.parametrize('enabled,top',[(False,.91),(True,.90)])
def test_non_hit_continues_original_flow(tmp_path,enabled,top):
    from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
    from agentflow.fixtures import RasterFixtureCropper
    from test_agentflow_v2_runtime import _manifest_row, _write_jsonl
    runtime=AgentFlowV2Orchestrator(cropper=RasterFixtureCropper(),max_actions=0,
                                   stage1_early_exit={'enabled':enabled})
    runtime.dsmil_adapter.config=adapter.config
    manifest=_write_jsonl(tmp_path/'manifest.jsonl',[_manifest_row()])
    result=runtime.run('case',manifest,dsmil_result=fixture(top),output_dir=tmp_path/'run')
    assert result.chief_decision.output_policy!='stage1_mil_early_exit'


def test_existing_flow_resume_does_not_recheck_margin(tmp_path,monkeypatch):
    from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
    from agentflow.fixtures import RasterFixtureCropper
    from test_agentflow_v2_runtime import _manifest_row, _write_jsonl
    from adenoma_agent.agentflow.stages.stage1_hypothesis import early_exit
    runtime=AgentFlowV2Orchestrator(cropper=RasterFixtureCropper(),max_actions=0,
                                   stage1_early_exit={'enabled':True})
    runtime.dsmil_adapter.config=adapter.config
    manifest=_write_jsonl(tmp_path/'manifest.jsonl',[_manifest_row()])
    runtime.run('case',manifest,dsmil_result=fixture(.9),output_dir=tmp_path/'run')
    monkeypatch.setattr(early_exit,'evaluate',lambda *a:pytest.fail('Existing differential flow must continue'))
    result=runtime.run('case',manifest,dsmil_result=fixture(.9),output_dir=tmp_path/'run')
    assert result.chief_decision.output_policy!='stage1_mil_early_exit'
