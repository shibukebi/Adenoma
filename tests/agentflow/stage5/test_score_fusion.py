import json
import math
from types import SimpleNamespace as NS
import pytest
from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import normalize_scores, validate_score_output, SCORE_VERSION, fuse, read_prediction
from adenoma_agent.agentflow.stages.stage5_evidence.chief_assessment import strict_json
from agentflow.stage5.test_probability_fusion import probs, output, inputs, build_payload

@pytest.mark.parametrize('scale',[.994,.999474,1,1e300,1e-200])
def test_scaling(scale):
    scores={k:scale/11 for k in probs()}
    p,a=normalize_scores(scores)
    assert list(p.values()) == pytest.approx([1/11]*11)
    assert math.fsum(p.values()) == pytest.approx(1)
    json.dumps(a,allow_nan=False)

@pytest.mark.parametrize('value',[0,-1,float('nan'),float('inf'),True,'1'])
def test_invalid(value):
    with pytest.raises(ValueError): normalize_scores(dict.fromkeys(probs(),value))

@pytest.mark.parametrize('change',['missing','extra','duplicate'])
def test_classes(change):
    p=probs()
    if change=='duplicate':
        with pytest.raises(ValueError): strict_json('{"a":1,"a":2}')
        return
    if change=='missing': p.pop('HP')
    else: p['extra']=0
    with pytest.raises(ValueError): normalize_scores(p)

def test_zero_ties_overflow():
    p=probs();p['HP']=1
    normalized,a=normalize_scores(p)
    assert normalized['SSL']==normalized['HP']==.5
    assert normalized['TVAD']==0
    p=dict.fromkeys(p,1e308)
    normalized,a=normalize_scores(p)
    assert a['raw_score_sum_status']=='overflow'
    json.dumps(a,allow_nan=False)
    assert normalize_scores(probs())[0]==probs()

def test_evidence():
    state,snapshot=inputs();payload=build_payload('case',state,snapshot,probs())
    r=output();r['schema_version']=SCORE_VERSION;r['class_scores']=r.pop('probabilities')
    validate_score_output(r,payload)
    r['claims'][0]['evidence_ids']=['invented']
    assert validate_score_output(r,payload)[0]==r['class_scores']

def test_persistence(tmp_path):
    state,snapshot=inputs();r=output();r['schema_version']=SCORE_VERSION;r['class_scores']={k:v*.994 for k,v in r.pop('probabilities').items()}
    backend=NS(generate=lambda *args:NS(answer=lambda:json.dumps(r),finish_reason='stop'))
    result=fuse(NS(backend=backend,max_new_tokens=1000),case_id='case',state=state,snapshot=snapshot,output_dir=tmp_path,mil_probabilities=probs(),score_mode=True)
    assert result['status']=='available' and result['source']==SCORE_VERSION
    assert result['raw_score_sum']==.994
    saved=json.loads((tmp_path/'stage5_probability_fusion/result.json').read_text())
    assert saved==result
    assert read_prediction(dict(output_policy=SCORE_VERSION,research_prediction=saved))==saved
    from adenoma_agent.agentflow.stages.stage5_evidence.global_argmax import prediction
    p=prediction(saved,probs(),source_snapshot='snapshot')
    assert p['source']==SCORE_VERSION and p['dataset_prediction']['probabilities']==result['probabilities']

def test_new_mode_fallback(tmp_path):
    state,snapshot=inputs();snapshot.records=[]
    backend=NS(generate=lambda *args:pytest.fail('no model required'))
    r=fuse(NS(backend=backend),case_id='case',state=state,snapshot=snapshot,output_dir=tmp_path,mil_probabilities=probs(),score_mode=True)
    assert r['source']=='mil_only_no_evidence' and r['probabilities']==probs()
    state,snapshot=inputs()
    backend=NS(generate=lambda *args:NS(answer=lambda:'{}',finish_reason='stop'))
    r=fuse(NS(backend=backend,max_new_tokens=100),case_id='case',state=state,snapshot=snapshot,output_dir=tmp_path/'failed',mil_probabilities=probs(),score_mode=True)
    assert r['status']=='unavailable' and r['probabilities'] is None and len(r['attempt_errors'])==1


def test_resume_contract_isolation(tmp_path):
    from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
    from adenoma_agent.agentflow.stages.stage5_evidence.deepseek import DeepSeekStage5Diagnosis
    from agentflow.fixtures import RasterFixtureCropper
    from test_agentflow_v2_runtime import _available_seed, _manifest_row, _write_jsonl
    common=dict(stage5_mode='direct',output_policy='single_pass_global_argmax_v1',cropper=RasterFixtureCropper(),max_actions=0,task_registry={'dysplasia_screening':{'enabled':False,'mandatory':True,'independent_of_top3':True,'execution_stage':'stage_3','requires_vlm_observation':True}})
    backend=NS(generate=lambda *args:pytest.fail('no model required'))
    old=AgentFlowV2Orchestrator(stage5_diagnosis=DeepSeekStage5Diagnosis(backend,mode='probability_fusion'),**common)
    new=AgentFlowV2Orchestrator(stage5_diagnosis=DeepSeekStage5Diagnosis(backend,mode='score_fusion'),**common)
    assert old.stage5_policy_fingerprint != new.stage5_policy_fingerprint
    manifest=_write_jsonl(tmp_path/'manifest.jsonl',[_manifest_row()])
    old.run('case_001',manifest,dsmil_result=_available_seed(),output_dir=tmp_path/'run')
    with pytest.raises(ValueError,match='fingerprint|policy|contract'):
        new.run('case_001',manifest,dsmil_result=_available_seed(),output_dir=tmp_path/'run')

def test_reader_rejects_tampered_scores():
    p,a=normalize_scores(probs())
    r=dict(status='available',source=SCORE_VERSION,probabilities=p,final_label='SSL',**a)
    read_prediction(dict(output_policy=SCORE_VERSION,research_prediction=r))
    r['raw_class_scores']['HP']=1
    with pytest.raises(ValueError):read_prediction(dict(output_policy=SCORE_VERSION,research_prediction=r))

def test_normalized_result_schema(tmp_path):
    from pathlib import Path
    import jsonschema
    state,snapshot=inputs();r=output();r['schema_version']=SCORE_VERSION;r['class_scores']=r.pop('probabilities')
    backend=NS(generate=lambda *args:NS(answer=lambda:json.dumps(r),finish_reason='stop'))
    result=fuse(NS(backend=backend,max_new_tokens=100),case_id='case',state=state,snapshot=snapshot,output_dir=tmp_path,mil_probabilities=probs(),score_mode=True)
    schema=json.loads(Path('docs/model/contracts/schemas/stage5_normalized_fusion_result_v2.schema.json').read_text())
    jsonschema.validate(result,schema)
