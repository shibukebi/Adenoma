import importlib.util
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[3]/'scripts/score_agentflow_fixed_test.py'
spec=importlib.util.spec_from_file_location('fixed_score',P);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def test_unavailable_keeps_fixed_denominator_and_false_negative():
    y=np.array([0,0,1,1]);p=np.array([0,2,1,0]);r=m.metrics(y,p,2)
    assert r['denominator']==4 and r['accuracy']==.5
    assert r['confusion_matrix']==[[1,0,1],[1,1,0]]
    assert r['per_class'][0]['recall']==.5
    assert r['per_class'][0]['f1']==.5
    assert r['per_class'][1]['f1']==2/3


def test_fixed10_unavailable_denominator_and_paired_tradeoffs():
    y=np.zeros(10,dtype=int);mil=np.zeros(10,dtype=int);agent=np.zeros(10,dtype=int)
    mil[:3]=1;agent[3:8]=2
    r=m.compare(y,mil,agent,2,resamples=100)
    assert r['mil']['denominator']==r['agentflow']['denominator']==10
    assert r['agentflow']['accuracy']==5/10
    assert r['paired_counts']==dict(mil_wrong_agent_correct=3,mil_correct_agent_wrong=5,both_correct=2,both_wrong=0)
    import pytest
    assert r['paired_delta']['accuracy']['value']==pytest.approx(-2/10)
    assert r['agentflow']['per_class'][0]['support']==10
    assert r['agentflow']['per_class'][0]['recall']==5/10


def test_scoring_never_opens_truth_before_all10_are_sealed(tmp_path,monkeypatch):
    import sys
    sys.path.insert(0,str(P.parent))
    import run_agentflow_fixed_test as runner
    ids=['unit_%04d'%i for i in range(811)]
    (tmp_path/'test.csv').write_text('\n'.join(ids)+'\n')
    (tmp_path/'selected_test.csv').write_text('\n'.join(ids[:10])+'\n')
    runner.write(tmp_path/'stage1_inputs.json',{})
    runner.write(tmp_path/'development_exposure.json',{})
    runner.write(tmp_path/'protocol.json',{})
    freeze=dict(status='frozen',test_sha256=runner.sha(tmp_path/'test.csv'),stage1_sha256=runner.sha(tmp_path/'stage1_inputs.json'),exposure_sha256=runner.sha(tmp_path/'development_exposure.json'),protocol_sha256=runner.sha(tmp_path/'protocol.json'),scope=dict(selected_count=10,selected_test_sha256=runner.sha(tmp_path/'selected_test.csv')))
    freeze['execution_version']=runner.freeze_version(freeze)
    runner.write(tmp_path/'execution_freeze.json',freeze)
    truth=tmp_path/'truth_ready.csv'
    original=Path.open
    def guarded(path,*args,**kwargs):
        if path==truth:raise AssertionError('truth opened before full inference seal')
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',guarded)
    import pytest
    with pytest.raises(ValueError,match='all10'):m.score_run(tmp_path,truth)


def test_empty_sensitivity_subset_is_explicitly_unavailable():
    r=m.compare(np.array([],dtype=int),np.array([],dtype=int),np.array([],dtype=int),7,resamples=10)
    assert r['mil']['denominator']==0 and r['agentflow']['accuracy'] is None and r['paired_delta'] is None
