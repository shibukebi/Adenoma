"""Shared resource opt-in and independent message contracts, without loading CUDA."""
import importlib.util
from pathlib import Path
import pytest


def runner():
    path=Path(__file__).resolve().parents[3]/'scripts/agentflow_pathreasoner_single_runner.py'
    spec=importlib.util.spec_from_file_location('experiment_runner',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_shared_memory_requires_explicit_opt_in():
    module=runner();gib=1024**3
    with pytest.raises(RuntimeError):module.check_memory(18*gib,24*gib)
    module.check_memory(18*gib,24*gib,True,17)
    with pytest.raises(RuntimeError):module.check_memory(16*gib,24*gib,True,17)
    with pytest.raises(ValueError):module.check_memory(18*gib,24*gib,True,1)


def test_messages_have_one_image_and_no_previous_context():
    module=runner()
    first=module.build_messages('first.png','first text','system')
    second=module.build_messages('second.png','second text','system')
    assert len(second)==2
    assert second[1]['content']==[dict(type='image',image='second.png'),dict(type='text',text='second text')]
    assert 'first' not in str(second)
    first.append(dict(role='assistant',content='prior answer'))
    assert len(second)==2


def test_backend_shared_gpu_opt_in_is_explicit_in_actual_runner_request(tmp_path,monkeypatch):
    import json
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm import reviewer
    from adenoma_agent.agentflow.contracts.independent import MODE
    backend=reviewer.PathoReasonerR1ReviewerBackend('fixture-python','scripts/agentflow_patho_single_runner.py',model_id='fixture',observation_mode=MODE)
    backend.allow_shared_gpu=True;backend.shared_min_free_gib=17
    seen=[]
    def stopped(*args,**kwargs):
        seen.append(json.loads((tmp_path/'generation_request.json').read_text()))
        return dict(returncode=1,stdout='',stderr='fixture: stop before generation')
    monkeypatch.setattr(reviewer,'run_command',stopped)
    result=backend.invoke_independent([dict(image_path='fixture.png',image_sha256='fixture',magnification=10)],tmp_path)
    assert result[0].get('error')
    assert seen[0]['allow_shared_gpu'] is True and seen[0]['min_free_gib']==17
