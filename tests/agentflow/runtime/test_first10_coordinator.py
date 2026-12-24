import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest

ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('first10_coordinator',ROOT/'scripts/run_agentflow_first10.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_input_handoff_copies_only_selected10_and_preserves_source(tmp_path,monkeypatch):
    out=tmp_path/'run';out.mkdir();source=tmp_path/'preparation';ids=['unit_%d'%i for i in range(10)]
    (out/'selected_test.csv').write_text('\n'.join(ids)+'\n')
    for case in ids+['not_selected']:
        m.write(source/'availability'/(case+'.json'),dict(case_id=case,status='unavailable',truth_read=False))
    before={p.name:p.read_bytes() for p in (source/'availability').glob('*.json')}
    monkeypatch.setattr(m.subprocess,'run',lambda *args,**kwargs:SimpleNamespace(returncode=3))
    monkeypatch.setattr(m,'phase',lambda *args,**kwargs:None)
    m.prepare_inputs(out,source,'unit-fixture-not-live')
    saved=list((out/'mucosa_preparation/availability').glob('*.json'))
    assert len(saved)==10 and not (out/'mucosa_preparation/availability/not_selected.json').exists()
    assert before=={p.name:p.read_bytes() for p in (source/'availability').glob('*.json')}
    m.prepare_inputs(out,source,'unit-fixture-not-live')
    assert len(list((out/'mucosa_preparation/availability').glob('*.json')))==10


def test_incomplete_stopped_preparation_does_not_start_model(tmp_path,monkeypatch):
    out=tmp_path/'run';out.mkdir();source=tmp_path/'preparation'
    (out/'selected_test.csv').write_text('\n'.join('unit_%d'%i for i in range(10))+'\n')
    monkeypatch.setattr(m.subprocess,'run',lambda *args,**kwargs:SimpleNamespace(returncode=3))
    monkeypatch.setattr(m,'phase',lambda *args,**kwargs:None)
    with pytest.raises(RuntimeError,match='without10'):m.prepare_inputs(out,source,'unit-fixture-not-live')


def test_budget_and_text_scope_are_not_widened_by_environment():
    env=m.environment()
    assert env['LD_LIBRARY_PATH'].endswith('/nvidia/nvjitlink/lib')
    assert env['OMP_NUM_THREADS']=='4'
    assert env['PYTHONPATH']==str(ROOT/'src')
