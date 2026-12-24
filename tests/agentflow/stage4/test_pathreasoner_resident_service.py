import importlib.util
from pathlib import Path

from fastapi.testclient import TestClient


def test_resident_requests_reuse_one_load_and_reject_foreign_model(tmp_path, monkeypatch):
    import sys
    scripts = Path(__file__).resolve().parents[3] / 'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location('resident_test_server', scripts / 'agentflow_pathreasoner_server.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    loads, calls = [], []
    class Model:
        device = 'cuda:0'
        def eval(self):
            return self
    class Engine:
        model = Model()
    class Backbone:
        engine = Engine()
    engine = dict(backbone=Backbone(), model=Model(), identity={'backend': 'fixture'})
    monkeypatch.setattr(module, 'load_engine', lambda payload: loads.append(payload) or engine)
    monkeypatch.setattr(module, 'run_payload', lambda payload, path, resident: calls.append((payload, path, resident)))
    payload = dict(model_id='model', adapter_path='adapter')
    client = TestClient(module.create_app(payload, tmp_path))
    for i in range(2):
        response = client.post('/generate', json=dict(payload=dict(payload, samples=[{'prompt': str(i)}]), output_dir=str(tmp_path / str(i))))
        assert response.status_code == 200
    assert len(loads) == 1 and len(calls) == 2
    assert calls[0][2] is calls[1][2]
    assert calls[0][0]['samples'] != calls[1][0]['samples']
    assert client.get('/health').json()['completed_requests'] == 2
    assert client.post('/generate', json=dict(payload=dict(payload, model_id='foreign'), output_dir=str(tmp_path))).status_code == 400
    assert client.post('/generate', json=dict(payload=payload, output_dir=str(tmp_path.parent / 'outside'))).status_code == 400
    assert len(loads) == 1 and len(calls) == 2
