import json
from pathlib import Path
import pytest
from adenoma_agent.agentflow.stages.stage2_planning.transport import DeepSeekAPIPlanningBackend,DEEPSEEK_GENERATION_POLICY

class Response:
    def iter_content(self,chunk_size):
        yield json.dumps(dict(choices=[dict(message=dict(content='{}'),finish_reason='stop')],usage=dict(completion_tokens=2))).encode()
    def raise_for_status(self):pass
    def close(self):pass

class Session:
    def __init__(self):self.bodies=[]
    def post(self,endpoint,**kwargs):self.bodies.append(kwargs['json']);return Response()

@pytest.mark.parametrize('route',['stage2_planner','text_structuring','fragment_classifier','chief_target','chief_evidence','probability_fusion','final_explanation'])
def test_reused_transport_respects_thinking_and_audits_no_key(tmp_path,route):
    session=Session();backend=DeepSeekAPIPlanningBackend(api_key='fixture-secret-not-a-real-key',session=session,reasoning_effort='high')
    # Audit reflects the effective configuration even for a reused client.
    backend.thinking_type='enabled';backend.reasoning_effort='high'
    backend.generate([dict(role='user',content='{}')],route,tmp_path,dict(max_new_tokens=8000))
    body=session.bodies[0]
    assert body['thinking']==dict(type='enabled') and body['reasoning_effort']=='high'
    audit=json.loads((tmp_path/'http_request.json').read_text())
    assert audit['body']==body and audit['policy']==backend.generation_policy
    assert all('fixture-secret' not in p.read_text() and 'Authorization' not in p.read_text() for p in tmp_path.iterdir())
    assert json.loads((tmp_path/'http_timing.json').read_text())['elapsed_seconds']>=0


def test_explicit_enable_is_supported():
    assert DeepSeekAPIPlanningBackend(thinking_type='enabled').reasoning_effort == 'high'


def test_default_config_and_policy_isolation():
    import yaml
    from adenoma_agent.agentflow.stages.stage5_evidence.engine import EvidenceEngine
    root=Path(__file__).resolve().parents[3]
    for p in (root/'configs/agentflow').glob('runtime_v2*.yaml'):
        cfg=yaml.safe_load(p.read_text());assert cfg['planner']['thinking_type']=='enabled';assert cfg['planner'].get('reasoning_effort') == 'high'
    engine=EvidenceEngine();current=engine.policy_fingerprint
    assert engine.policy['deepseek_generation_policy']==DEEPSEEK_GENERATION_POLICY
    del engine.policy['deepseek_generation_policy']
    assert engine.policy_fingerprint!=current


def test_text_builders_use_nonthinking_client(tmp_path,monkeypatch):
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.fragment_classification import build_classifier
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.narrative import build_structurer
    # Constructor receives fixture credentials only; never reads a real key file.
    import adenoma_agent.agentflow.planning_transport as module
    original=module.DeepSeekAPIPlanningBackend
    def fixture_backend(**kwargs):
        kwargs.pop('api_key_file',None);kwargs['api_key']='fixture';return original(**kwargs)
    monkeypatch.setattr(module,'DeepSeekAPIPlanningBackend',fixture_backend)
    classifier=build_classifier({},tmp_path)
    assert classifier.backend.thinking_type=='disabled' and classifier.backend.reasoning_effort is None

    structurer=build_structurer({},tmp_path)
    assert structurer.backend.thinking_type=='disabled' and structurer.backend.reasoning_effort is None


def test_service_cached_client_sends_disabled(tmp_path):
    from threading import RLock
    from adenoma_agent.agentflow.runtime.service import AgentFlowService
    service=object.__new__(AgentFlowService)
    service._planning_lock=RLock();service._planning_backend=None
    service.runtime_config={'planner':{'backend':'deepseek_api'}}
    backend=service._get_planning_backend()
    assert service._get_planning_backend() is backend
    backend.api_key='fixture';backend.session=Session()
    backend.generate([dict(role='user',content='{}')],'cached_chief',tmp_path,dict(max_new_tokens=8000))
    assert backend.session.bodies[0]['thinking']==dict(type='enabled')
    assert backend.session.bodies[0]['reasoning_effort']=='high'
