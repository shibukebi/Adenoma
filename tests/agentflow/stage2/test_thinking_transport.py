import json
import tempfile
import unittest
from pathlib import Path
from adenoma_agent.agentflow.stages.stage2_planning.transport import DeepSeekAPIPlanningBackend

class Response:
    def iter_content(self,chunk_size):
        yield json.dumps({'choices':[{'message':{'content':'{"ok":true}','reasoning_content':'fixture reasoning'},'finish_reason':'stop'}]}).encode()
    def raise_for_status(self):pass
    def close(self):pass
class Session:
    def __init__(self):self.bodies=[]
    def post(self,endpoint,**kwargs):self.bodies.append(kwargs['json']);return Response()
class ThinkingTransportTest(unittest.TestCase):
    def test_modes_wire_audit_and_answer_separation(self):
        for mode in ('enabled','disabled'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as directory:
                session=Session();backend=DeepSeekAPIPlanningBackend(api_key='fixture-secret',session=session,
                    thinking_type=mode,reasoning_effort='high')
                result=backend.generate([{'role':'user','content':'JSON'}],'test',Path(directory),{'max_new_tokens':12000})
                body=session.bodies[0];audit=json.loads((Path(directory)/'http_request.json').read_text())
                self.assertEqual(body['thinking'],{'type':mode})
                self.assertEqual(audit['body'],body)
                self.assertEqual(audit['policy'],backend.generation_policy)
                if mode=='enabled':
                    self.assertEqual(body['reasoning_effort'],'high');self.assertNotIn('temperature',body)
                else:self.assertNotIn('reasoning_effort',body)
                self.assertEqual(result.answer(),'{"ok":true}')
                self.assertEqual(result.metadata['reasoning_content'],'fixture reasoning')
                self.assertNotIn('fixture-secret',json.dumps(audit))
    def test_invalid_options_and_policy_identity(self):
        with self.assertRaises(ValueError):DeepSeekAPIPlanningBackend(thinking_type='bogus')
        with self.assertRaises(ValueError):DeepSeekAPIPlanningBackend(thinking_type='enabled',reasoning_effort='none')
        a=DeepSeekAPIPlanningBackend(thinking_type='enabled');b=DeepSeekAPIPlanningBackend()
        self.assertNotEqual(a.generation_policy,b.generation_policy)
    def test_runtime_configs(self):
        from adenoma_agent.agentflow.runtime.factory import read_runtime_config
        for name in ('runtime_v2.yaml','runtime_v2_probability_fusion.yaml','runtime_v2_unified_dysplasia.yaml','runtime_fixed_test_fold0_B_v1.yaml'):
            c=read_runtime_config('configs/agentflow/'+name)
            self.assertEqual(c['planner']['thinking_type'],'enabled')
            self.assertEqual(c['planner']['reasoning_effort'],'high')
