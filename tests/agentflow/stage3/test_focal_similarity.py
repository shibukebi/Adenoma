from dataclasses import replace
from types import SimpleNamespace
import pytest
from adenoma_agent.agentflow.contracts.domain import ROICandidate, ReviewerAction
from adenoma_agent.agentflow.stages.stage3_retrieval.service import PatchRetrievalStage
from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.conch import ConchZeroShotAllPatchClient


def roi(name, quality=.9, scale=10, status='pass'):
    return ROICandidate(name, 'slide', (0,0,100,100), scale, 'local', (), (), quality, .5, .1,
        metadata={'roi_qc_status':status})


def setup(client):
    stage = PatchRetrievalStage(None, None, conch_client=client)
    stage.preparer = SimpleNamespace(prepare=lambda r:SimpleNamespace(image_path=r.roi_id, image_sha256='a'*64))
    action = ReviewerAction('a','q','MorphologyReviewer','free_morphology_observation','x',10,('f',),'observe',0,{})
    return stage, action


class Mock:
    model_version = 'mock-only'
    def __init__(self): self.calls=[]
    def rank_focal_presence(self, rows, *, clue):
        self.calls.append((rows, clue))
        return [dict(roi_id=r['roi_id'], conch_similarity=(.9 if r['roi_id']==clue else .1)) for r in reversed(rows)]


def test_quality_qc_query_scales_and_shared_roi():
    client=Mock(); stage,action=setup(client)
    candidates=[roi('x'),roi('y', .01,20),roi('z',1,20,'fail')]
    for query, expected in [('y','x'),('x','x'),('y','x')]:
        winner,audit=stage.rank_focal_candidates(action,candidates,description=query,scales=[10])
        assert winner.roi_id==expected
        assert audit['attempted_candidate_ids']==['x']
        assert audit['selection_method']=='conch_similarity'
    assert len(client.calls)==3 # no cross-query/model/image ranking cache


@pytest.mark.parametrize('client',[None, SimpleNamespace(rank_focal_presence=lambda *a,**k:[])])
def test_failure_has_no_fallback(client):
    stage,action=setup(client)
    winner,audit=stage.rank_focal_candidates(action,[roi('x')],description='x',scales=[10])
    assert winner is None and audit['status']=='retrieval_failure'


@pytest.mark.parametrize('rows',[
    [{'roi_id':'x','conch_similarity':float('nan')}],
    [{'roi_id':'unknown','conch_similarity':1}],
    [{'roi_id':'x','conch_similarity':1}]*2,
])
def test_invalid_scores_ids(rows):
    stage,action=setup(SimpleNamespace(rank_focal_presence=lambda *a,**k:rows))
    with pytest.raises(ValueError):stage.rank_focal_candidates(action,[roi('x')],description='x',scales=[10])


def test_tie_ignores_quality_and_response_order():
    client=SimpleNamespace(rank_focal_presence=lambda *a,**k:[{'roi_id':n,'conch_similarity':.2} for n in ['y','x']])
    stage,action=setup(client)
    assert stage.rank_focal_candidates(action,[roi('y',1),roi('x',.01)],description='query',scales=[10])[0].roi_id=='x'


def test_http_batches_use_ids_and_global_order():
    class Session:
        def post(self,url,json,**kwargs):
            assert url.endswith('/rank_focal')
            payload=dict(protocol='conch_cosine_v1',score_definition='cosine_l2_image_text',model_identity='mock',preprocessing='mock',
                rankings=[dict(roi_id=r['roi_id'],conch_similarity=float(r['roi_id'])) for r in reversed(json['candidates'])])
            return SimpleNamespace(raise_for_status=lambda:None,json=lambda:payload)
    client=ConchZeroShotAllPatchClient(session=Session(),batch_size=2)
    rows=[dict(roi_id=str(i),image_path=str(i)) for i in range(5)]
    assert [r['roi_id'] for r in client.rank_focal_presence(rows,clue='query')]==['4','3','2','1','0']


def test_compiled_metadata_calls_reranker_and_ratio_is_untouched():
    from adenoma_agent.agentflow.contracts.domain import PlanDecision
    client=Mock(); stage,action=setup(client)
    action=replace(action,roi_id='y',scale=20)
    ratio=replace(action,action_id='ratio')
    plan=PlanDecision('p','s','invoke_reviewer',(),None,action,False,None,
        selected_actions=(action,ratio),priority_trace={'selected_action_traces':[
            dict(action_id='a',assessment_type='FOCAL_PRESENCE',stage2_clue_id='C1',
                stage2_clue_pointer='/morphology_clues/0',stage2_retrieval_description='y',
                requested_scales=[20],context_requirements=[]),
            dict(action_id='ratio',assessment_type='COMPOSITIONAL_RATIO')]})
    selected=stage._rerank_focal_action(plan,None,[roi('x'),roi('y',.01,20)])
    assert len(client.calls)==1
    assert selected.selected_actions[0].roi_id=='y'
    assert selected.selected_actions[1]==ratio
    assert selected.priority_trace['conch_focal_retrieval']['a']['task_identity']['stage2_clue_pointer']=='/morphology_clues/0'


def test_model_errors_and_missing_query_are_explicit():
    def fail(*a,**k): raise RuntimeError('offline mock transport error')
    stage,action=setup(SimpleNamespace(rank_focal_presence=fail))
    for query in [None,'query']:
        winner,audit=stage.rank_focal_candidates(action,[roi('x')],description=query,scales=[10])
        assert winner is None
        assert audit['status']=='retrieval_failure'
