"""Offline protocol contracts; no model load or network access."""
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace
import pytest
from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.hierarchical import measure, resolve_protocol, PROTOCOL
from adenoma_agent.agentflow.stages.stage5_evidence.compositional_ratio import compositional_ratio_to_evidence
from adenoma_agent.agentflow.stages.stage4_description.assessment import AssessmentDescriptionDispatcher

class Scorer:
    def __init__(self, ps): self.ps=ps; self.called=[]
    def gate(self,p):
        x=self.ps[p['patch_id']]
        if isinstance(x, Exception): raise x
        if x is None: return {}
        return dict(s_villous=0.,s_tubular=0.,s_serrated=math.log(2*x/(1-x)),logit_scale=1.)
    def conventional(self,p,s): self.called.append(p['patch_id']); return 'villous' if p['patch_id']=='v' else 'tubular'

def run(ps):
    scorer=Scorer(ps)
    result=measure([dict(patch_id=k,image_path=k) for k in ps],scorer,clue_id='C')
    return result,scorer

@pytest.mark.parametrize('p,label',[(.849999,'tubular'),(.85,'serrated'),(.850001,'serrated')])
def test_boundary(p,label):
    result,s=run({'x':p})
    row=result.predictions[0]
    assert row['architecture_label']==label
    assert s.called==(['x'] if label=='tubular' else [])
    assert row['classification_status']=='classified'

def test_fractions_and_stage5():
    result,s=run({'s':.91,'v':.3,'t':.2})
    p=result.to_dict()
    assert p['counts']==dict(serrated=1,tubular=1,villous=1)
    assert p['proportions_all_classified']['villous']==1/3
    assert p['conventional_internal_proportions']['villous']==.5
    record,=compositional_ratio_to_evidence('case',result)
    assert record.value==1/3
    assert record.metadata['scalar_denominator']=='all_classified_patches'
    assert record.metadata['diagnostic_scoring_status']=='unmapped'
    json.dumps(p,allow_nan=False)

@pytest.mark.parametrize('ps',[{}, {'s':.99}, {'v':.1,'t':.2}, {'s':.9,'bad':None,'fail':ValueError('offline')}, {'bad':float('nan')}])
def test_empty_all_and_failures(ps):
    result,s=run(ps); p=result.to_dict()
    assert all(x['architecture_label'] in ('serrated','tubular','villous') for x in result.predictions)
    assert sum(result.counts.values())==len(result.predictions)
    if p['conventional_denominator']==0:
        assert p['conventional_composition_status']=='not_applicable'
        assert 'conventional_internal_proportions' not in p
    if not result.predictions:
        assert compositional_ratio_to_evidence('case',result)==()
    if p['failures']: assert result.coverage['status']=='partial'
    json.dumps(p,allow_nan=False)

def test_unknown_ratio_rejected():
    with pytest.raises(ValueError): resolve_protocol(['necrosis','stroma'])

def test_dispatch_reuse_and_old_cache_isolation(tmp_path):
    image=tmp_path/'x.png'; image.write_bytes(b'image')
    patches=[dict(patch_id='s',image_path=str(image))]
    class Client:
        calls=0
        def measure_hierarchical(self,patches,**kwargs):
            self.calls+=1
            return measure(patches,Scorer({'s':.9}),**kwargs)
    client=Client(); dispatcher=AssessmentDescriptionDispatcher(None,client)
    task=SimpleNamespace(case_id='case',task_id='t1',assessment_route='conch_zero_shot_all_patches',assessment_spec=dict(target_components=['tubular_architecture','villous_architecture']),provenance={},primary_roi=SimpleNamespace(metadata={'lesion_id':'L'}))
    first=dispatcher.run(task,conch_patches=patches,previous_results=[{'provenance':{'inference_key':'old-flat'}}])
    task.task_id='t2'
    second=dispatcher.run(task,conch_patches=patches,previous_results=[first.to_dict()])
    assert client.calls==1 and second.provenance['model_invoked'] is False
    image.write_bytes(b'changed')
    dispatcher.run(task,conch_patches=patches,previous_results=[first.to_dict()])
    assert client.calls==2

def test_historical_replay():
    root=Path(__file__).resolve().parents[2]
    source=root/'run/conch_hierarchical_architecture_20261116/hierarchical_predictions.csv'
    if not source.exists(): pytest.skip('historical local asset unavailable')
    rows=list(csv.DictReader(source.open()))
    manifest=json.loads((source.parent/'experiment_manifest.json').read_text())
    class Replay:
        def gate(self,p): return dict({k:float(p[k]) for k in ('s_villous','s_tubular','s_serrated')},logit_scale=manifest['serrated_gate']['logit_scale'])
        def conventional(self,p,s): return 'tubular' if s['s_tubular']>s['s_villous'] else 'villous'
    result=measure(rows,Replay(),clue_id='replay')
    assert not result.to_dict()['failures']
    for old,new in zip(rows,result.predictions):
        assert new['architecture_label']==old['architecture_class'].replace('conventional_','')

def test_subclassification_failure_and_qc_coverage():
    class Broken(Scorer):
        def conventional(self,p,s): raise ValueError('subclassifier unavailable')
    result=measure([dict(patch_id='v',qc_total_count=3,qc_pass_count=1,qc_excluded_count=2)],Broken({'v':.1}),clue_id='C')
    assert result.coverage['source_patch_count']==3
    assert result.coverage['qc_excluded_count']==2
    assert result.coverage['conventional_failure_count']==1
    assert result.to_dict()['failures'][0]['failure_stage']=='conventional_classifier'
    assert result.coverage['classified_patch_count']==0

def test_chief_rejects_diagnostic_promotion():
    from adenoma_agent.agentflow.stages.stage5_evidence.deepseek import DeepSeekChiefValidator
    payload=dict(candidate_hypotheses=[dict(hypothesis_id='H_SSL')],active_accepted_evidence=[dict(evidence_id='E',status='measurement',metadata=dict(protocol_id=PROTOCOL))])
    output=dict(claims=[dict(evidence_ids=['E'],hypothesis_id='H_SSL',claim_type='supporting')])
    assert DeepSeekChiefValidator().validate(output,payload=payload)['explanation_status']=='validation_failed'

def test_focal_and_quality_remain_reviewer_routes():
    class Reviewer:
        def run(self,*args,**kwargs): return 'reviewed'
    for name in ('MorphologyReviewer','QualityMucosaReviewer'):
        task=SimpleNamespace(assessment_route='roi_retrieval_vlm',provenance={},action=SimpleNamespace(action_id=name))
        assert AssessmentDescriptionDispatcher(Reviewer()).run(task)=='reviewed'

@pytest.mark.parametrize('mutation', ['schema','rows','counts','internal','coverage','gate','duplicate','no_valid'])
def test_stage5_rejects_inconsistent_contract(mutation):
    import copy
    p=copy.deepcopy(run({'s':.91,'v':.3})[0].to_dict())
    if mutation=='schema': p['schema_version']='bad'
    if mutation=='rows': p['predictions']=[]
    if mutation=='counts': p['counts']['serrated']=3
    if mutation=='internal': p['conventional_internal_proportions']['villous']=.2
    if mutation=='coverage': p['coverage']['gate_success_count']=90
    if mutation=='gate': p['predictions'][0]['architecture_label']='villous'
    if mutation=='duplicate': p['predictions'][1]['patch_id']='s'
    if mutation=='no_valid': p['measurement_status']='no_valid_measurement'
    with pytest.raises(ValueError): compositional_ratio_to_evidence('case',p)

@pytest.mark.parametrize('key',['supporting_evidence_ids','conflicting_evidence_ids'])
def test_chief_rejects_top_level_measurement_ids(key):
    from adenoma_agent.agentflow.stages.stage5_evidence.deepseek import DeepSeekChiefValidator
    payload={'active_accepted_evidence':[dict(evidence_id='E',status='measurement',metadata=dict(protocol_id=PROTOCOL))]}
    assert DeepSeekChiefValidator().validate({key:['E']},payload=payload)['explanation_status']=='validation_failed'

def test_empty_qc_and_preparation_failure_flow():
    from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.conch import build_conch_patch_rows
    from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.hierarchical import validate_measurement
    def candidate(k,status):
        return SimpleNamespace(scale=5,source_patch_ids=[k],roi_id=k,level0_bbox=(0,0,1,1),spatial_coverage=1,metadata={'roi_qc_status':status})
    class Preparer:
        def prepare(self,c): raise OSError('crop unavailable')
    patches=build_conch_patch_rows([candidate('a','fail')],Preparer())
    r=measure(patches,Scorer({}),clue_id='C')
    validate_measurement(r.to_dict())
    assert r.coverage['source_patch_count']==1 and r.coverage['qc_excluded_count']==1
    assert compositional_ratio_to_evidence('case',r)==()
    patches=build_conch_patch_rows([candidate('b','pass')],Preparer())
    r=measure(patches,Scorer({}),clue_id='C')
    validate_measurement(r.to_dict())
    assert r.to_dict()['failures'][0]['failure_stage']=='preparation'

def test_focal_pair_does_not_become_ratio():
    from adenoma_agent.agentflow.stages.stage3_retrieval.assessment_planner import ClueAssessmentPlanner, ClueAssessmentSpec
    specs=[ClueAssessmentSpec(clue_id=k,assessment_type='FOCAL_PRESENCE',assessment_question='Is architecture present?',aggregation_policy='any_adequate_positive',minimum_regions=1,representative_sampling=False,target_components=(label,)) for k,label in [('C1','villous_architecture'),('C2','tubular_architecture')]]
    _,updated=ClueAssessmentPlanner._group(specs)
    assert all(x.assessment_type=='FOCAL_PRESENCE' for x in updated)

def test_aggregation_cites_only_selected_measurement():
    from adenoma_agent.agentflow.stages.stage5_evidence.aggregation import AssessmentAggregator
    first,=compositional_ratio_to_evidence('case',run({'s':.91})[0],task_id='one')
    second,=compositional_ratio_to_evidence('case',run({'s':.91,'v':.2})[0],task_id='two')
    rows=AssessmentAggregator().aggregate((first,second))
    assert [r.evidence_ids for r in rows]==[(first.evidence_id,),(second.evidence_id,)]
    assert all(r.provenance['source_evidence_ids']==list(r.evidence_ids) for r in rows)

def test_ratio_anchor_exemption_keeps_focal_qc():
    from dataclasses import replace
    from adenoma_agent.agentflow.stages.stage3_retrieval.service import PatchRetrievalStage
    from adenoma_agent.agentflow.contracts.domain import PlanDecision, ReviewerAction
    a=ReviewerAction('A','Q','SerratedArchitectureReviewer','ssl_hp_discrimination','R',5,('basal_crypt_dilation',),'question',1,{})
    plan=PlanDecision('P','S','invoke_reviewer',(),None,a,False,None,input_state_id='STATE')
    candidates=[SimpleNamespace(roi_id='R',scale=5,metadata={'roi_qc_status':'fail'},allowed_reviewers=())]
    stage=PatchRetrievalStage(None,None)
    task=dict(action_id='A',assessment_type='COMPOSITIONAL_RATIO',stage2_retrieval_description='query',
              requested_scales=[5],context_requirements=[])
    plan=replace(plan,priority_trace=dict(selected_action_traces=[task]))
    assert not stage._rerank_focal_action(plan,None,candidates).stop
    focal=replace(plan,priority_trace=dict(selected_action_traces=[dict(task,assessment_type='FOCAL_PRESENCE')]))
    assert stage._rerank_focal_action(focal,None,candidates).stop

@pytest.mark.parametrize('key', ['weights_sha256','prototype_config_sha256','threshold','comparison','preprocessing'])
def test_frozen_provenance_mismatch_rejected(key):
    import copy
    from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.hierarchical import validate_measurement
    p=copy.deepcopy(run({'s':.9})[0].to_dict()); p['provenance'][key]='wrong'
    with pytest.raises(ValueError): validate_measurement(p)

def test_partial_measurement_is_retried(tmp_path):
    image=tmp_path/'image';image.write_bytes(b'fixture')
    class Client:
        calls=0
        def measure_hierarchical(self,patches,**kwargs):
            self.calls+=1
            return measure(patches,Scorer({'s':.9,'bad':None if self.calls==1 else .2}),**kwargs)
    client=Client(); dispatcher=AssessmentDescriptionDispatcher(None,client)
    task=SimpleNamespace(case_id='case',task_id='T',assessment_route='conch_zero_shot_all_patches',assessment_spec={'target_components':['tubular','villous']},provenance={},primary_roi=SimpleNamespace(metadata={}))
    patches=[dict(patch_id=k,image_path=str(image)) for k in ('s','bad')]
    first=dispatcher.run(task,conch_patches=patches)
    second=dispatcher.run(task,conch_patches=patches,previous_results=[first.to_dict()])
    assert first.coverage['status']=='partial' and second.coverage['status']=='complete'
    assert client.calls==2

def test_patch_identity_includes_slide():
    from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.conch import build_conch_patch_rows
    from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.hierarchical import validate_measurement
    candidates=[SimpleNamespace(slide_id=s,scale=5,source_patch_ids=['s'],roi_id=s,level0_bbox=(0,0,1,1),spatial_coverage=1,metadata={}) for s in ('slide1','slide2')]
    rows=build_conch_patch_rows(candidates,SimpleNamespace(prepare=lambda c:SimpleNamespace(image_path='fixture')))
    assert len(rows)==2 and rows.coverage['source_patch_count']==2
    result=measure(rows,Scorer({'s':.9}),clue_id='C')
    validate_measurement(result.to_dict())

def test_explicit_scope_selection():
    from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.conch import select_composition_scope
    candidates=[SimpleNamespace(slide_id=s,metadata={'lesion_id':l}) for s,l in [('a','L1'),('a','L2'),('b','L3')]]
    assert len(select_composition_scope(candidates,{'kind':'case'}))==3
    assert len(select_composition_scope(candidates,{'kind':'slide','slide_id':'a'}))==2
    assert len(select_composition_scope(candidates,{'kind':'lesion','lesion_id':'L1'}))==1
    with pytest.raises(ValueError): select_composition_scope([SimpleNamespace(slide_id='a',metadata={})],{'kind':'lesion','lesion_id':'L1'})

def test_failed_initialization_can_retry_atomically(tmp_path,monkeypatch):
    import sys,types,hashlib
    import adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.hierarchical as h
    checkpoint=tmp_path/'weights';checkpoint.write_bytes(b'fake')
    monkeypatch.setattr(h,'WEIGHTS',hashlib.sha256(b'fake').hexdigest())
    torch=types.ModuleType('torch'); nn=types.ModuleType('torch.nn'); functional=types.ModuleType('torch.nn.functional')
    nn.functional=functional;torch.nn=nn;torch.stack=lambda xs,dim:xs
    torch.inference_mode=lambda:__import__('contextlib').nullcontext()
    for name,module in [('torch',torch),('torch.nn',nn),('torch.nn.functional',functional)]: monkeypatch.setitem(sys.modules,name,module)
    model=SimpleNamespace(eval=lambda:None)
    backend=types.ModuleType('conch.open_clip_custom');backend.create_model_from_pretrained=lambda *a,**kw:(model,None);backend.get_tokenizer=lambda:None
    monkeypatch.setitem(sys.modules,'conch',types.ModuleType('conch'));monkeypatch.setitem(sys.modules,'conch.open_clip_custom',backend)
    attempts=[]
    def prototype(*args):
        attempts.append(1)
        if len(attempts)==1: raise RuntimeError('prototype failure')
        return object()
    monkeypatch.setattr(h,'prototype',prototype)
    scorer=h.FrozenScorer(str(checkpoint),'cpu')
    with pytest.raises(RuntimeError): scorer.gate({'image_path':'missing'})
    assert scorer.model is None
    with pytest.raises(FileNotFoundError): scorer.gate({'image_path':str(tmp_path/'missing')})
    assert scorer.model is model and len(attempts)==4

def test_scope_changes_cache_and_aggregation(tmp_path):
    from adenoma_agent.agentflow.stages.stage4_description.assessment import _inference_key
    from adenoma_agent.agentflow.stages.stage5_evidence.aggregation import AssessmentAggregator
    image=tmp_path/'image';image.write_bytes(b'fixture')
    task=SimpleNamespace(case_id='C',assessment_spec={'scope':{'kind':'slide','slide_id':'a'}},primary_roi=SimpleNamespace(metadata={}))
    first=_inference_key(task,[dict(patch_id='s',image_path=str(image))],(),object())
    task.assessment_spec['scope']['slide_id']='b'
    assert _inference_key(task,[dict(patch_id='s',image_path=str(image))],(),object()) != first
    records=[]
    for slide in ('a','b'):
        result=measure([dict(patch_id='s')],Scorer({'s':.9}),clue_id='C',provenance={'scope':{'kind':'slide','slide_id':slide}})
        records.extend(compositional_ratio_to_evidence('C',result,task_id=slide))
    assert len(AssessmentAggregator().aggregate(records))==2

@pytest.mark.parametrize('description',['surface-limited serration','epithelial maturation','serrated architecture'])
def test_ratio_substring_does_not_change_focal_intent(description):
    from adenoma_agent.agentflow.stages.stage3_retrieval.assessment_planner import ClueAssessmentPlanner
    spec=ClueAssessmentPlanner._infer(dict(clue_id='C',feature_name=description,retrieval_description=description))
    assert spec.assessment_type=='FOCAL_PRESENCE'
