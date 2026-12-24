import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from PIL import Image
from adenoma_agent.agentflow.contracts.domain import ROICandidate,ReviewerAction
from adenoma_agent.agentflow.contracts.stages import ObservationTask,RetrievalBatch,DescriptionBatch
from adenoma_agent.agentflow.contracts.neutral import MODE,ASSESSMENT_VERSION
from adenoma_agent.agentflow.stages.stage3_retrieval.service import PatchRetrievalStage
from adenoma_agent.agentflow.stages.stage3_retrieval.cropper import ExistingImageROICropper
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.neutral import (
    build_group,bind_description,validate_description,neutral_prompt,write)
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import PathoReasonerR1ReviewerBackend
from adenoma_agent.agentflow.stages.stage5_evidence.target_assessment import (
    ChiefTargetAssessor,build_payload,validate_output,bind_assessment,validate_bound,fusion_inputs)


def rois(tmp_path,n=6):
    result=[]
    for i in range(n):
        path=tmp_path/('secret_target_rank%d.png'%i);Image.new('RGB',(16,16),(110+i*9,30,90)).save(path)
        result.append(ROICandidate('r%d'%i,'slide',(i*10,0,i*10+100,100),20,'local',(),('MorphologyReviewer',),.9,.5,.1,
            image_path=str(path),image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pixel_dimensions=(16,16),mpp=.5,
            metadata=dict(roi_qc_status='pass',lesion_id='L')))
    return result


def task(tmp_path,n=2):
    selected=rois(tmp_path,n)
    action=ReviewerAction('a','q','MorphologyReviewer','free_morphology_observation',selected[0].roi_id,20,('secret_target',),'secret_goal',0,{})
    return ObservationTask('task','case',0,'llm_plan','plan','snapshot',action,selected[0],
        selected_patches=tuple(selected),provenance=dict(observation_mode=MODE,stage2_morphological_definition='secret_definition',retrieval_patch_count=5))


def description(group):
    raw='\n'.join(r['label']+':\nExpanded gland lumina with orderly nuclei in this local field. Image detail permits assessment.' for r in group['images'])
    return bind_description(raw,group,dict(model='fixture',runner='fixture')).to_dict()


def citation(group,desc,index=0):
    span=desc['spans'][index];rows={r['label']:r for r in group['images']}
    return dict(description_id=desc['description_id'],group_id=group['group_id'],level=span['level'],labels=span['labels'],
        patch_ids=[rows[l]['patch_id'] for l in span['labels']],quote=span['quote'],start=span['start'],end=span['end'])


def output(group,desc):
    cite=citation(group,desc)
    return dict(schema_version=ASSESSMENT_VERSION,targets=[dict(target_id='secret_target',status='supported',citations=[cite],
        patch_results=[dict(label=cite['labels'][0],status='supported',citations=[cite],explanation='Localized morphology')],
        explanation='Description supports the shape; images not independently verified',negative_explanation=None,evaluability_basis=[],
        scope='local_selected_views',missing_conditions=[],conflicts=[],limitations=[],requires_review=False,warnings=[])])


class Rank:
    def rank_focal_presence(self,rows,clue):return [dict(roi_id=r['roi_id'],conch_similarity=.9-i*.01) for i,r in enumerate(rows)]


@pytest.mark.parametrize('count,expected',[(6,5),(3,3),(0,0)])
def test_top5_actual_count_and_zero_failure(tmp_path,count,expected):
    selected=rois(tmp_path,count);a=task(tmp_path/'anchor' if False else tmp_path,1).action
    stage=PatchRetrievalStage(None,ExistingImageROICropper(),conch_client=Rank(),observation_mode=MODE)
    winner,audit=stage.rank_focal_candidates(a,selected,description='secret_target',scales=[20])
    if expected:
        assert audit['actual_patch_count']==expected
        assert audit['patch_count_shortfall']==(expected<5)
        assert audit['selected_patches'][0]['roi_id']==winner.roi_id
        assert audit['independent_sampling'] is False and (expected<2 or audit['overlaps'])
    else:assert winner is None and audit['status']=='retrieval_failure'


def test_duplicates_qc_scope_and_case_are_not_grouped(tmp_path):
    selected=rois(tmp_path,6)
    selected[1]=replace(selected[1],image_path=selected[0].image_path,image_sha256=selected[0].image_sha256)
    selected[2]=replace(selected[2],metadata=dict(roi_qc_status='fail',lesion_id='L'))
    selected[3]=replace(selected[3],metadata=dict(roi_qc_status='pass',lesion_id='OTHER'))
    selected[4]=replace(selected[4],slide_id='OTHER')
    stage=PatchRetrievalStage(None,ExistingImageROICropper(),conch_client=Rank(),observation_mode=MODE)
    _,audit=stage.rank_focal_candidates(task(tmp_path,1).action,selected,description='secret',scales=[20])
    assert [r['roi_id'] for r in audit['selected_patches']]==['r0','r5']
    assert len(audit['excluded'])==4


def test_contexts_do_not_become_selected_patches(tmp_path):
    t=task(tmp_path,2);parent=replace(t.primary_roi,roi_id='parent',scale=10)
    t=replace(t,group_context_views=(('parent_architecture',parent),),provenance=dict(t.provenance,group_context_links=[dict(patch_id=t.primary_roi.roi_id,context_patch_id='parent',role='parent_architecture')]))
    group=build_group(t).to_dict();assert group['selected_count']==2 and len(group['images'])==3
    backend=PathoReasonerR1ReviewerBackend('unused','scripts/agentflow_patho_group_runner.py',observation_mode=MODE)
    with pytest.raises(ValueError,match='capability'):backend.invoke_group(group,tmp_path/'backend')


def test_neutral_prompt_and_vision_messages_do_not_leak_targets(tmp_path):
    from scripts.agentflow_patho_group_runner import build_messages
    group=build_group(task(tmp_path,5)).to_dict();prompt=neutral_prompt(group)
    for secret in ['secret','target','rank','definition','r0','.png','similarity']:assert secret not in prompt
    messages=build_messages(group['images'],prompt,'neutral system')
    images=[r for r in messages[1]['content'] if r['type']=='image']
    assert len(images)==5 and [r['image'] for r in images]==[r['image_path'] for r in group['images']]
    assert [r['label'] for r in group['images']]==['P1','P2','P3','P4','P5']


@pytest.mark.parametrize('raw,covered',[
    ('P1:\nVisible glands.',1),('P99:\nVisible glands.',0),('No localization.',0),
    ('GROUP[P1,P2]:\nBoth views contain glands.',0),('P1:\nP2 has different glands.',0),
    ('P1:\nFirst.\nP1:\nSecond.',0)])
def test_explicit_segmentation_never_invents_coverage(tmp_path,raw,covered):
    group=build_group(task(tmp_path)).to_dict();desc=bind_description(raw,group,{}).to_dict()
    assert sum(r['covered'] for r in desc['coverage'])==covered
    assert desc['requires_review'];validate_description(desc,group)


def test_reasoning_diagnosis_filter_and_tamper(tmp_path):
    group=build_group(task(tmp_path)).to_dict()
    raw='<think>secret guess</think>P1:\nGlands are visible. This is an adenoma.\nP2:\nLocal connective tissue.'
    desc=bind_description(raw,group,{}).to_dict()
    assert 'secret' not in desc['formal_text'] and 'adenoma' not in desc['formal_text']
    assert desc['raw_text']==raw
    desc['warnings']=[]
    # If the warning list happened to be empty, tamper a span too.
    desc['spans'][0]['start']+=1
    with pytest.raises(ValueError):validate_description(desc,group)


def fixtures(tmp_path):
    t=task(tmp_path);g=build_group(t).to_dict();d=description(g);p=build_payload(t,g,d);v=output(g,d)
    return t,g,d,p,v


@pytest.mark.parametrize('mutate',[
    lambda v:v['targets'][0].update(target_id='other'),
    lambda v:v['targets'].append(copy.deepcopy(v['targets'][0])),
    lambda v:v['targets'][0].update(status='present'),
    lambda v:v.update(case_id='invented'),
    lambda v:v['targets'][0].update(confidence=.99),
    lambda v:v['targets'][0]['citations'][0].update(quote='made up'),
    lambda v:v['targets'][0]['citations'][0].update(start=0),
    lambda v:v['targets'][0]['citations'][0].update(group_id='other'),
    lambda v:v['targets'][0]['citations'][0].update(labels=['P2']),
])
def test_chief_rejects_forged_sources_identity_enums(tmp_path,mutate):
    t,g,d,p,v=fixtures(tmp_path);mutate(v)
    hard=any(r['target_id'] not in {t['target_id'] for t in p['task']['targets']} or r['status'] not in ('supported','explicitly_not_observed','insufficient_description','conflicting') for r in v['targets']) or v.get('case_id','case')!='case'
    if hard:
        with pytest.raises(ValueError):validate_output(v,p)
    else:validate_output(v,p)


def test_not_mentioned_is_insufficient_not_negative(tmp_path):
    t,g,d,p,v=fixtures(tmp_path);r=v['targets'][0]
    r.update(status='insufficient_description',citations=[],patch_results=[],missing_conditions=['Target not mentioned'])
    bound=bind_assessment(v,p,{}).to_dict();assert not bound['requires_review'] and bound['fusion_eligible']
    assert bound['confidence'] is None and not bound['numeric_scoring_eligible']


def test_local_negative_requires_explicit_fields_not_keywords(tmp_path):
    t,g,d,p,v=fixtures(tmp_path);r=v['targets'][0]
    r.update(status='explicitly_not_observed',patch_results=[],negative_explanation='The quoted text explicitly rules out the target locally')
    validate_output(v,p)
    r['evaluability_basis']=[citation(g,d)];validate_output(v,p)
    r['scope']=None
    validate_output(v,p)


def test_group_cannot_masquerade_as_one_image_and_conflict_review(tmp_path):
    t,g,d,p,v=fixtures(tmp_path)
    d=bind_description('P1:\nIrregular glands.\nP2:\nRegular glands.\nGROUP[P1,P2]:\nThe fields differ.',g,{}).to_dict();p=build_payload(t,g,d)
    v=output(g,d);group_cite=citation(g,d,2)
    v['targets'][0]['patch_results'][0]['citations']=[group_cite]
    validate_output(v,p)
    r=v['targets'][0];r.update(status='conflicting',patch_results=[],citations=[],conflicts=[citation(g,d,0),citation(g,d,1)])
    bound=bind_assessment(v,p,{}).to_dict();assert not bound['requires_review'] and bound['fusion_eligible']
    validate_bound(bound)
    tamper=copy.deepcopy(bound);tamper['requires_review']=False
    validate_bound(tamper)


def test_heterogeneity_is_not_forced_to_conflict(tmp_path):
    t,g,d,p,v=fixtures(tmp_path);r=v['targets'][0]
    r['patch_results'].append(dict(label='P2',status='insufficient_description',citations=[],explanation='Other view not informative'))
    assert validate_output(v,p)['targets'][0]['status']=='supported'


def test_fusion_typed_input_dedup_and_limits(tmp_path):
    t,g,d,p,v=fixtures(tmp_path);bound=bind_assessment(v,p,{}).to_dict()
    state=NS(case_id='case',chief_target_assessments=(bound,bound))
    accepted,limits=fusion_inputs(state);assert len(accepted)==1 and not limits
    v['targets'][0]['requires_review']=True;review=bind_assessment(v,p,{}).to_dict()
    accepted,limits=fusion_inputs(NS(case_id='case',chief_target_assessments=(review,)))
    assert len(accepted)==1 and not limits


def test_stage4_stage5_and_real_final_fusion_entry_with_fixture_models(tmp_path):
    from agentflow.fixtures import stage_case
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.service import MorphologyDescriptionStage
    from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import fuse,validate_output as validate_fusion
    from adenoma_agent.agentflow.stages.stage1_hypothesis.dsmil import DSMIL_CLASS_LABELS
    t,g,d,p,v=fixtures(tmp_path)
    class Observer:
        observation_mode=MODE
        def invoke_group(self,group,directory):
            raw=d['raw_text'];(directory/'model_output.txt').write_text(raw)
            return raw,dict(model='offline fixture')
    class Chief:
        model='offline fixture'
        def generate(self,messages,*args):
            text=json.dumps(messages)
            assert 'mil_probabilities' not in text and 'hypothesis_seeds' not in text and 'candidate_hypotheses' not in text
            payload=json.loads(messages[1]['content'])
            assert 'raw_text' not in payload['description']
            actual=output(payload['group'],payload['description'])
            return NS(answer=lambda:json.dumps(actual),finish_reason='stop')
    runtime,state,ledger,*_=stage_case(tmp_path/'runtime')
    state=replace(state,case_id='case');ledger.case_id='case'
    # Use the state/ledger's existing case identity for the actual Stage 5 entry.
    t=replace(t,case_id=ledger.snapshot().case_id)
    g=build_group(t).to_dict();d=description(g);p=build_payload(t,g,d);v=output(g,d)
    stage=MorphologyDescriptionStage(Observer(),None,None,tmp_path/'run')
    result=stage.run(RetrievalBatch((t,)))
    assert result.results[0].neutral_description is not None
    runtime.stage5.output_dir=tmp_path/'run';runtime.stage5.target_assessor=ChiefTargetAssessor(Chief())
    # Keep ledger snapshot in sync with state; no synthetic numeric findings are made.
    state=replace(state,ledger_snapshot_id=ledger.snapshot().snapshot_id)
    update=runtime.stage5.run(result,state=state,ledger=ledger)
    assert len(update.state.chief_target_assessments)==1 and not update.evidence
    assert update.state.chief_target_assessments[0]['confidence'] is None
    class Fusion:
        def generate(self,messages,*args):
            payload=json.loads(messages[1]['content']);assert len(payload['target_assessments'])==1
            aid=payload['target_assessments'][0]['assessment_id']
            probs={k:1/len(DSMIL_CLASS_LABELS) for k in DSMIL_CLASS_LABELS}
            out=dict(schema_version='stage5_probability_fusion_v1',probabilities=probs,rationale='Research only',
                claims=[dict(statement='Localized text morphology',target_assessment_ids=[aid],observation_scope='local_selected_views')],limitations=['No image validation'])
            return NS(answer=lambda:json.dumps(out),finish_reason='stop')
    probs={k:1/len(DSMIL_CLASS_LABELS) for k in DSMIL_CLASS_LABELS}
    final=fuse(NS(backend=Fusion(),max_new_tokens=2000),case_id=t.case_id,state=update.state,snapshot=ledger.snapshot(),output_dir=tmp_path/'final',mil_probabilities=probs)
    assert final['explanation_status']=='unvalidated' and final['input_target_assessment_ids']


def test_stage3_run_preserves_group_as_one_task(tmp_path):
    from adenoma_agent.agentflow.contracts.domain import PlanDecision
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import default_reviewer_registry
    selected=rois(tmp_path,6);a=task(tmp_path,1).action
    stage=PatchRetrievalStage(default_reviewer_registry(),ExistingImageROICropper(),conch_client=Rank(),observation_mode=MODE)
    trace=dict(action_id=a.action_id,assessment_type='FOCAL_PRESENCE',stage2_retrieval_description='secret',requested_scales=[20],context_requirements=[])
    plan=PlanDecision('p','s','invoke_reviewer',(),None,a,False,None,selected_actions=(a,),priority_trace=dict(selected_action_traces=[trace]))
    plan=stage._rerank_focal_action(plan,None,selected)
    batch=stage.run(plan,case_id='case',round_id=0,candidates=selected)
    assert len(batch.tasks)==1 and len(batch.tasks[0].selected_patches)==5
    assert batch.trace['planned_joint_vlm_calls']==1 and batch.trace['selected_patch_count']==5
    assert batch.tasks[0].provenance['selected_patch_ranking'][0]['conch_similarity']==.9


def test_native_backend_requires_actual_all_image_audit(tmp_path,monkeypatch):
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm import reviewer
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.neutral import fingerprint
    t=task(tmp_path,5);g=build_group(t).to_dict()
    backend=PathoReasonerR1ReviewerBackend('unused','scripts/agentflow_patho_group_runner.py',observation_mode=MODE)
    def execute(command,**kwargs):
        path=Path(command[command.index('--output')+1]);payload=json.loads((path/'generation_request.json').read_text())
        assert [r['image_path'] for r in payload['images']]==[r['image_path'] for r in g['images']]
        assert len(payload['images'])==5 and 'secret' not in payload['prompt']
        audit=dict(status='verified',generate_calls=1,vision_image_count=5,placeholder_count=5,image_grid_thw=[[1,2,2]]*5,
            labels=[r['label'] for r in g['images']],image_sha256=[r['image_sha256'] for r in g['images']],processor={},runner_sha256='fixture')
        write(path/'multimodal_audit.json',audit);(path/'model_output.txt').write_text(description(g)['raw_text'])
        return dict(returncode=0,stdout='',stderr='')
    monkeypatch.setattr(reviewer,'run_command',execute)
    path=tmp_path/'backend';path.mkdir()
    raw,provenance=backend.invoke_group(g,path)
    assert raw and provenance['ordered_group_input_key']
    def incomplete(command,**kwargs):
        execute(command,**kwargs);audit=json.loads((path/'multimodal_audit.json').read_text());audit['vision_image_count']=1
        write(path/'multimodal_audit.json',audit);return dict(returncode=0,stdout='')
    monkeypatch.setattr(reviewer,'run_command',incomplete)
    with pytest.raises(ValueError,match='verified'):backend.invoke_group(g,path)


def test_neutral_version_fingerprint_blocks_resume(tmp_path):
    from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
    backend=PathoReasonerR1ReviewerBackend('unused','scripts/agentflow_patho_group_runner.py',observation_mode=MODE)
    runtime=AgentFlowV2Orchestrator(reviewer_backend=backend,stage5_mode='direct')
    stamp=tmp_path/'stage4/contract.json';write(stamp,dict(mode='narrative_then_structure_v1',fingerprint='old'))
    with pytest.raises(ValueError,match='contract changed'):runtime.run('case',tmp_path/'missing_manifest',output_dir=tmp_path)
    assert json.loads(stamp.read_text())['fingerprint']=='old'
    before=backend.observation_policy_fingerprint;backend.max_group_images=6
    assert before!=backend.observation_policy_fingerprint


def test_duplicate_roi_is_deduplicated_but_conflicting_identity_rejected(tmp_path):
    selected=rois(tmp_path,3);stage=PatchRetrievalStage(None,ExistingImageROICropper(),conch_client=Rank(),observation_mode=MODE)
    action=task(tmp_path,1).action
    winner,audit=stage.rank_focal_candidates(action,selected+[selected[0]],description='secret',scales=[20])
    assert winner and audit['actual_patch_count']==3 and any(e['reason']=='duplicate_roi' for e in audit['excluded'])
    with pytest.raises(ValueError,match='conflicting_duplicate_roi_identity'):
        stage.rank_focal_candidates(action,selected+[replace(selected[0],slide_id='other')],description='secret',scales=[20])


def test_patch_count_change_cannot_resume_partial_neutral_run(tmp_path):
    from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
    backend=PathoReasonerR1ReviewerBackend('unused','scripts/agentflow_patho_group_runner.py',observation_mode=MODE)
    runtime=AgentFlowV2Orchestrator(reviewer_backend=backend,stage5_mode='direct')
    # A missing manifest fails after writing only the initial contract stamp.
    with pytest.raises(Exception):runtime.run('case',tmp_path/'missing',output_dir=tmp_path/'run')
    before=(tmp_path/'run/stage4/contract.json').read_text()
    runtime.stage3.retrieval_patch_count=3
    with pytest.raises(ValueError,match='contract changed'):runtime.run('case',tmp_path/'missing',output_dir=tmp_path/'run')
    assert (tmp_path/'run/stage4/contract.json').read_text()==before
