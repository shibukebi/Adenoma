import copy
from pathlib import Path
import pytest
from agentflow.stage4.test_independent_classified import fixtures,classify_all
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.independent import bind_description
from adenoma_agent.agentflow.stages.stage5_evidence.independent_assessment import bind,task_spec,fusion_inputs,IndependentTargetAssessor,schema

def make_not_observed(out,reason):
    target=out['targets'][0]
    target.update(relation='not_observed',reason=reason,matched_aspects=[],opposed_aspects=[],supporting_patch_ids=[],opposing_patch_ids=[])
    for row in target['patch_results']:
        row.update(relation='not_observed',reason=reason,matched_aspects=[],opposed_aspects=[],citations=[],evaluability_basis=[])
    return target


def test_partial_support_does_not_require_complete_target(tmp_path):
    task,ps,patches,value=fixtures(tmp_path,1)
    value['targets'][0]['patch_results'][0]['missing_conditions']=['Other target components not described']
    value['targets'][0]['missing_conditions']=['Other target components not described']
    bound=bind(value,task_spec(task,ps),ps,patches,{})
    assert bound['fusion_eligible'] and bound['consumption'][0]['patch_results'][0]['matched_aspects']
    assert not bound['consumption'][0]['complete_target_confirmation']


@pytest.mark.parametrize('reason',['not_mentioned','detail_or_scope_limited','no_usable_description'])
def test_nonnegative_reasons_are_only_limitations(tmp_path,reason):
    task,ps,patches,value=fixtures(tmp_path,1);target=make_not_observed(value,reason)
    if reason=='detail_or_scope_limited':target['patch_results'][0]['missing_conditions']=['Nuclear detail unresolved']
    if reason=='no_usable_description':patches[0].update(availability='observation_failed',error='Original failure remains')
    bound=bind(value,task_spec(task,ps),ps,patches,{})
    assert bound['fusion_eligible'];good,bad=fusion_inputs(bound);assert good and not bad
    assert good[0]['targets'][0]['patch_results'][0]['reason']==reason


def test_local_nonobservation_has_quote_basis_and_stays_local(tmp_path):
    task,ps,patches,value=fixtures(tmp_path,1);p=patches[0]
    d=bind_description('No expanded glands are seen within this local field.',p['image'],{})
    Path(p['raw_path']).write_text(d['raw_text']);p.update(description=d,classification=classify_all(d))
    f=p['classification']['fragments'][0];cite=dict(description_id=d['description_id'],patch_id=p['image']['patch_id'],**{k:f[k] for k in ['fragment_id','quote','start','end']})
    target=make_not_observed(value,'explicitly_not_seen');row=target['patch_results'][0];row.update(citations=[cite],evaluability_basis=[cite])
    bound=bind(value,task_spec(task,ps),ps,patches,{})
    used=fusion_inputs(bound)[0][0]['targets'][0]['patch_results'][0]
    assert used['evidence_use']=='not_observed' and used['scope']=='local_patch'
    row['evaluability_basis']=[]
    assert bind(value,task_spec(task,ps),ps,patches,{})['fusion_eligible']


def test_conflict_single_opposing_source_and_cross_patch_disagreement(tmp_path):
    task,ps,patches,value=fixtures(tmp_path)
    target=value['targets'][0];row=target['patch_results'][1]
    source=patches[1];d=bind_description('Glands are irregular in size and architecture.',source['image'],{})
    Path(source['raw_path']).write_text(d['raw_text']);source.update(description=d,classification=classify_all(d))
    f=source['classification']['fragments'][0]
    row['citations']=[dict(description_id=d['description_id'],patch_id=source['image']['patch_id'],**{k:f[k] for k in ['fragment_id','quote','start','end']})]
    row.update(relation='conflict',matched_aspects=[],opposed_aspects=['Architecture incompatible with target'])
    target.update(opposing_patch_ids=[row['patch_id']],supporting_patch_ids=[target['patch_results'][0]['patch_id']],cross_patch_disagreement=True)
    bound=bind(value,task_spec(task,ps),ps,patches,{})
    good,bad=fusion_inputs(bound)
    assert not bad and {r['relation'] for r in good[0]['targets'][0]['patch_results']}=={'support','conflict'}
    target['cross_patch_disagreement']=False
    assert bind(value,task_spec(task,ps),ps,patches,{})['consumption'][0]['cross_patch_disagreement']


def test_support_and_not_observed_are_not_disagreement(tmp_path):
    task,ps,patches,value=fixtures(tmp_path)
    target=value['targets'][0];row=target['patch_results'][1]
    row.update(relation='not_observed',reason='not_mentioned',citations=[],matched_aspects=[])
    target['supporting_patch_ids']=[target['patch_results'][0]['patch_id']]
    bound=bind(value,task_spec(task,ps),ps,patches,{})
    good,bad=fusion_inputs(bound);assert good and not bad and not target['cross_patch_disagreement']


def test_file_failure_does_not_forward_bad_source_or_erase_sibling(tmp_path):
    task,ps,patches,value=fixtures(tmp_path)
    bound=bind(value,task_spec(task,ps),ps,patches,{})
    Path(patches[0]['raw_path']).write_text('tampered')
    good,bad=fusion_inputs(bound)
    assert len(good[0]['targets'][0]['patch_results'])==2 and not bad


def test_failure_has_no_fabricated_assessment(tmp_path):
    task,ps,patches,_=fixtures(tmp_path)
    class Fails:
        def generate(self,*args,**kwargs):raise RuntimeError('Fixture API failure')
    with pytest.raises(ValueError):IndependentTargetAssessor(Fails()).assess(task,ps,patches,tmp_path/'assessment')
    assert not (tmp_path/'assessment/assessment.json').exists()
    assert (tmp_path/'assessment/failure.json').exists()


def test_old_relations_and_null_rejected(tmp_path):
    task,ps,patches,value=fixtures(tmp_path,1)
    for old in ['supported','explicitly_not_observed','insufficient_description','conflicting',None]:
        v=copy.deepcopy(value);v['targets'][0]['patch_results'][0]['relation']=old
        assert not bind(v,task_spec(task,ps),ps,patches,{})['fusion_eligible']
    v=copy.deepcopy(value);v['schema_version']='independent_chief_target_assessment_v1'
    assert bind(v,task_spec(task,ps),ps,patches,{})['fusion_eligible']
    assert schema()['properties']['targets']['items']['properties']['relation']['enum']==['support','conflict','not_observed']
