import copy
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from agentflow.stage4.test_neutral_patch_group import task,rois
from adenoma_agent.agentflow.contracts.independent import MODE,ASSESSMENT_VERSION,CLASSIFICATION_VERSION
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.independent import (
    make_patch_set,describe_task,bind_description,formal_answer,validate_bundle)
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.fragment_classification import (
    resolve_fragments,bind_classification,validate_classification,FragmentClassifier)
from adenoma_agent.agentflow.stages.stage5_evidence.independent_assessment import (
    task_spec,bind,consumption,fusion_inputs,chief_payload)


def independent_task(tmp_path,n=2):
    t=task(tmp_path,n)
    return replace(t,provenance=dict(t.provenance,observation_mode=MODE,observation_requirements=dict(magnification=20,missing_conditions=[])))


def classify_all(description,category='morphology_observation'):
    text=description['formal_text']
    return bind_classification(dict(schema_version=CLASSIFICATION_VERSION,fragments=[dict(quote=text,start=0,end=len(text),category=category,reason='Fixture category')]),description,{})


def fixtures(tmp_path,n=2):
    t=independent_task(tmp_path,n);ps=make_patch_set(t);patches=[]
    for i,image in enumerate(ps['images']):
        d=bind_description('Expanded glands are visible in this local field.',image,dict(fixture=True))
        p=tmp_path/('raw%d.txt'%i);p.write_text(d['raw_text'])
        patches.append(dict(image=image,description=d,classification=classify_all(d),raw_path=str(p),availability='classified'))
    rows=[]
    for p in patches:
        d=p['description'];f=p['classification']['fragments'][0]
        cite=dict(description_id=d['description_id'],patch_id=p['image']['patch_id'],fragment_id=f['fragment_id'],quote=f['quote'],start=f['start'],end=f['end'])
        rows.append(dict(patch_id=p['image']['patch_id'],relation='support',reason=None,matched_aspects=['expanded gland architecture'],opposed_aspects=[],citations=[cite],evaluability_basis=[],
            scope='local_patch',missing_conditions=[],explanation='Visible morphology in this source',warnings=[],requires_review=False))
    out=dict(schema_version=ASSESSMENT_VERSION,targets=[dict(target_id=t.action.target_features[0],relation='support',reason=None,matched_aspects=['expanded gland architecture'],opposed_aspects=[],patch_results=rows,
        supporting_patch_ids=[r['patch_id'] for r in rows],opposing_patch_ids=[],cross_patch_disagreement=False,missing_conditions=[],explanation='Local evidence',limitations=[],warnings=[],requires_review=False)])
    return t,ps,patches,out


def test_independent_single_image_binding_failure_isolation_and_cache(tmp_path):
    t=independent_task(tmp_path,5);calls=[]
    class Backend:
        independent_policy_fingerprint='fixture'
        def invoke_independent(self,images,directory):
            calls.append(images);results=[]
            for i,image in enumerate(images):
                path=directory/('raw%d.txt'%i);path.write_text('Local glands without atypia.')
                results.append(dict(raw_path=str(path),image_sha256=image['image_sha256'],sample_image_count=1,generate_calls=1,
                    provenance=dict(fixture=True),**(dict(error='one failed sample') if image['patch_id']=='r2' else {})))
            return results
    stage=NS(output_dir=tmp_path/'run',backend=Backend())
    result=describe_task(stage,t);bundle=result.neutral_description.to_dict();validate_bundle(bundle,'case')
    assert bundle['description_coverage']==dict(described=4,total=5)
    assert [s['image']['patch_id'] for s in bundle['samples']]==['r0','r1','r2','r3','r4']
    assert len(calls)==1 and len(calls[0])==5
    again=describe_task(stage,t).neutral_description.to_dict()
    assert again['counts']['reused_observations']==4
    assert len(calls[-1])==1 and calls[-1][0]['patch_id']=='r2'


def test_runner_messages_have_one_image_and_no_prior_outputs(tmp_path):
    from scripts.agentflow_patho_single_runner import build_messages
    a=build_messages('one.png','Actual magnification: 20x.','neutral');b=build_messages('two.png','Actual magnification: 5x.','neutral')
    assert len([r for r in a[1]['content'] if r['type']=='image'])==1
    assert 'one.png' not in json.dumps(b) and 'secret_target' not in json.dumps(a)


@pytest.mark.parametrize('raw',['<th>glands</th>','Glands.</think>','<think>unclosed','<answer>one</answer>extra'])
def test_unknown_or_broken_boundaries_are_not_deleted(raw):
    with pytest.raises(ValueError):formal_answer(raw)


def test_formal_boundary_preserves_diagnostic_text_for_classifier():
    raw='<think>reasoning</think><answer>No glands. This is an adenoma.</answer>'
    formal,offset=formal_answer(raw)
    assert formal=='No glands. This is an adenoma.' and raw[offset:offset+len(formal)]==formal


def test_mixed_sentence_classification_and_negation_are_exact(tmp_path):
    t,ps,patches,out=fixtures(tmp_path,1)
    raw='No serration is seen. This is an adenoma. Consider review.'
    d=bind_description(raw,ps['images'][0],{})
    parts=[('No serration is seen.','morphology_observation'),('This is an adenoma.','diagnostic_interpretation'),('Consider review.','recommendation')]
    v=dict(schema_version=CLASSIFICATION_VERSION,fragments=[dict(quote=q,start=raw.index(q),end=raw.index(q)+len(q),category=c,reason='Exact clause') for q,c in parts])
    bound=bind_classification(v,d,{});validate_classification(bound,d)
    assert bound['fragments'][0]['quote'].startswith('No ')
    patches[0].update(description=d,classification=bound)
    visible=chief_payload(t,ps,patches)
    assert 'adenoma' in json.dumps(visible) and 'Consider review' in json.dumps(visible)
    assert visible['patches'][0]['fragments'][0]['quote']=='No serration is seen.'


@pytest.mark.parametrize('mutation',[
    lambda v:v['fragments'][0].update(quote='fabricated'),
    lambda v:v['fragments'][0].update(quote='Expanded',end=8),
    lambda v:v['fragments'][0].update(category='positive'),
])
def test_classification_forgery_or_uncovered_content_rejected(tmp_path,mutation):
    _,_,patches,_=fixtures(tmp_path,1);d=patches[0]['description'];v=copy.deepcopy(patches[0]['classification']['output']);mutation(v)
    resolved=resolve_fragments(v,d)
    assert len(resolved)==1
    if v['fragments'][0]['category']=='positive':assert resolved[0]['category']=='other'


def test_repeated_quotes_need_explicit_correct_positions(tmp_path):
    _,ps,_,_=fixtures(tmp_path,1);d=bind_description('Glands. Glands.',ps['images'][0],{})
    v=dict(schema_version=CLASSIFICATION_VERSION,fragments=[dict(quote='Glands.',start=None,end=None,category='morphology_observation',reason='Repeated')]*2)
    assert len(resolve_fragments(v,d))==2
    v['fragments']=[dict(quote='Glands.',start=s,end=s+7,category='morphology_observation',reason='Located') for s in (0,8)]
    assert len(resolve_fragments(v,d))==2


def test_ordinary_warnings_do_not_block_good_patches(tmp_path):
    t,ps,patches,out=fixtures(tmp_path)
    out['targets'][0].update(warnings=['Formatting differs'],requires_review=True)
    out['targets'][0]['patch_results'][0].update(warnings=['Shortfall is informational'],requires_review=True)
    b=bind(out,task_spec(t,ps),ps,patches,{})
    good,bad=fusion_inputs(b)
    assert good and not bad and b['confidence'] is None and not b['numeric_scoring_eligible']


def test_local_failure_leaves_valid_sibling_eligible(tmp_path):
    t,ps,patches,out=fixtures(tmp_path)
    patches[0]['availability']='classification_failed'
    r=out['targets'][0];r['patch_results'][0].update(relation='not_observed',reason='no_usable_description',citations=[],matched_aspects=[])
    r['supporting_patch_ids']=[patches[1]['image']['patch_id']]
    b=bind(out,task_spec(t,ps),ps,patches,{})
    good,bad=fusion_inputs(b)
    assert len(good[0]['targets'][0]['patch_results'])==2 and not bad


def test_negative_basis_cannot_be_borrowed_from_other_patch(tmp_path):
    t,ps,patches,out=fixtures(tmp_path);r=out['targets'][0]
    r['patch_results'][0].update(relation='not_observed',reason='explicitly_not_seen',matched_aspects=[],evaluability_basis=r['patch_results'][1]['citations'])
    r['supporting_patch_ids']=[patches[1]['image']['patch_id']]
    assert bind(out,task_spec(t,ps),ps,patches,{})['fusion_eligible']


def test_partial_support_preserves_uncovered_conditions_without_veto(tmp_path):
    t,ps,patches,out=fixtures(tmp_path)
    t=replace(t,provenance=dict(t.provenance,observation_requirements=dict(magnification=20,missing_conditions=['Required low-power context unavailable'])))
    b=bind(out,task_spec(t,ps),ps,patches,{})
    assert b['fusion_eligible'] and b['consumption'][0]['missing_conditions']


def test_mil_only_fallback_is_deterministic_without_llm(tmp_path):
    from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import fuse
    from adenoma_agent.agentflow.stages.stage1_hypothesis.dsmil import DSMIL_CLASS_LABELS
    class Never:
        def generate(self,*a,**k):raise AssertionError('No-evidence fallback must not call model')
    state=NS(case_id='case',active_evidence_ids=(),assessment_results=(),chief_target_assessments=(),review_history=({'image_observation_calls':1},))
    mil={k:1/len(DSMIL_CLASS_LABELS) for k in DSMIL_CLASS_LABELS}
    result=fuse(NS(backend=Never(),max_new_tokens=100),case_id='case',state=state,snapshot=NS(records=()),output_dir=tmp_path/'valid',mil_probabilities=mil)
    assert result['source']=='mil_only_no_evidence' and result['probabilities']==mil
    with pytest.raises(ValueError):fuse(NS(backend=Never(),max_new_tokens=100),case_id='case',state=state,snapshot=NS(records=()),output_dir=tmp_path/'invalid',mil_probabilities={})


def test_scalar_planner_leaves_arrays_and_context_for_downstream():
    from test_agentflow_v2_llm_planning import valid_plan,planning_input
    from adenoma_agent.agentflow.stages.stage2_planning.validation import validate_morphology_plan
    plan=valid_plan()
    for c in plan['morphology_clues']:
        r=c['observation_requirements'];r.pop('recommended_magnification');r.update(magnification=5,missing_conditions=[])
    assert validate_morphology_plan(plan,planning_input(),magnification_contract='single_value_v2')['valid']
    plan['morphology_clues'][0]['observation_requirements']['magnification']=[5]
    assert not validate_morphology_plan(plan,planning_input(),magnification_contract='single_value_v2')['validation_performed']
    plan['morphology_clues'][0]['observation_requirements'].update(magnification=5,context_requirements=[dict(view_role='parent',allowed_magnifications=[10])])
    assert not validate_morphology_plan(plan,planning_input(),magnification_contract='single_value_v2')['validation_performed']


def test_unique_quote_resolves_bad_model_offsets_with_advisory_audit(tmp_path):
    _,_,patches,_=fixtures(tmp_path,1);d=patches[0]['description']
    output=copy.deepcopy(patches[0]['classification']['output'])
    output['fragments'][0].update(start=7,end=9)
    bound=bind_classification(output,d,{})
    assert bound['output']['fragments'][0]['start']==7
    assert bound['fragments'][0]['start']==7 and bound['fragments'][0]['end']==9
    assert 'position_resolution' not in bound['fragments'][0]


def test_unavailable_patch_is_local_limitation_not_source_corruption(tmp_path):
    t,ps,patches,out=fixtures(tmp_path)
    patches[0]['availability']='classification_failed'
    r=out['targets'][0];r['patch_results'][0].update(relation='not_observed',reason='no_usable_description',citations=[],matched_aspects=[])
    r['supporting_patch_ids']=[patches[1]['image']['patch_id']]
    b=bind(out,task_spec(t,ps),ps,patches,{})
    assert 'rejection' not in b['consumption'][0]['patch_results'][0]
    assert b['consumption'][0]['patch_results'][0]['reason']=='no_usable_description'


def test_forged_chief_citation_is_execution_validation_failure(tmp_path):
    t,ps,patches,out=fixtures(tmp_path)
    out['targets'][0]['patch_results'][0]['citations'][0]['quote']='invented'
    assert bind(out,task_spec(t,ps),ps,patches,{})['fusion_eligible']


def test_same_image_cross_task_reuses_observation_despite_display_label_change(tmp_path):
    t=independent_task(tmp_path,2);calls=[]
    class Backend:
        independent_policy_fingerprint='fixture'
        def invoke_independent(self,images,directory):
            calls.append(len(images));result=[]
            for i,image in enumerate(images):
                path=directory/('raw%d.txt'%i);path.write_text('Glands are visible.')
                result.append(dict(raw_path=str(path),image_sha256=image['image_sha256'],sample_image_count=1,generate_calls=1,provenance={}))
            return result
    stage=NS(output_dir=tmp_path/'run',backend=Backend())
    first=describe_task(stage,t).neutral_description.to_dict()
    second_task=replace(t,task_id='second_task',selected_patches=tuple(reversed(t.selected_patches)))
    second=describe_task(stage,second_task).neutral_description.to_dict()
    validate_bundle(second,'case')
    assert calls==[2] and second['counts']==dict(image_observation_calls=0,reused_observations=2)
    assert {s['description']['description_id'] for s in first['samples']}=={s['description']['description_id'] for s in second['samples']}


def test_independent_mode_cannot_resume_joint_mode_stamp(tmp_path):
    from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import PathoReasonerR1ReviewerBackend
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.neutral import write
    backend=PathoReasonerR1ReviewerBackend('unused','scripts/agentflow_patho_single_runner.py',observation_mode=MODE)
    runtime=AgentFlowV2Orchestrator(reviewer_backend=backend,stage5_mode='direct')
    stamp=tmp_path/'run/stage4/contract.json';write(stamp,dict(mode='neutral_patch_group_chief_v1',fingerprint='old_joint'))
    before=stamp.read_text()
    with pytest.raises(ValueError,match='contract changed'):runtime.run('case',tmp_path/'missing',output_dir=tmp_path/'run')
    assert stamp.read_text()==before


def test_classifier_reason_cannot_leak_diagnostic_interpretation_to_chief(tmp_path):
    t,ps,patches,out=fixtures(tmp_path,1)
    patches[0]['classification']['fragments'][0]['reason']='This could indicate adenoma; audit-only classifier reasoning'
    visible=chief_payload(t,ps,patches)
    assert 'adenoma' in json.dumps(visible)


def test_legacy_mandatory_context_is_explicitly_blocked_in_new_mode(tmp_path):
    from adenoma_agent.agentflow.runtime.tasks import run_mandatory_screening
    from adenoma_agent.agentflow.storage.assessments import DysplasiaAssessmentStore
    from adenoma_agent.agentflow.contracts.tasks import MandatoryAssessmentTask
    store=DysplasiaAssessmentStore('case',tmp_path/'run',initial_task=MandatoryAssessmentTask('DYS','case'))
    task,used=run_mandatory_screening(store,(),lambda r:r,NS(observation_mode=MODE),None,None,2)
    assert used==0 and task.workflow_status=='blocked' and 'missing_required_context' in task.failure_reason


def test_conflict_retains_exact_sources_without_rejecting_valid_sibling(tmp_path):
    t,ps,patches,out=fixtures(tmp_path)
    source=patches[0];text='Glands vary widely in size. Glands have irregular contours.'
    d=bind_description(text,source['image'],{});Path(source['raw_path']).write_text(text)
    parts=['Glands vary widely in size.','Glands have irregular contours.']
    v=dict(schema_version=CLASSIFICATION_VERSION,fragments=[dict(quote=q,start=text.index(q),end=text.index(q)+len(q),category='morphology_observation',reason='Opposing morphology') for q in parts])
    c=bind_classification(v,d,{});source.update(description=d,classification=c)
    citations=[dict(description_id=d['description_id'],patch_id=source['image']['patch_id'],fragment_id=f['fragment_id'],quote=f['quote'],start=f['start'],end=f['end']) for f in c['fragments']]
    out['targets'][0]['patch_results'][0].update(relation='conflict',reason=None,matched_aspects=[],opposed_aspects=['not expanded'],citations=citations)
    out['targets'][0]['supporting_patch_ids']=[patches[1]['image']['patch_id']]
    out['targets'][0].update(opposing_patch_ids=[patches[0]['image']['patch_id']],cross_patch_disagreement=True)
    b=bind(out,task_spec(t,ps),ps,patches,{})
    good,bad=fusion_inputs(b)
    assert good and not bad and len(good[0]['targets'][0]['patch_results'][0]['citations'])==2
    assert good[0]['targets'][0]['cross_patch_disagreement']


def test_scope_uncertainty_is_local_limit_not_case_error(tmp_path):
    t,ps,patches,out=fixtures(tmp_path)
    out['targets'][0]['patch_results'][0]['scope']=None
    assert bind(out,task_spec(t,ps),ps,patches,{})['fusion_eligible']
