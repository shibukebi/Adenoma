"""Single-scale planning and retrieval boundaries; no real model calls."""
import copy
import json
from dataclasses import replace
from types import SimpleNamespace as NS
import pytest
from test_agentflow_v2_llm_planning import valid_plan,planning_input,ScriptedPlanningBackend
from adenoma_agent.agentflow.stages.stage2_planning.validation import validate_morphology_plan
from adenoma_agent.agentflow.stages.stage2_planning.service import PlanningAgent
from adenoma_agent.agentflow.contracts.magnification import PRIMARY_MAGNIFICATION_POLICY


@pytest.mark.parametrize('scales',[[2.5],[5],[10],[20]])
def test_single_primary_scale_accepted(scales):
    plan=valid_plan();plan['morphology_clues'][0]['observation_requirements']['recommended_magnification']=scales
    report=validate_morphology_plan(plan,planning_input())
    assert report['valid'] and report['primary_magnification_policy']==PRIMARY_MAGNIFICATION_POLICY


@pytest.mark.parametrize('scales',[[5,10],[5,5],[],[True],['10'],[40],10,None])
def test_primary_scale_left_to_stage3_without_mutation(scales):
    plan=valid_plan();plan['morphology_clues'][0]['observation_requirements']['recommended_magnification']=scales
    before=copy.deepcopy(plan)
    report=validate_morphology_plan(plan,planning_input())
    assert not report['validation_performed'] and not report['errors']
    assert plan==before


def test_multiscale_plan_does_not_trigger_model_retry(tmp_path):
    bad=valid_plan();bad['morphology_clues'][0]['observation_requirements']['recommended_magnification']=[5,10]
    good=valid_plan();good['morphology_clues'][0]['observation_requirements']['recommended_magnification']=[10]
    agent=PlanningAgent(ScriptedPlanningBackend([bad,good]))
    result=agent.plan(planning_input(),case_id='case',output_dir=tmp_path)
    assert result.status=='ready_for_retrieval' and len(result.attempts)==1
    from pathlib import Path
    rejected=json.loads((Path(result.attempts[0]['artifact_dir'])/'parsed_plan.json').read_text())
    assert rejected['morphology_clues'][0]['observation_requirements']['recommended_magnification']==[5,10]
    assert result.parsed_plan==bad


@pytest.mark.parametrize('scales',[[5,10],[],[True],['20']])
def test_stage3_rank_rejects_ambiguous_scales_before_model(scales):
    from agentflow.stage3.test_focal_similarity import setup,Mock,roi
    model=Mock();stage,action=setup(model)
    winner,audit=stage.rank_focal_candidates(action,[roi('x')],description='query',scales=scales)
    assert winner is None and not model.calls and 'Exactly one' in audit['reason']


def test_top5_never_uses_other_scale_to_fill_shortfall(tmp_path):
    from agentflow.stage4.test_neutral_patch_group import rois,task,Rank
    from adenoma_agent.agentflow.contracts.neutral import MODE
    from adenoma_agent.agentflow.stages.stage3_retrieval.service import PatchRetrievalStage
    from adenoma_agent.agentflow.stages.stage3_retrieval.cropper import ExistingImageROICropper
    candidates=rois(tmp_path,6)
    candidates=[replace(r,scale=10) if i<4 else r for i,r in enumerate(candidates)]
    stage=PatchRetrievalStage(None,ExistingImageROICropper(),conch_client=Rank(),observation_mode=MODE)
    winner,audit=stage.rank_focal_candidates(task(tmp_path,1).action,candidates,description='query',scales=[20])
    assert winner and audit['actual_patch_count']==2 and audit['patch_count_shortfall']
    assert {r['magnification'] for r in audit['selected_patches']}=={20}
    assert len(audit['attempted_candidate_ids'])==2
    assert audit['primary_magnification']==20 and audit['primary_magnification_policy']==PRIMARY_MAGNIFICATION_POLICY


def test_missing_requested_scale_is_failure_without_fallback():
    from agentflow.stage3.test_focal_similarity import setup,Mock,roi
    model=Mock();stage,action=setup(model)
    winner,audit=stage.rank_focal_candidates(action,[roi('x',scale=10)],description='query',scales=[20])
    assert winner.scale==10 and audit['magnification_adapted'] and model.calls


def test_group_rejects_mixed_selected_scales_but_accepts_parent_context(tmp_path):
    from agentflow.stage4.test_neutral_patch_group import task
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.neutral import build_group,validate_group,fingerprint
    t=task(tmp_path,2)
    mixed=replace(t,selected_patches=(t.selected_patches[0],replace(t.selected_patches[1],scale=10)))
    with pytest.raises(ValueError,match='one primary magnification'):build_group(mixed)
    parent=replace(t.primary_roi,roi_id='parent',scale=10)
    group=build_group(replace(t,group_context_views=(('parent_architecture',parent),))).to_dict()
    validate_group(group)
    assert [r['magnification'] for r in group['images']]==[20,20,10]
    tampered=copy.deepcopy(group);tampered['images'][0]['magnification']=10
    tampered['group_id']='PG_'+fingerprint({k:v for k,v in tampered.items() if k!='group_id'})
    with pytest.raises(ValueError,match='one primary magnification'):validate_group(tampered)


@pytest.mark.parametrize('scales',[[5,10],[10],None])
def test_compiled_retrieval_rejects_ambiguous_or_changed_scale(scales):
    from adenoma_agent.agentflow.contracts.stages import MorphologyEvidenceRequest,RetrievalPlan,RetrievalOperation
    from adenoma_agent.agentflow.stages.stage3_retrieval.validation import RetrievalPlanValidator
    from adenoma_agent.agentflow.stages.stage3_retrieval.tools import default_retrieval_tool_registry
    request=MorphologyEvidenceRequest('r','case','stage2_clue','observe','/clues/0',observation_requirements={'recommended_magnification':[5]})
    parameters={'request_id':'r'}
    if scales is not None:parameters['scales']=scales
    plan=RetrievalPlan('p','case',0,'ready_for_execution',('r',),(RetrievalOperation('o','candidate_roi_search','r',parameters),))
    assert not RetrievalPlanValidator(default_retrieval_tool_registry()).validate(plan,[request])['valid']
