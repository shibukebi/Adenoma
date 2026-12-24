"""Minimal identity/numeric contract supersedes the former layered text checks."""
import json
from types import SimpleNamespace as NS
from dataclasses import replace
import pytest
from agentflow.stage5.test_probability_fusion import inputs,probs,output
from adenoma_agent.agentflow.contracts.validation import L1ValidationError
from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import fuse,SCORE_VERSION

@pytest.mark.parametrize('score',[False,True])
@pytest.mark.parametrize('explanation',[dict(claims=[],rationale='',limitations=None),dict(claims='unstructured',rationale=['raw'],limitations=17),dict(claims=[dict(statement='Whole-slide negative',evidence_ids=['invented'])],rationale='arbitrary',limitations=[])])
def test_numeric_proposal_is_final_without_text_checks(tmp_path,score,explanation):
    state,snapshot=inputs();proposal=output();proposal.update(explanation);calls=[]
    if score:proposal.update(schema_version=SCORE_VERSION,class_scores=proposal.pop('probabilities'))
    def generate(messages,*a):calls.append(messages);return NS(answer=lambda:json.dumps(proposal),finish_reason='length')
    result=fuse(NS(backend=NS(generate=generate),max_new_tokens=100),case_id='case',state=state,snapshot=snapshot,output_dir=tmp_path,mil_probabilities=probs(),score_mode=score)
    assert result['probabilities']==output()['probabilities']!=probs() and len(calls)==1
    assert all(result[k]==v for k,v in explanation.items())
    assert not any(k in result for k in ('valid_ref_ratio','dropped_invalid_refs','has_scope_overclaim'))
    assert not (tmp_path/'stage5_probability_fusion/id_mapping.json').exists()
    assert json.loads(calls[0][1]['content'])['evidence'][0]['evidence_id']=='e1'


def test_source_binding_remains_hard(tmp_path):
    state,snapshot=inputs();state.case_id='foreign'
    with pytest.raises(L1ValidationError):fuse(NS(),case_id='case',state=state,snapshot=snapshot,output_dir=tmp_path,mil_probabilities=probs())


def test_paraphrase_and_offsets_are_not_rechecked(tmp_path):
    from agentflow.stage4.test_independent_classified import fixtures
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.fragment_classification import bind_classification
    from adenoma_agent.agentflow.stages.stage5_evidence.independent_assessment import bind,task_spec,fusion_inputs
    t,ps,patches,out=fixtures(tmp_path,1);source=patches[0]
    value=dict(schema_version='patch_text_classification_v1',fragments=[dict(quote='A nonempty paraphrase absent from the source',category='diagnostic_interpretation',start=-100,end='ignored')])
    bound=bind_classification(value,source['description'],{})
    assert bound['fragments'][0]['consumption_eligible'] and bound['fragments'][0]['start']==-100
    source['classification']=bound
    row=out['targets'][0]['patch_results'][0];row.update(relation='not_observed',reason=None,citations=[],evaluability_basis=[],matched_aspects=[])
    out['targets'][0]['relation']='not_observed'
    accepted,limits=fusion_inputs(bind(out,task_spec(t,ps),ps,patches,{}))
    assert accepted and not limits and accepted[0]['targets'][0]['patch_results'][0]['eligible']


@pytest.mark.parametrize('relation,expected',[('support',1),('conflict',-1),('not_observed',0)])
def test_composition_flags_never_drop_explicit_target(relation,expected):
    from adenoma_agent.agentflow.contracts.domain import AssessmentResult
    from adenoma_agent.agentflow.knowledge import default_knowledge_base
    from adenoma_agent.agentflow.stages.stage5_evidence.mapping import AssessmentEvidenceMapper
    a=AssessmentResult('a','COMPOSITIONAL_RATIO',feature='unknown_morphology',quality=0,metadata=dict(hypothesis_id='H_TA',relation=relation,diagnostic_valid=False,protocol_id='conch_hierarchical_architecture_v1',validity={}))
    interpreted,effects=AssessmentEvidenceMapper(default_knowledge_base()).map([a])
    assert len(effects)==1 and effects[0].contribution==expected
    assert len(interpreted)==1


def test_exact_latest_only_and_indexed_parity():
    from agentflow.stage5.test_normalization_indexed_equivalence import row
    from adenoma_agent.agentflow.stages.stage5_evidence.normalization import EvidenceNormalizer
    from adenoma_agent.agentflow.stages.stage5_evidence.normalization_indexed import IndexedEvidenceNormalizer
    first=replace(row('a'),patch_id='p');other=replace(row('b'),patch_id='q')
    latest=replace(first,evidence_id='latest',status='absent',metadata=dict(review_status='rejected',independence=0))
    result=EvidenceNormalizer().normalize([first,other,latest])
    assert [r.evidence_id for r in result.records]==['Eb','latest']
    assert result.relations==() and set(result.independence.values())=={1}
    assert IndexedEvidenceNormalizer().normalize([first,other,latest])==result


def test_decision_does_not_gate_on_explanation():
    from adenoma_agent.agentflow.stages.stage5_evidence.decision import validated_decision
    state=NS(diagnostic_confidence=dict(status='calibrated'),diagnostic_readiness=dict(diagnostic_ready=True))
    assert validated_decision(state,dict(final_label='SSL',claims=[],has_scope_overclaim=True),upstream_warnings=['advisory'])['validated']


def test_runtime_retains_legal_probabilities_with_unstructured_explanation(tmp_path):
    from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
    from adenoma_agent.agentflow.stages.stage5_evidence.deepseek import DeepSeekStage5Diagnosis
    from adenoma_agent.agentflow.contracts.domain import EvidenceRecord
    from agentflow.fixtures import RasterFixtureCropper
    from test_agentflow_v2_runtime import _available_seed,_manifest_row,_write_jsonl
    proposal=output();proposal.update(rationale=['unchanged'],claims=99,limitations=17)
    calls=[]
    def generate(*args):calls.append(1);return NS(answer=lambda:json.dumps(proposal),finish_reason='stop')
    runtime=AgentFlowV2Orchestrator(stage5_mode='direct',validation_mode='research',output_policy='single_pass_global_argmax_v1',
        stage5_diagnosis=DeepSeekStage5Diagnosis(NS(generate=generate),mode='probability_fusion'),cropper=RasterFixtureCropper(),max_actions=0,
        task_registry={'dysplasia_screening':{'enabled':False,'mandatory':True,'independent_of_top3':True,'execution_stage':'stage_3','requires_vlm_observation':True}})
    record=EvidenceRecord('fixture','case_001','tissue_context_evidence','extracted_morphology','uncertain',1,'fixture','1',metadata=dict(assessment_type='FOCAL_PRESENCE',hypothesis_id='H_SSL',relation='support'))
    result=runtime.run('case_001',_write_jsonl(tmp_path/'manifest.jsonl',[_manifest_row()]),initial_evidence=(record,),dsmil_result=_available_seed(),output_dir=tmp_path/'run')
    assert len(calls)==1
    assert result.chief_decision.research_prediction['dataset_prediction']['probabilities']==proposal['probabilities']
    assert result.chief_decision.subtype_interpretation['claims']==99
    assert result.chief_decision.subtype_interpretation['limitations']==17


def test_taxonomy_keeps_grade_categories_independent():
    from adenoma_agent.agentflow.contracts.domain import AssessmentResult
    from adenoma_agent.agentflow.knowledge import default_knowledge_base
    from adenoma_agent.agentflow.stages.stage5_evidence.mapping import AssessmentEvidenceMapper
    assessment=AssessmentResult('a','FOCAL_PRESENCE',feature='unknown',metadata=dict(hypothesis_relations={'SSL':'support','SSLD':'conflict'}))
    _,effects=AssessmentEvidenceMapper(default_knowledge_base()).map([assessment])
    assert len(effects)==2
    assert {e.hypothesis_id for e in effects}=={'H_SSL','H_SSLD'}
    assert effects[0].contribution*effects[1].contribution<0


def test_identity_only_classification_and_assessment_reject_cross_patch(tmp_path):
    from agentflow.stage4.test_independent_classified import fixtures
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.fragment_classification import resolve_fragments
    from adenoma_agent.agentflow.stages.stage5_evidence.independent_assessment import bind,task_spec
    task,ps,patches,value=fixtures(tmp_path,1)
    with pytest.raises(L1ValidationError):resolve_fragments(dict(fragments=[dict(quote='Free paraphrase',category='morphology_observation',patch_id='foreign')]),patches[0]['description'])
    value['targets'][0]['patch_results'][0]['patch_id']='foreign'
    with pytest.raises(L1ValidationError):bind(value,task_spec(task,ps),ps,patches,{})


def test_complete_nonnegative_probability_proposal_is_normalized_without_retry(tmp_path):
    state,snapshot=inputs();proposal=output();proposal['probabilities']=dict.fromkeys(probs(),.08)
    calls=[]
    def generate(*args):calls.append(1);return NS(answer=lambda:json.dumps(proposal),finish_reason='stop')
    result=fuse(NS(backend=NS(generate=generate),max_new_tokens=100),case_id='case',state=state,snapshot=snapshot,output_dir=tmp_path,mil_probabilities=probs())
    assert len(calls)==1 and sum(result['probabilities'].values())==pytest.approx(1)
    assert result['numeric_normalization']=='nonnegative_proposal_rescaled'
    assert result['raw_probability_values']==proposal['probabilities']


def test_one_malformed_stance_does_not_erase_valid_sibling(tmp_path):
    from agentflow.stage4.test_independent_classified import fixtures
    from adenoma_agent.agentflow.stages.stage5_evidence.independent_assessment import bind,task_spec,fusion_inputs
    task,ps,patches,value=fixtures(tmp_path,2)
    value['targets'][0]['patch_results'][0]['relation']=None
    bound=bind(value,task_spec(task,ps),ps,patches,{})
    accepted,_=fusion_inputs(bound)
    assert len(accepted[0]['targets'][0]['patch_results'])==1
    assert bound['validation_warnings']


def test_nested_planning_extra_fields_do_not_block():
    from agentflow.stage2.test_planning_boundary import valid_plan,planning_input
    from adenoma_agent.agentflow.stages.stage2_planning.validation import validate_morphology_plan
    data=planning_input();plan=valid_plan(data)
    plan['planning_summary']['extra']='ignored'
    plan['differential_pairs'][0]['extra']='ignored'
    plan['morphology_clues'][0]['observation_requirements']['extra']='ignored'
    result=validate_morphology_plan(plan,data)
    assert not result['validation_performed']
    assert plan['morphology_clues'][0]['observation_requirements']['extra']=='ignored'


def test_explicit_valid_diagnosis_not_filtered_by_evidence_group():
    from agentflow.stage5.test_assessment_pipeline import AssessmentPipelineTest,observation
    engine,ledger,state=AssessmentPipelineTest().initial()
    ledger.append(observation('a',metadata=dict(evidence_group='dysplasia_evidence',hypothesis_id='H_TA',relation='support')))
    updated=engine.update(state,ledger.snapshot())
    assert updated.hypothesis('H_TA').evidence_score==1


def test_final_fusion_inputs_exact_deduplicate_patch_target(tmp_path):
    from copy import deepcopy
    from agentflow.stage4.test_independent_classified import fixtures
    from adenoma_agent.agentflow.stages.stage5_evidence.independent_assessment import bind,task_spec
    from adenoma_agent.agentflow.stages.stage5_evidence.target_assessment import fusion_inputs
    task,ps,patches,value=fixtures(tmp_path,1)
    older=bind(value,task_spec(task,ps),ps,patches,{})
    newer_value=deepcopy(value)
    newer_value['targets'][0]['patch_results'][0]['relation']='conflict'
    newer=bind(newer_value,task_spec(task,ps),ps,patches,{})
    accepted,_=fusion_inputs(NS(case_id='case',chief_target_assessments=[older,newer]))
    assert len(accepted)==1 and accepted[0]['assessment_id']==newer['assessment_id']
    assert accepted[0]['targets'][0]['patch_results'][0]['relation']=='conflict'


def test_exact_dedup_does_not_depend_on_role_flags():
    from agentflow.stage5.test_normalization_indexed_equivalence import row
    from adenoma_agent.agentflow.stages.stage5_evidence.normalization import EvidenceNormalizer
    older=replace(row('a'),patch_id='same',metadata=dict(evidence_group='subtype_evidence',hypothesis_id='H_TA'))
    newer=replace(older,evidence_id='latest',metadata=dict(evidence_group='dysplasia_evidence',hypothesis_id='H_TA'))
    assert [r.evidence_id for r in EvidenceNormalizer().normalize([older,newer]).records]==['latest']


def test_public_fusion_validators_keep_case_identity():
    from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import validate_output,validate_score_output
    value=output();value['case_id']='foreign'
    with pytest.raises(L1ValidationError):validate_output(value,dict(case_id='case'))
    value['class_scores']=value.pop('probabilities')
    with pytest.raises(L1ValidationError):validate_score_output(value,dict(case_id='case'))


def test_citation_metadata_cannot_veto_source_bound_assessment(tmp_path):
    from agentflow.stage4.test_independent_classified import fixtures
    from adenoma_agent.agentflow.stages.stage5_evidence.independent_assessment import bind,task_spec,fusion_inputs
    task,ps,patches,value=fixtures(tmp_path,1)
    row=value['targets'][0]['patch_results'][0]
    row['citations']=[dict(patch_id='unverified_reference',description_id='arbitrary_reference',quote='Paraphrase',start='opaque')]
    bound=bind(value,task_spec(task,ps),ps,patches,{})
    accepted,_=fusion_inputs(bound)
    assert accepted[0]['targets'][0]['patch_results'][0]['citations']==row['citations']
    row['observation_id']='foreign_observation'
    with pytest.raises(L1ValidationError):bind(value,task_spec(task,ps),ps,patches,{})
