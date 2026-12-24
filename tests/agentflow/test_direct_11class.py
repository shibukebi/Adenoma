import pytest
from adenoma_agent.agentflow.stages.stage1_hypothesis.dsmil import (
 DSMIL_CLASS_LABELS, CLASS_TO_HYPOTHESIS, DSMILAdapterResult, DSMILHypothesisSeed,
 direct_11class_probabilities, deterministic_top3, normalized_entropy)
from adenoma_agent.agentflow.stages.stage1_hypothesis.service import HypothesisGenerationStage
from adenoma_agent.agentflow.stages.stage2_planning.context import PLANNING_DIAGNOSES, build_planning_input
from adenoma_agent.agentflow.stages.stage5_evidence.fusion_context import prepare_target_for_final_fusion
from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import normalize_scores
from adenoma_agent.agentflow.contracts.evidence_groups import evidence_group, SUBTYPE_EVIDENCE


def direct_fixture():
 p=dict.fromkeys(DSMIL_CLASS_LABELS,0.)
 p.update(TAD=.35, TVAD=.20, **{'Tubular adenoma':.28,'Tubulovillous adenoma':.08,'HP':.09})
 mapped=direct_11class_probabilities(p)
 seeds=tuple(DSMILHypothesisSeed('s'+str(i),'UNI-DSMIL','offline',h,v,i,'fixture','uncalibrated')
             for i,(h,v) in enumerate(deterministic_top3(mapped),1))
 return DSMILAdapterResult('case','available',p,mapped,seeds,normalized_entropy(mapped),
                          {'model_version':'offline'},{'source':'synthetic'},'uncalibrated')


def test_direct_top3_and_state():
 result=direct_fixture()
 assert [s.hypothesis_id for s in result.seeds]==['H_TAD','H_TA','H_TVAD']
 initialized=HypothesisGenerationStage().run('case',None,dsmil_result=result)
 assert initialized.status=='initialized',initialized.failure_reason
 assert len(initialized.state.hypotheses)==11
 assert initialized.state.candidate_hypothesis_ids==('H_TAD','H_TA','H_TVAD')
 assert 'dysplasia_candidate_scores' not in result.to_dict()
 assert all('dysplasia_candidate_score' not in s.to_dict() for s in result.seeds)
 assert PLANNING_DIAGNOSES['H_TAD']=='Tubular adenoma with high-grade dysplasia'
 assert PLANNING_DIAGNOSES['H_TA']=='Tubular adenoma without high-grade dysplasia'


@pytest.mark.parametrize('base,variant',[('SSL','SSLD'),('TSA','TSAD'),('Tubular adenoma','TAD'),('Tubulovillous adenoma','TVAD')])
def test_variants_compete(base,variant):
 p=dict.fromkeys(DSMIL_CLASS_LABELS,0.);p[base]=.45;p[variant]=.55
 m=direct_11class_probabilities(p)
 assert len(m)==11
 assert [h for h,_ in deterministic_top3(m)][:2]==[CLASS_TO_HYPOTHESIS[variant],CLASS_TO_HYPOTHESIS[base]]


def test_no_keyword_polarity_or_routing():
 for feature in ('high_grade_focus','dysplasia_presence','low_grade_dysplastic_morphology'):
  assert evidence_group({},feature)==SUBTYPE_EVIDENCE
  t=prepare_target_for_final_fusion({'target_id':feature},{'supports_if_present':['H_TA'],'opposes_if_present':['H_HP']},{})
  assert t['supports_if_present']==['H_TA']
  assert t['opposes_if_present']==['H_HP']


def test_full_space_normalization():
 scores=dict.fromkeys(DSMIL_CLASS_LABELS,1.);scores['Inflammatory']=90
 p,a=normalize_scores(scores)
 assert len(p)==11 and sum(p.values())==pytest.approx(1)
 assert max(p,key=p.get)=='Inflammatory'
 assert p['Inflammatory']==pytest.approx(.9)


def test_runtime_no_evidence_original_mil(tmp_path):
 import json
 from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
 from adenoma_agent.agentflow.stages.stage5_evidence.deepseek import DeepSeekStage5Diagnosis
 from agentflow.fixtures import RasterFixtureCropper
 from test_agentflow_v2_runtime import _manifest_row, _write_jsonl
 from types import SimpleNamespace
 chief=DeepSeekStage5Diagnosis(SimpleNamespace(generate=lambda *a:pytest.fail('No evidence must not call model')),mode='score_fusion',evidence_assessment_enabled=False)
 runtime=AgentFlowV2Orchestrator(stage5_mode='direct',stage5_diagnosis=chief,
  output_policy='single_pass_global_argmax_v1',cropper=RasterFixtureCropper(),max_actions=0)
 manifest=_write_jsonl(tmp_path/'manifest.jsonl',[_manifest_row()])
 result=runtime.run('case',manifest,dsmil_result=direct_fixture(),output_dir=tmp_path/'run')
 prediction=result.chief_decision.research_prediction
 assert prediction['status']=='available'
 assert prediction['hypothesis_id']=='H_TAD'
 assert prediction['dataset_prediction']['label']=='TAD'
 assert len(prediction['probabilities'])==11
 assert runtime.last_dysplasia_assessment is None
 assert prediction['probabilities']['H_TAD']==.35


def test_formal_planning_and_hgd_request(tmp_path):
 import json
 from pathlib import Path
 from adenoma_agent.agentflow.stages.stage2_planning.service import DifferentialPlanningStage
 from adenoma_agent.agentflow.stages.stage3_retrieval.requests import EvidenceRequestAdapter
 from adenoma_agent.agentflow.stages.stage3_retrieval.task_intent import TaskIntentClassifier, SUBTYPE_DIFFERENTIATION
 from test_agentflow_v2_llm_planning import ScriptedPlanningBackend
 from adenoma_agent.agentflow.stages.stage2_planning.validation import validate_morphology_plan
 prompt=Path('projects/agentflow/prompts/differential_diagnosis_planner_direct_11class.md')
 text=prompt.read_text();plan=json.loads(text[text.index('\n{')+1:text.rindex('\n}')+2])
 payload={'hypotheses':[{'id':'H1','diagnosis':PLANNING_DIAGNOSES['H_TAD']},{'id':'H2','diagnosis':PLANNING_DIAGNOSES['H_TA']},{'id':'H3','diagnosis':PLANNING_DIAGNOSES['H_TVAD']}], 'observed_evidence':[], 'previous_plans':[], 'unresolved_questions':[]}
 plan['planning_summary'].update(main_differential_challenge='Grade and architecture',planning_rationale='Complementary observable morphology')
 for pair in plan['differential_pairs']:pair['key_diagnostic_difference']='Grade or architectural composition'
 clue=plan['morphology_clues'][1]
 clue.update(feature_name='High-grade epithelial cytological atypia',retrieval_description='marked nuclear pleomorphism polarity loss',morphological_definition='Marked nuclear pleomorphism with loss of nuclear polarity',supports_if_present=['H1'],opposes_if_present=['H2'])
 # This is a synthetic transport fixture, not an expert-authored validated clinical plan.
 backend=ScriptedPlanningBackend([plan])
 result=DifferentialPlanningStage(backend,prompt_path=prompt,magnification_contract='single_value_v2',morphology_clue_count=3).run(payload,case_id='case',output_dir=tmp_path)
 assert result.status=='ready_for_retrieval',result.validation
 assert len(EvidenceRequestAdapter().from_stage2(result))==3
 assert 'dysplasia_assessment' not in result.parsed_plan
 assert all(x.intent==SUBTYPE_DIFFERENTIATION for x in TaskIntentClassifier().classify_plan(result.parsed_plan))
 invalid=dict(result.parsed_plan,dysplasia_assessment={})
 assert not validate_morphology_plan(invalid,payload,magnification_contract='single_value_v2')['validation_performed']
