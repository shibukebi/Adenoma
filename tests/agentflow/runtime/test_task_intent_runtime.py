"""Dynamic HGD clues use the common physical MCQ path, never a mandatory task."""
import copy
from adenoma_agent.agentflow.stages.stage3_retrieval.requests import EvidenceRequestAdapter
from adenoma_agent.agentflow.stages.stage3_retrieval.task_intent import TaskIntentClassifier,SUBTYPE_DIFFERENTIATION
from adenoma_agent.agentflow.stages.stage2_planning.service import PlanningAgent
from test_agentflow_v2_llm_planning import valid_plan,planning_input,ScriptedPlanningBackend


def test_hgd_plan_has_only_common_clue_requests(tmp_path):
    plan=valid_plan()
    plan['morphology_clues']=plan['morphology_clues'][:3]
    plan['morphology_clues'][0].update(feature_name='High-grade epithelial atypia',retrieval_description='marked pleomorphism polarity loss')
    original=copy.deepcopy(plan)
    result=PlanningAgent(ScriptedPlanningBackend([plan]),morphology_clue_count=3).run(planning_input(),case_id='case',output_dir=tmp_path)
    assert result.status=='ready_for_retrieval',result.validation
    requests=EvidenceRequestAdapter().from_stage2(result)
    assert len(requests)==3
    assert all(r.origin=='stage2_clue' for r in requests)
    assert result.parsed_plan==original
    assert all(d.intent==SUBTYPE_DIFFERENTIATION and d.mandatory_task_role=='none' for d in TaskIntentClassifier().classify_plan(result.parsed_plan))


def test_repeated_hgd_plan_keeps_ordinary_identity_and_source_pointer():
    plan=valid_plan();plan['morphology_clues'][0]['feature_name']='High-grade dysplasia assessment'
    first=TaskIntentClassifier().classify_plan(plan);second=TaskIntentClassifier().classify_plan(copy.deepcopy(plan))
    assert first==second
    assert first[0].source_pointer=='/morphology_clues/0'
    assert all(x.pipeline=='Morphology' for x in first)
