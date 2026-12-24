"""Production orchestrator smoke test with explicitly synthetic model completions."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
from adenoma_agent.agentflow.contracts.neutral import MODE
from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
from adenoma_agent.agentflow.stages.stage2_planning import DifferentialPlanningStage
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import PathoReasonerR1ReviewerBackend
from adenoma_agent.agentflow.stages.stage5_evidence.deepseek import DeepSeekStage5Diagnosis
from adenoma_agent.agentflow.stages.stage1_hypothesis.dsmil import DSMIL_CLASS_LABELS
from agentflow.stage4.test_neutral_patch_group import output
from agentflow.fixtures import RasterFixtureCropper,install_mock_focal_retrieval,_available_seed,_manifest_row,_write_jsonl
from test_agentflow_v2_llm_planning import ScriptedPlanningBackend


def test_production_orchestrator_consumes_neutral_targets_before_final_fusion(tmp_path):
    calls=[]
    class Observer(PathoReasonerR1ReviewerBackend):
        synthetic_stub=True
        def invoke_group(self,group,directory):
            calls.append('joint_observer')
            raw='\n'.join(r['label']+':\nExpanded gland lumina with orderly nuclei in the local field.' for r in group['images'])
            (directory/'model_output.txt').write_text(raw)
            return raw,dict(model='synthetic_fixture')
    class Chief:
        model='SYNTHETIC_ONLY'
        def generate(self,messages,*args):
            p=json.loads(messages[1]['content'])
            if p['schema_version']=='chief_target_assessment_v1':
                calls.append('target_chief')
                assert 'mil_probabilities' not in p
                v=output(p['group'],p['description'])
                v['targets'][0]['target_id']=p['task']['targets'][0]['target_id']
                # Fixture has exactly one target in its Stage 2 clue.
                assert len(p['task']['targets'])==1
            else:
                calls.append('final_fusion')
                assert p['target_assessments']
                v=dict(schema_version='stage5_probability_fusion_v1',probabilities=p['mil_probabilities'],rationale='Synthetic connectivity test',
                    claims=[dict(statement='Local morphology in synthetic description',target_assessment_ids=[p['target_assessments'][0]['assessment_id']],
                        observation_scope='local_selected_views')],limitations=['Not a medical accuracy test'])
            return NS(answer=lambda:json.dumps(v),finish_reason='stop')
    runtime=AgentFlowV2Orchestrator(stage2_planner=DifferentialPlanningStage(ScriptedPlanningBackend()),
        reviewer_backend=Observer('unused','scripts/agentflow_patho_group_runner.py',observation_mode=MODE),
        cropper=RasterFixtureCropper(),stage5_mode='direct',output_policy='stage5_probability_fusion_v1',
        stage5_diagnosis=DeepSeekStage5Diagnosis(Chief(),mode='probability_fusion'),morphology_max_actions=1,dysplasia_max_actions=0,max_planning_rounds=1,
        task_registry={'dysplasia_screening':{'enabled':False,'mandatory':True,'independent_of_top3':True,'execution_stage':'stage_3','requires_vlm_observation':True}})
    install_mock_focal_retrieval(runtime)
    manifest=_write_jsonl(tmp_path/'manifest.jsonl',[_manifest_row()])
    result=runtime.run('case_001',manifest,dsmil_result=_available_seed(),output_dir=tmp_path/'run')
    assert calls==['joint_observer','target_chief','final_fusion']
    assert result.neutral_workflow['chief_assessed_group_count']==1
    assert result.neutral_workflow['fusion_input_assessment_ids']
    assert result.neutral_workflow['task_count']==1
    assert not list((tmp_path/'run').glob('reviewers/raw/*/*/*/text_structuring'))
    saved=json.loads((tmp_path/'run/run_manifest.json').read_text())
    assert saved['neutral_workflow']==result.neutral_workflow
    assert result.chief_decision.validated_decision['status']!='available'

    # Changing the shared DeepSeek generation policy cannot resume this run.
    import pytest
    del runtime.evidence_engine.policy['deepseek_generation_policy']
    with pytest.raises(ValueError,match='policy|contract'):
        runtime.run('case_001',manifest,dsmil_result=_available_seed(),output_dir=tmp_path/'run')
    assert calls==['joint_observer','target_chief','final_fusion']
