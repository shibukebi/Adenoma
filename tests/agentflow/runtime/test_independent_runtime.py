import json
import pytest
from pathlib import Path
from types import SimpleNamespace as NS
from adenoma_agent.agentflow.contracts.independent import MODE,CLASSIFICATION_VERSION,ASSESSMENT_VERSION
from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
from adenoma_agent.agentflow.stages.stage2_planning import PlanningAgent
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import PathoReasonerR1ReviewerBackend
from adenoma_agent.agentflow.stages.stage5_evidence.deepseek import DeepSeekStage5Diagnosis
from agentflow.fixtures import RasterFixtureCropper,install_mock_focal_retrieval,_available_seed,_manifest_row,_write_jsonl
from test_agentflow_v2_llm_planning import ScriptedPlanningBackend,valid_plan


@pytest.mark.parametrize('validation_mode,empty_aux',[('strict',False),('research',False),('research',True)])
@pytest.mark.parametrize('evidence_mode',['support','not_observed','failure'])
def test_main_runtime_independent_classification_chief_final_order(tmp_path,evidence_mode,validation_mode,empty_aux):
    calls=[]
    class Observer(PathoReasonerR1ReviewerBackend):
        synthetic_stub=True
        def invoke_independent(self,images,directory):
            result=[]
            for i,image in enumerate(images):
                calls.append('single_image');path=directory/('raw%d.txt'%i);path.write_text('Expanded glands are visible locally.')
                result.append(dict(raw_path=str(path),image_sha256=image['image_sha256'],sample_image_count=1,generate_calls=1,provenance=dict(fixture=True)))
            return result
    class Backend:
        model='synthetic_fixture'
        def generate(self,messages,*args):
            p=json.loads(messages[1]['content'])
            if p['schema_version']==CLASSIFICATION_VERSION:
                calls.append('classification');assert 'task' not in p and 'MIL' not in json.dumps(p)
                text=p['formal_text'];out=dict(schema_version=CLASSIFICATION_VERSION,fragments=[dict(quote=text,start=0,end=len(text),category='custom_morphology' if empty_aux else 'morphology_observation',reason='Fixture observation')])
            elif p['schema_version']==ASSESSMENT_VERSION:
                calls.append('target_chief');assert 'mil_probabilities' not in p
                if evidence_mode=='failure':raise RuntimeError('Synthetic Chief failure')
                targets=[]
                for target in p['task']['targets']:
                    rows=[]
                    for patch in p['patches']:
                        f=patch['fragments'][0];cite={k:f[k] for k in ('description_id','patch_id','fragment_id','quote','start','end')}
                        rows.append(dict(patch_id=patch['patch_id'],relation='support',reason=None,matched_aspects=['expanded gland architecture'],opposed_aspects=[],citations=[cite],evaluability_basis=[],
                            scope='local_patch',missing_conditions=[],explanation='Local support',warnings=['Harmless formatting'],requires_review=True))
                    targets.append(dict(target_id=target['target_id'],relation='support',reason=None,matched_aspects=['expanded gland architecture'],opposed_aspects=[],patch_results=rows,supporting_patch_ids=[r['patch_id'] for r in rows],opposing_patch_ids=[],cross_patch_disagreement=False,
                        missing_conditions=[],explanation='Local support only',limitations=[],warnings=['Advisory'],requires_review=True))
                if evidence_mode=='not_observed':
                    for target in targets:
                        target.update(relation='not_observed',reason='not_mentioned',matched_aspects=[],supporting_patch_ids=[])
                        for row in target['patch_results']:row.update(relation='not_observed',reason='not_mentioned',matched_aspects=[],citations=[])
                out=dict(schema_version=ASSESSMENT_VERSION,targets=targets)
            else:
                calls.append('final_fusion');assert p['target_assessments']
                out=dict(schema_version='stage5_probability_fusion_v1',probabilities=p['mil_probabilities'],rationale='Synthetic connectivity',
                    claims=[dict(statement='Localized source-bound morphology',target_assessment_ids=[p['target_assessments'][0]['assessment_id']],observation_scope='local_selected_views')],limitations=['Not image accuracy validation'])
            return NS(answer=lambda:json.dumps(out),finish_reason='stop')
    plan=valid_plan()
    for c in plan['morphology_clues']:
        r=c['observation_requirements'];r.pop('recommended_magnification');r.update(magnification=5,missing_conditions=[])
    if empty_aux:
        plan['planning_summary'].pop('leading_hypothesis',None)
        plan['differential_pairs']=[]
        # These auxiliary fields can be omitted. Keep Stage 3 anatomy and
        # missing_conditions supplied because Stage 2 no longer fills them.
    runtime=AgentFlowV2Orchestrator(validation_mode=validation_mode,stage2_planner=PlanningAgent(ScriptedPlanningBackend([plan]),magnification_contract='single_value_v2'),
        reviewer_backend=Observer('unused','scripts/agentflow_patho_single_runner.py',observation_mode=MODE),
        cropper=RasterFixtureCropper(),stage5_mode='direct',output_policy='single_pass_global_argmax_v1',stage5_diagnosis=DeepSeekStage5Diagnosis(Backend(),mode='probability_fusion'),
        morphology_max_actions=1,dysplasia_max_actions=0,max_planning_rounds=1,
        task_registry={'dysplasia_screening':{'enabled':False,'mandatory':True,'independent_of_top3':True,'execution_stage':'stage_3','requires_vlm_observation':True}})
    install_mock_focal_retrieval(runtime)
    auxiliary={}
    if empty_aux:
        aux=tmp_path/'empty_mucosa';aux.mkdir()
        (aux/'manifest.json').write_text(json.dumps(dict(slides=[dict(slide_id='case_001')])))
        (aux/'five_x_patch_manifest.jsonl').write_text('')
        auxiliary['mucosa_artifact_ref']=aux
    result=runtime.run('case_001',_write_jsonl(tmp_path/'manifest.jsonl',[_manifest_row()]),dsmil_result=_available_seed(),output_dir=tmp_path/'run',**auxiliary)
    expected=['single_image','classification','target_chief']
    expected+=['final_fusion'] if evidence_mode!='failure' else []
    assert calls==expected
    assert result.chief_decision.research_prediction['status']=='available'
    assert result.chief_decision.research_prediction['termination_status']=='single_pass_completed'
    if evidence_mode=='failure':assert result.neutral_workflow['chief_assessed_group_count']==0
    assert result.neutral_workflow['image_observation_call_count']==1 and result.neutral_workflow['classification_call_count']==1
    assert bool(result.neutral_workflow['fusion_input_assessment_ids'])==(evidence_mode!='failure')
    assert result.chief_decision.validated_decision['status']!='available'
    runtime.validation_contract['policy']='incompatible_contract'
    with pytest.raises(ValueError,match='contract|policy'):
        runtime.run('case_001',tmp_path/'manifest.jsonl',dsmil_result=_available_seed(),output_dir=tmp_path/'run')
    assert calls==expected


import pytest
@pytest.mark.parametrize('config_name',['runtime_v2.yaml','runtime_v2_probability_fusion.yaml','runtime_v2_unified_dysplasia.yaml'])
def test_three_default_configs_assemble_independent_scalar_pipeline(config_name,monkeypatch):
    from adenoma_agent.agentflow.runtime import factory
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm import pathreasoner
    monkeypatch.setattr(pathreasoner,'validate_assets',lambda *args:dict(backend='pathoreasoner_r1'))
    monkeypatch.setattr(factory,'WSIROICropperV2',lambda **kwargs:NS(close=lambda:None))
    config=factory.read_runtime_config('configs/agentflow/'+config_name)
    runtime,cropper=factory.build_runtime(config,case_id='case',wsi_path='not_read_by_fixture.svs',validation_mode='research')
    assert runtime.reviewer_backend.observation_mode==MODE
    assert runtime.reviewer_backend.runner_script.endswith('agentflow_pathreasoner_single_runner.py')
    assert runtime.reviewer_backend.model_identity['backend']=='pathoreasoner_r1'
    assert runtime.reviewer_backend.adapter_path.endswith('PathReasoner-R1')
    assert runtime.reviewer_backend.model_id.endswith('Qwen2.5-VL-7B-Instruct')
    assert runtime.stage2_planner.magnification_contract=='single_value_v2'
    assert runtime.stage5.fragment_classifier is not None
    assert runtime.stage5_diagnosis.mode=='score_fusion'
