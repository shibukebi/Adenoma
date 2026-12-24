"""Formal Stage2 -> CONCH -> physical ROI/context -> MCQ -> Chief -> fusion, offline."""
import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from PIL import Image,ImageDraw
from agentflow.fixtures import stage_case
from test_agentflow_v2_llm_planning import valid_plan,ScriptedPlanningBackend
from adenoma_agent.agentflow.stages.stage2_planning.service import PlanningAgent
from adenoma_agent.agentflow.stages.stage2_planning.context import build_planning_input
from adenoma_agent.agentflow.stages.stage2_planning.transport import RawPlanningCompletion
from adenoma_agent.agentflow.contracts.domain import ROICandidate
from adenoma_agent.agentflow.stages.stage3_retrieval.cropper import WSIROICropperV2
from adenoma_agent.agentflow.stages.stage3_retrieval.service import PatchRetrievalStage
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.service import MorphologyDescriptionStage
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.mcq import samples_for_task
from adenoma_agent.agentflow.stages.stage5_evidence.independent_assessment import IndependentTargetAssessor
from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import build_payload,fuse,DSMIL_CLASS_LABELS
from adenoma_agent.agentflow.contracts.observation_context import configure_backend

MODE='independent_patch_classified_chief_v1'
ROOT=Path(__file__).resolve().parents[3]
SETTINGS=dict(mode=MODE,response_format='mcq_roi_context_v1',prompt='projects/agentflow/prompts/roi_context_mcq_v1.md',
 context_magnification=5,context_pixels=256,seed=42,observation_context=dict(specimen_site='colorectal',downstream_task='colorectal_polyp_subtype_assessment',source=dict(kind='explicit_configuration',reference='fixture'),visible_fields=['specimen_site']))

def artifact_directory():
    import os
    from contextlib import nullcontext
    configured=os.environ.get('AGENTFLOW_OFFLINE_ARTIFACT_DIR')
    if configured:
        root=Path(configured)
        root.mkdir(parents=True,exist_ok=False)
        return nullcontext(str(root))
    return tempfile.TemporaryDirectory()

class Chief:
    def __init__(self):self.payloads=[]
    def generate(self,messages,request_id,artifact_dir,generation_config):
        payload=json.loads(messages[1]['content']);self.payloads.append(payload)
        targets=[dict(target_id=t['target_id'],relation='support',patch_results=[dict(patch_id=p['patch_id'],relation='support',selected_option_id='FORGED') for p in payload['patches']]) for t in payload['task']['targets']]
        text=json.dumps(dict(schema_version='independent_chief_target_relations_v2',targets=targets))
        return RawPlanningCompletion(text,finish_reason='stop',model_id='MOCK_ONLY')

class VLM:
    observation_mode=MODE
    def __init__(self):self.mcq_settings=SETTINGS;self.system_prompt=(ROOT/SETTINGS['prompt']).read_text();self.received=[]
    def invoke_mcq(self,samples,directory,seed):
        results=[]
        for i,s in enumerate(samples):
            self.received.append(s)
            assert len(s['images'])==2
            assert [im['role'] for im in s['images']]==['original_roi','background_context']
            for im in s['images']:
                with Image.open(im['image_path']) as image:assert image.size==(256,256)
            path=directory/('raw_%d.json'%i)
            path.write_text(json.dumps(dict(landmarks_evaluable='partial',fit_status='single_match',selected_choice_id='A',candidate_choice_ids=[],visible_findings='Local glandular morphology in fixture',limitations=[])))
            results.append(dict(raw_path=str(path),generate_calls=1,provenance=dict(fixture=True)))
        return results

class FormalMCQTest(unittest.TestCase):
    def test_whole_component_flow_and_context_boundary_padding(self):
        with artifact_directory() as d:
            root=Path(d)
            from dataclasses import replace
            from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
            from adenoma_agent.agentflow.storage.ledger import EvidenceLedger
            from agentflow.test_direct_11class import direct_fixture
            legacy=AgentFlowV2Orchestrator()
            initialized=legacy.stage1.initialize('case',direct_fixture())
            self.assertEqual(initialized.status,'initialized',initialized.failure_reason)
            ledger=EvidenceLedger('case')
            state=replace(initialized.state,ledger_snapshot_id=ledger.snapshot().snapshot_id)
            self.assertEqual(state.candidate_hypothesis_ids,('H_TAD','H_TA','H_TVAD'))
            self.assertEqual(len(state.hypotheses),11)
            self.assertIsNone(state.dysplasia_assessment)
            (root/'stage1_input.json').write_text(json.dumps(direct_fixture().to_dict(),indent=2))
            data=build_planning_input(state,ledger.snapshot());plan=valid_plan(data);plan['morphology_clues']=plan['morphology_clues'][:3]
            plan['differential_pairs']=plan['differential_pairs'][:2]
            for clue in plan['morphology_clues']:clue['discriminates']=['H1_H2','H1_H3']
            plan['morphology_clues'][0].update(feature_name='High-grade epithelial cytological atypia',retrieval_description='marked nuclear pleomorphism polarity loss',morphological_definition='Marked nuclear pleomorphism with loss of polarity')
            options=[dict(option_id='OPT_H1',category='target_h1',visual_text='Narrow straight crypt bases',supports=['H1'],opposes=[]),dict(option_id='OPT_H2',category='target_h2',visual_text='Laterally expanded crypt bases',supports=['H2'],opposes=['H1']),dict(option_id='OPT_UNASSESSABLE',category='unassessable',visual_text='Crypt bases are obscured',supports=[],opposes=[])]
            for c in plan['morphology_clues']:
                c.update(evaluation_scope='partial',visual_options=options,absence_significance='focal_ancillary')
                c['observation_requirements'].pop('recommended_magnification');c['observation_requirements'].update(magnification=20,missing_conditions=[])
            plan['clue_assessment_specs']=[dict(clue_id=c['clue_id'],assessment_type='FOCAL_PRESENCE',assessment_question='Observe local morphology',aggregation_policy='any_adequate_positive',minimum_regions=2,representative_sampling=False,target_components=['target_'+c['clue_id']],ratio_definition=None) for c in plan['morphology_clues']]
            result=PlanningAgent(ScriptedPlanningBackend([plan]),prompt_path=ROOT/'projects/agentflow/prompts/differential_diagnosis_planner_direct_11class.md',magnification_contract='single_value_v2',morphology_clue_count=3).plan(data,case_id=state.case_id,output_dir=root)
            image=root/'slide.png';raster=Image.new('RGB',(2048,2048),(170,90,150));ImageDraw.Draw(raster).rectangle((512,0,1024,512),fill=(120,60,180));raster.save(image)
            cropper=WSIROICropperV2(image,state.case_id,mpp=(.25,.25),base_magnification=40)
            candidates=tuple(ROICandidate('r%d'%i,'slide',(i*512,0,i*512+512,512),20,'field',(),('MorphologyReviewer',),.9,.5,.1,
                source_patch_ids=('p%d'%i,),mpp=.5,metadata=dict(roi_qc_status='pass',lesion_id='L')) for i in range(2))
            ranker=NS(model_version='MOCK_ONLY',rank_focal_presence=lambda rows,**kw:[dict(roi_id=r['roi_id'],conch_similarity=.8-i*.1) for i,r in enumerate(rows)])
            stage3=PatchRetrievalStage(legacy.registry,cropper,root,conch_client=ranker,observation_mode=MODE)
            stage3.mcq_settings=SETTINGS;stage3.validation_mode='research'
            selected=stage3.select_plan(result,state=state,snapshot=ledger.snapshot(),candidates=candidates,ranked=(),round_index=0,max_actions=8,availability={})
            retrieval=stage3.run(selected,case_id=state.case_id,round_id=0,candidates=candidates)
            self.assertEqual(len(retrieval.tasks),3)
            for t in retrieval.tasks:
                self.assertEqual(len(t.group_context_views),2)
                self.assertTrue(any(t.group_context_views[0][1].metadata['padding_level0']))
                self.assertEqual(t.group_context_views[0][1].metadata['centre_error_level0'],[0.0,0.0])
            backend=VLM();stage4=MorphologyDescriptionStage(backend,legacy.registry,None,root)
            descriptions=stage4.run(retrieval)
            self.assertEqual(len(backend.received),6)
            chief=Chief();legacy.stage5.output_dir=root;legacy.stage5.target_assessor=IndependentTargetAssessor(chief)
            legacy.stage5.fragment_classifier=NS(classify=lambda *args: self.fail('MCQ JSON must not go through fragment classification'))
            updated=legacy.stage5.run(descriptions,state=state,ledger=ledger)
            self.assertEqual(len(chief.payloads),3)
            for p in chief.payloads:
                self.assertTrue(p['patches'][0]['mcq_observation'])
                self.assertNotIn('supports',json.dumps(p['patches'][0]['mcq_observation']))
            prior=dict(direct_fixture().dsmil_prediction)
            payload=build_payload(state.case_id,updated.state,updated.snapshot,prior)
            self.assertEqual(len(payload['target_assessments']),3)
            for assessment in payload['target_assessments']:
                row=assessment['targets'][0]['patch_results'][0]
                self.assertNotEqual(row['selected_option_id'],'FORGED')
                self.assertTrue(row['selected_option_detail']['visual_text'])
                self.assertEqual(row['context_image']['magnification'],5)
            sent=[]
            def generate(messages,*args):
                sent.append(json.loads(messages[1]['content']))
                return NS(answer=lambda:json.dumps(dict(class_scores=prior,rationale='fixture',claims=[],limitations=[])),finish_reason='stop')
            fused=fuse(NS(backend=NS(generate=generate),max_new_tokens=100),case_id=state.case_id,state=updated.state,snapshot=updated.snapshot,output_dir=root,mil_probabilities=prior,score_mode=True)
            self.assertEqual(fused['status'],'available');self.assertTrue(sent[0]['target_assessments'][0]['targets'][0]['patch_results'][0]['selected_option_detail'])
            from adenoma_agent.agentflow.stages.stage5_evidence.global_argmax import prediction
            final=prediction(fused,prior,source_snapshot=updated.snapshot.snapshot_id,candidates=state.candidate_hypothesis_ids)
            self.assertEqual(final['hypothesis_id'],'H_TAD')
            self.assertEqual(len(final['probabilities']),11)
            self.assertAlmostEqual(sum(final['probabilities'].values()),1)
            self.assertTrue(all(abs(fused['probabilities'][k]-prior[k])<1e-12 for k in prior))
            self.assertEqual(len(legacy.planner.knowledge_base.hypotheses),11)
            (root/'offline_validation.json').write_text(json.dumps(dict(
                status='passed',validation_kind='offline_synthetic_visual_end_to_end',
                real_model_calls=0,checkpoint_validation=False,gpu_service_used=False,
                stage1_top3=list(state.candidate_hypothesis_ids),state_class_count=len(state.hypotheses),
                dynamic_clues=len(result.parsed_plan['morphology_clues']),physical_image_pairs=len(backend.received),
                independent_target_calls=len(chief.payloads),final_fusion_calls=len(sent),
                final_prediction=final,source='synthetic raster and scripted model responses',
                checks=['ROI/context geometry and padding','blind MCQ request','raw observation parsing',
                'forged option ID replaced with trusted binding','target provenance','complete eleven classes',
                'single score normalization','global argmax','no independent Dysplasia task']),indent=2))
            cropper.close()

    def test_default_configs_enable_mcq_without_new_semantic_gates(self):
        from adenoma_agent.agentflow.runtime.factory import read_runtime_config
        for name in ('runtime_v2.yaml','runtime_v2_probability_fusion.yaml','runtime_v2_unified_dysplasia.yaml','runtime_fixed_test_fold0_B_v1.yaml'):
            cfg=read_runtime_config('configs/agentflow/'+name)['stage4_observation']
            self.assertEqual(cfg['response_format'],'mcq_roi_context_v1');self.assertEqual(cfg['context_pixels'],256)
            self.assertEqual(cfg['max_images_per_sample'],2)

    def test_real_backend_request_shape_and_no_new_answer_validator(self):
        from dataclasses import replace
        from adenoma_agent.agentflow.contracts.stages import ObservationTask
        from adenoma_agent.agentflow.contracts.domain import ReviewerAction
        from adenoma_agent.agentflow.stages.stage3_retrieval.cropper import ROIPreparer
        from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import PathoReasonerR1ReviewerBackend
        from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm import reviewer as module
        from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.mcq import describe_task
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);path=root/'slide.png';Image.new('RGB',(2048,2048),(150,70,130)).save(path)
            cropper=WSIROICropperV2(path,'case',mpp=(.25,.25),base_magnification=40)
            roi=ROICandidate('roi','slide',(768,768,1280,1280),20,'field',(),('MorphologyReviewer',),.9,.5,.1,mpp=.5,metadata={'lesion_id':'L'})
            roi=ROIPreparer(cropper,root).prepare(roi);context=cropper.crop_context(roi,root)
            task=ObservationTask('task','case',0,'llm_plan','plan','snapshot',ReviewerAction('a','q','MorphologyReviewer','free_morphology_observation','roi',20,('target',),'goal',0,{}),roi,
                selected_patches=(roi,),group_context_views=(('roi_context',context),),provenance=dict(stage2_morphological_definition='Inspect crypt bases for H1 versus SSL',visual_options=[dict(option_id='OPT_H3',category='target_h3',visual_text='Straight narrow crypt bases',supports=['H3'],opposes=['H1'])]))
            backend=PathoReasonerR1ReviewerBackend('python',str(ROOT/'scripts/agentflow_pathreasoner_single_runner.py'),model_id='fixture',model_version='fixture',observation_mode=MODE)
            configure_backend(backend,SETTINGS,ROOT)
            def command(args,**kwargs):
                directory=Path(args[args.index('--output')+1]);payload=json.loads(Path(args[args.index('--input')+1]).read_text());returned=[]
                self.assertEqual(payload['seed'],42)
                for i,sample in enumerate(payload['samples']):
                    self.assertEqual(set(sample),{'job_id','images','system_prompt','user_text'})
                    self.assertEqual(len(sample['images']),2)
                    self.assertNotIn('OPT_H3',json.dumps(payload))
                    self.assertNotIn('H1',json.dumps(payload))
                    self.assertNotIn('SSL',json.dumps(payload))
                    sample_dir=directory/('fake_%d'%i);sample_dir.mkdir()
                    raw=sample_dir/'model_output.txt';raw.write_text(json.dumps(dict(selected_choice_id='UNKNOWN',candidate_choice_ids=['A'],fit_status='raw_model_judgment',extra_field='preserved')))
                    audit=dict(status='verified',sample_image_count=2,vision_image_count=2,placeholder_count=2,image_grid_thw=[[1,18,18],[1,18,18]],
                        image_sha256=[im['image_sha256'] for im in sample['images']],context_reuse=False,observation_context=payload['observation_context'],
                        user_text=sample['user_text'],system_prompt=sample['system_prompt'],generate_calls=1,runner_sha256='fixture',processor={},rendered_prompt=sample['system_prompt'])
                    ap=sample_dir/'audit.json';ap.write_text(json.dumps(audit));returned.append(dict(raw_path=str(raw),audit_path=str(ap)))
                (directory/'independent_results.json').write_text(json.dumps(returned));return {'stderr':''}
            with patch.object(module,'run_command',command):
                described=describe_task(NS(backend=backend,output_dir=root),task)
            observation=described.neutral_description.to_dict()['samples'][0]['mcq_observation']
            self.assertIsNone(observation['selected_option_id'])
            self.assertEqual(observation['answer']['extra_field'],'preserved')
            self.assertEqual(observation['candidate_option_ids'],['OPT_H3'])
            self.assertEqual(observation['answer']['fit_status'],'raw_model_judgment')
            cropper.close()

    def test_transport_fence_parsing_preserves_unvalidated_answer(self):
        from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.mcq import decode_answer
        raw='```json\n{"selected_choice_id":"UNKNOWN","fit_status":"model_text","extra":17}\n```'
        value,normalization=decode_answer(raw)
        self.assertEqual(value['selected_choice_id'],'UNKNOWN')
        self.assertEqual(value['extra'],17)
        self.assertEqual(normalization,'outer_json_fence_removed')
        self.assertEqual(decode_answer(json.dumps(value))[0],value)

    def test_explicit_scope_routes_without_pair_polarity_gate(self):
        from adenoma_agent.agentflow.stages.stage3_retrieval.assessment_planner import ClueAssessmentPlanner
        source=dict(morphology_clues=[dict(clue_id='C01',evaluation_scope='global')],clue_assessment_specs=[dict(
            clue_id='C01',assessment_type='FOCAL_PRESENCE',assessment_question='Estimate composition',aggregation_policy='any_adequate_positive',minimum_regions=1,
            representative_sampling=False,target_components=['villous_architecture','tubular_architecture'],ratio_definition='villous >=25% supports H1; <25% supports H3')])
        spec=ClueAssessmentPlanner().plan(source)[0]
        self.assertEqual(spec.assessment_type,'COMPOSITIONAL_RATIO')
        self.assertGreaterEqual(spec.minimum_regions,2)
        self.assertIn('>=25%',spec.ratio_definition)
        self.assertEqual(source['clue_assessment_specs'][0]['assessment_type'],'FOCAL_PRESENCE')

    def test_factory_wires_formal_config_to_mcq_stage3_and_resident_runner(self):
        import copy
        from adenoma_agent.agentflow.runtime import factory
        from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import PathoReasonerR1ReviewerBackend
        cfg=copy.deepcopy(factory.read_runtime_config('configs/agentflow/runtime_v2.yaml'))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);image=root/'slide.png';Image.new('RGB',(2048,2048),(150,80,130)).save(image)
            key=root/'fixture_key.txt';key.write_text('fixture')
            cfg['stage4_observation']['fragment_classification']['api_key_file']=str(key)
            def backend(**kwargs):return PathoReasonerR1ReviewerBackend(**{k:v for k,v in kwargs.items() if k!='adapter_path'})
            with patch.object(factory,'LocalPathReasonerReviewerBackend',backend):
                runtime,cropper=factory.build_runtime(cfg,case_id='fixture',wsi_path=image,base_magnification=40,mpp=(.25,.25),planning_backend='http',planning_endpoint='http://fixture/planning',validation_mode='research')
            self.assertEqual(runtime.stage3.mcq_settings['context_pixels'],256)
            self.assertEqual(runtime.stage3.conch_client.hierarchical_endpoint,'http://127.0.0.1:18210')
            self.assertTrue(runtime.roi_builder.single_image)
            self.assertEqual(runtime.stage4.backend.env_overrides['AGENTFLOW_PATHREASONER_URL'],'http://127.0.0.1:18211')
            self.assertEqual(runtime.stage4.backend.cuda_visible_devices,'4')
            cropper.close()
