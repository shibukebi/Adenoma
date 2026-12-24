"""Exercise trusted planning semantics through the actual final request builder."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from PIL import Image
from adenoma_agent.agentflow.contracts.domain import ROICandidate
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.independent import make_patch_set, bind_description
from adenoma_agent.agentflow.stages.stage5_evidence.independent_assessment import task_spec, bind, fusion_inputs
from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import build_payload, fuse, DSMIL_CLASS_LABELS
from adenoma_agent.agentflow.stages.stage5_evidence.compositional_ratio import compositional_ratio_to_evidence
from adenoma_agent.agentflow.stages.stage5_evidence.planning_context import absence_significance


class AbsenceSignificanceTest(unittest.TestCase):
    def fixture(self, root, significance=None, relation='conflict'):
        path=root/'patch.png';Image.new('RGB',(16,16),(120,60,80)).save(path)
        roi=ROICandidate('r','slide',(0,0,100,100),20,'local',(),('MorphologyReviewer',),.9,.5,.1,
            image_path=str(path),image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            pixel_dimensions=(16,16),mpp=.5,metadata={'lesion_id':'L'})
        provenance=dict(stage2_morphological_definition='Dilated crypt bases',observation_requirements={'missing_conditions':[]})
        if significance is not None:provenance['absence_significance']=significance
        task=NS(case_id='case',task_id='task',provenance=provenance,assessment_spec={},selected_patches=(roi,),
                primary_roi=roi,context_views=(),group_context_views=(),action=NS(target_features=('crypt_base',)))
        patch_set=make_patch_set(task);image=patch_set['images'][0]
        description=bind_description('Straight narrow crypt bases are visible.',image,{'fixture':True})
        patches=[dict(image=image,description=description,availability='described')]
        spec=task_spec(task,patch_set)
        value=dict(targets=[dict(target_id='crypt_base',relation=relation,absence_significance='forged',
                   patch_results=[dict(patch_id='r',relation=relation)])])
        return task,spec,bind(value,spec,patch_set,patches,{})

    def test_both_values_reach_final_model_request_without_model_echo(self):
        for significance in ('defining','focal_ancillary'):
            for relation in ('support','conflict','not_observed'):
                with self.subTest(significance=significance,relation=relation), tempfile.TemporaryDirectory() as directory:
                    root=Path(directory);task,spec,bound=self.fixture(root,significance,relation)
                    self.assertEqual(spec['targets'][0]['absence_significance'],significance)
                    state=NS(case_id='case',assessment_results=[],chief_target_assessments=[bound])
                    snapshot=NS(case_id='case',records=[])
                    mil={k:1/11 for k in DSMIL_CLASS_LABELS};sent=[]
                    def generate(messages,*args):
                        sent.append(json.loads(messages[1]['content']))
                        return NS(answer=lambda:json.dumps(dict(class_scores=mil,rationale='fixture',claims=[],limitations=[])),finish_reason='stop')
                    result=fuse(NS(backend=NS(generate=generate),max_new_tokens=100),case_id='case',state=state,
                        snapshot=snapshot,output_dir=root,mil_probabilities=mil,score_mode=True)
                    target=sent[0]['target_assessments'][0]['targets'][0]
                    self.assertEqual(target['absence_significance'],significance)
                    self.assertEqual(target['patch_results'][0]['relation'],relation)
                    persisted=json.loads((root/'stage5_probability_fusion/input.json').read_text())
                    self.assertEqual(persisted['target_assessments'][0]['targets'][0]['absence_significance'],significance)
                    self.assertEqual(result['status'],'available')

    def test_missing_legacy_value_is_not_invented_or_copied_from_model(self):
        with tempfile.TemporaryDirectory() as directory:
            task,spec,bound=self.fixture(Path(directory))
            good,_=fusion_inputs(bound)
            self.assertNotIn('absence_significance',spec['targets'][0])
            self.assertEqual(good[0]['targets'][0]['absence_significance'], 'focal_ancillary')
        self.assertEqual(absence_significance(spec={'absence_significance':'defining'}),'defining')
        for a,b in [('invalid',None),('defining','focal_ancillary')]:
            with self.assertRaises(ValueError):absence_significance({'absence_significance':a},{'absence_significance':b})

    def test_option_expansion_and_dysplasia_binding(self):
        from adenoma_agent.agentflow.stages.stage5_evidence.fusion_context import prepare_target_for_final_fusion
        from copy import deepcopy
        entry=dict(target_id='C01',patch_relations=[dict(selected_option_id='OPT_MIXED')])
        clue=dict(visual_options=[dict(option_id='OPT_MIXED', category='intermediate_or_mixed',
            visual_text='Superficial serration with narrow straight bases', supports=['H2'],opposes=['H1'])],
            supports_if_present=['H1'],opposes_if_present=['H2','H3'])
        original=deepcopy(entry)
        result=prepare_target_for_final_fusion(entry,clue,{})
        self.assertEqual(result['patch_relations'][0]['selected_option_detail']['supports'],['H2'])
        self.assertEqual(entry,original)
        self.assertEqual(result['opposes_if_present'],['H2','H3'])
        unknown=prepare_target_for_final_fusion(dict(target_id='C',patch_results=[dict(selected_option_id='UNKNOWN',selected_option_detail={'forged':True})]),clue,{})
        self.assertNotIn('selected_option_detail',unknown['patch_results'][0])
        unselected=prepare_target_for_final_fusion(dict(target_id='C',patch_results=[{}]),clue,{})
        self.assertNotIn('selected_option_detail',unselected['patch_results'][0])
        ratio=prepare_target_for_final_fusion({'target_id':'C'},{},{'assessment_type':'COMPOSITIONAL_RATIO'})
        self.assertEqual((ratio['absence_significance'],ratio['evaluation_scope']),('defining','global'))
        dys=prepare_target_for_final_fusion({'target_id':'dysplasia_presence'},{},{})
        self.assertEqual(dys['supports_if_present'],[])
        self.assertEqual(dys['opposes_if_present'],[])

    def test_option_context_reaches_final_payload_without_leaking_to_relation_request(self):
        from adenoma_agent.agentflow.stages.stage5_evidence.independent_assessment import chief_payload
        with tempfile.TemporaryDirectory() as directory:
            task,_,bound=self.fixture(Path(directory),'defining')
            task.provenance.update(evaluation_scope='partial',supports_if_present=['H1'],opposes_if_present=['H2','H3'],
                visual_options=[dict(option_id='OPT_MIXED',category='intermediate_or_mixed',visual_text='Narrow straight crypt bases',supports=['H2'],opposes=['H1'])],
                hypotheses_mapping={'H1':{'diagnosis':'SSL'},'H2':{'diagnosis':'HP'}})
            raw=bound['assessment'];raw['targets'][0]['patch_results'][0]['selected_option_id']='OPT_MIXED'
            spec=task_spec(task,bound['patch_set'])
            actual=bind(raw,spec,bound['patch_set'],bound['patches'],{})
            upstream=chief_payload(task,bound['patch_set'],bound['patches'])
            self.assertNotIn('fusion_context',upstream['task'])
            payload=build_payload('case',NS(case_id='case',assessment_results=[],chief_target_assessments=[actual]),
                NS(case_id='case',records=[]),{k:1/11 for k in DSMIL_CLASS_LABELS})
            target=payload['target_assessments'][0]['targets'][0]
            self.assertEqual(target['absence_significance'],'defining')
            self.assertEqual(target['opposes_if_present'],['H2','H3'])
            self.assertEqual(target['patch_results'][0]['selected_option_detail']['supports'],['H2'])
            self.assertEqual(target['hypotheses_mapping']['H2']['diagnosis'],'HP')

    def test_shared_ratio_group_preserves_candidate_thresholds(self):
        from adenoma_agent.agentflow.stages.stage3_retrieval.assessment_planner import ClueAssessmentPlanner
        clues=[dict(clue_id='C01'),dict(clue_id='C02')]
        specs=[dict(clue_id=c['clue_id'],assessment_type='COMPOSITIONAL_RATIO',assessment_question='Estimate villous tubular ratio',
            aggregation_policy='representative_region_ratio',minimum_regions=3,representative_sampling=True,
            target_components=['villous_architecture','tubular_architecture'],absence_significance='defining',
            ratio_definition=definition) for c,definition in zip(clues,['villous >=25% supports H1','villous <25% supports H3'])]
        result=ClueAssessmentPlanner().plan(dict(morphology_clues=clues,clue_assessment_specs=specs))
        for spec in result:
            self.assertIn('>=25% supports H1',spec.ratio_definition)
            self.assertIn('<25% supports H3',spec.ratio_definition)

    def test_composition_measurement_reaches_fusion(self):
        measurement=dict(assessment_type='COMPOSITIONAL_RATIO',counts={'villous_architecture':1,'tubular_architecture':3},
                         proportions={'villous_architecture':.25,'tubular_architecture':.75},coverage={'classified_patch_count':4})
        for significance in ('defining','focal_ancillary',None):
            records=compositional_ratio_to_evidence('case',measurement,absence_significance=significance,
                ratio_definition='villous >=25% supports H1; <25% supports H3',hypotheses_mapping={'H1':'Tubulovillous adenoma','H3':'Tubular adenoma'})
            payload=build_payload('case',NS(case_id='case',assessment_results=[],chief_target_assessments=[]),
                                  NS(case_id='case',records=records),{k:1/11 for k in DSMIL_CLASS_LABELS})
            self.assertTrue(payload['evidence'])
            row=payload['evidence'][0]
            self.assertIn('>=25%',row['ratio_definition'])
            self.assertEqual(row['hypotheses_mapping']['H3'],'Tubular adenoma')
            if significance is None:self.assertNotIn('absence_significance',row)
            else:self.assertEqual(row['absence_significance'],significance)
