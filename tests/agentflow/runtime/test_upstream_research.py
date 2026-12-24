import copy
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from PIL import Image
from adenoma_agent.agentflow.contracts.validation import L1ValidationError


def test_plan_is_not_completed_or_repaired():
    from agentflow.stage2.test_planning_boundary import planning_input
    from adenoma_agent.agentflow.stages.stage2_planning.validation import validate_morphology_plan
    data=planning_input()
    plan=dict(morphology_clues=[dict(retrieval_description='Visible glands',supports_if_present=['H1','foreign'],opposes_if_present=['H1','H2'])])
    result=validate_morphology_plan(plan,data,validation_mode='research')
    assert result['valid'],result
    assert 'differential_pairs' not in plan and 'planning_summary' not in plan
    assert plan['morphology_clues'][0]['supports_if_present']==['H1','foreign']
    assert plan['morphology_clues'][0]['opposes_if_present']==['H1','H2']
    assert not result['validation_performed']


def test_unknown_category_is_kept(tmp_path):
    from agentflow.stage4.test_independent_classified import fixtures
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.fragment_classification import bind_classification
    _,_,patches,_=fixtures(tmp_path,1)
    c=bind_classification(dict(fragments=[dict(quote='Useful paraphrase',category='new_category',start='ignored')]),patches[0]['description'],{})
    assert c['fragments'][0]['category']=='other' and c['fragments'][0]['original_category']=='new_category'
    assert c['validation_warnings']


def test_research_pool_restores_multiscale_with_mucosa_only_qc(tmp_path):
    from test_agentflow_mucosa_adapter import MucosaAdapterTest
    from adenoma_agent.agentflow.stages.stage3_retrieval.mucosa import MucosaAwareCandidatePoolBuilder
    root=MucosaAdapterTest().bundle(tmp_path)
    builder=MucosaAwareCandidatePoolBuilder();builder.single_image=True;builder.validation_mode='research'
    pool=builder.build(wsi_id='slide_1',artifact_ref=root)
    assert len(pool.candidates)==7
    assert {r.scale for r in pool.candidates}=={2.5,5,10,20}
    assert all(not r.metadata.get('single_image') for r in pool.candidates)
    assert all(r.metadata['roi_qc_status']=='pass' for r in pool.candidates if r.scale!=2.5)
    assert next(r for r in pool.candidates if r.scale==2.5).metadata['roi_qc_status']=='fail'
    assert all(r.metadata['roi_tissue_fraction'] is None for r in pool.candidates)
    with pytest.raises(L1ValidationError):builder.build(wsi_id='foreign',artifact_ref=root)


def test_domain_aux_fields_can_be_absent_without_zero_measurement():
    from adenoma_agent.agentflow.contracts.domain import EvidenceRecord
    record=EvidenceRecord('e','case','reviewer_evidence','f','measurement',1,'fixture','1',validation_mode='research')
    assert record.value is None
    assert EvidenceRecord.from_dict(record.to_dict()).value is None
    with pytest.raises(ValueError):EvidenceRecord('e','','reviewer_evidence','f','measurement',1,'fixture','1',validation_mode='research')


def test_empty_auxiliary_measurement_does_not_become_zero_ratio():
    from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.hierarchical import validate_measurement
    data=dict(predictions=[])
    validate_measurement(data,validation_mode='research')
    assert data['measurement_status']=='no_valid_measurement'
    assert 'proportions_all_classified' not in data


def test_empty_mucosa_pool_is_audited(tmp_path):
    import json
    from adenoma_agent.agentflow.stages.stage3_retrieval.mucosa import MucosaAwareCandidatePoolBuilder
    (tmp_path/'manifest.json').write_text(json.dumps(dict(slides=[dict(slide_id='case')])))
    (tmp_path/'five_x_patch_manifest.jsonl').write_text('')
    builder=MucosaAwareCandidatePoolBuilder();builder.single_image=True
    pool=builder.build(wsi_id='case',artifact_ref=tmp_path)
    assert not pool.candidates and pool.generation_config['auxiliary_skipped']
    with pytest.raises(L1ValidationError):builder.build(wsi_id='foreign',artifact_ref=tmp_path)


def test_nullable_auxiliary_plan_fields_are_preserved():
    from agentflow.stage2.test_planning_boundary import planning_input
    from adenoma_agent.agentflow.stages.stage2_planning.validation import validate_morphology_plan
    plan=dict(clues=[dict(retrieval_description='Glands',priority='unknown',discriminates=None,observation_requirements=dict(required_anatomical_context=None,local_roi_assessability=None,missing_conditions=None))])
    result=validate_morphology_plan(plan,planning_input(),validation_mode='research',magnification_contract='single_value_v2')
    assert result['valid'],result
    assert plan['clues'][0]['observation_requirements']['missing_conditions'] is None
    assert 'morphology_clues' not in plan


def test_auxiliary_spec_combinations_are_not_rejected_in_research():
    from adenoma_agent.agentflow.stages.stage3_retrieval.assessment_planner.planner import ClueAssessmentSpec
    spec=ClueAssessmentSpec.from_dict(dict(clue_id='C1',assessment_type='COMPOSITIONAL_RATIO'),validation_mode='research')
    assert spec.minimum_regions==1 and spec.ratio_definition is None


def test_partial_auxiliary_keeps_reported_labels_without_confidence():
    from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.hierarchical import validate_measurement
    data=dict(predictions=[dict(patch_id='p',architecture_label='tubular')])
    validate_measurement(data,validation_mode='research')
    assert data['counts']['tubular']==1 and data['coverage']['classified_patch_count']==1
    assert 'p_serrated' not in data['predictions'][0]


def test_mucosa_qc_threshold_and_full_roi_denominator():
    import numpy as np
    from adenoma_agent.agentflow.stages.stage3_retrieval.mucosa import MucosaExtractorAdapter
    adapter=MucosaExtractorAdapter()
    mask=np.zeros((10,10),dtype=np.uint8);mask[:,:3]=1
    adapter.load_mucosa_mask=lambda result:mask
    result=NS(mask_coordinate_metadata=dict(level0_window=[0,0,10,10],mask_downsample=1))
    for role in ['overview','source','parent','child']:
        qc=adapter.mask_qc(result,[0,0,10,10],role=role,mucosa_only=True)
        assert qc['mucosa_fraction']==.30 and qc['status']=='pass'
        assert qc['tissue_fraction'] is None and qc['background_fraction'] is None
    mask[:,2]=0
    assert adapter.mask_qc(result,[0,0,10,10],mucosa_only=True)['status']=='fail'
    mask[:]=1
    qc=adapter.mask_qc(result,[8,0,18,10],mucosa_only=True)
    assert qc['mucosa_fraction']==.20 and qc['status']=='fail'


def test_research_source_and_children_use_local_mucosa(tmp_path):
    import json,numpy as np
    from test_agentflow_mucosa_adapter import MucosaAdapterTest
    from adenoma_agent.agentflow.stages.stage3_retrieval.mucosa import MucosaAwareCandidatePoolBuilder
    root=MucosaAdapterTest().bundle(tmp_path);maps=root/'slides/slide_1/maps.npz'
    mask=np.zeros((64,64),dtype=np.uint8);mask[:,:26]=1
    # Zero tissue coverage must not block research mucosa QC.
    np.savez_compressed(maps,mucosa_candidate_mask=mask,valid_mask=np.zeros_like(mask))
    builder=MucosaAwareCandidatePoolBuilder();builder.validation_mode='research'
    pool=builder.build(wsi_id='slide_1',artifact_ref=root)
    children=[r for r in pool.candidates if r.scale==20]
    assert sum(r.metadata['roi_qc_status']=='pass' for r in children)==2
    assert sum(r.metadata['roi_qc_status']=='fail' for r in children)==2
    overview=next(r for r in pool.candidates if r.scale==2.5)
    assert overview.metadata['roi_qc_status']=='fail'
    from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.conch import build_conch_patch_rows
    class Preparer:
        def prepare(self,roi):return NS(image_path='fixture.png',image_sha256='h',metadata={})
    assert len(build_conch_patch_rows(pool.candidates,Preparer()))==1
    from dataclasses import replace
    failed_source=[replace(r,metadata=dict(r.metadata,roi_qc_status='fail')) for r in pool.candidates]
    assert not build_conch_patch_rows(failed_source,Preparer())
    # Low source coverage prevents creation of the entire family.
    path=root/'five_x_patch_manifest.jsonl';row=json.loads(path.read_text());row['mucosa_coverage']=.29;path.write_text(json.dumps(row)+'\n')
    pool=builder.build(wsi_id='slide_1',artifact_ref=root)
    assert not pool.candidates and pool.excluded[0]['reason']=='below_min_mucosa_coverage'


def test_research_image_preparation_preserves_mask_failure(tmp_path):
    from dataclasses import replace
    from test_agentflow_v2_roi import _manifest_row
    from adenoma_agent.agentflow.stages.stage3_retrieval.candidates import ManifestROICandidateBuilder
    from adenoma_agent.agentflow.stages.stage3_retrieval.service import PatchRetrievalStage
    roi=ManifestROICandidateBuilder().build([_manifest_row()])[0]
    image=tmp_path/'white.png';Image.new('RGB',(32,32),'white').save(image)
    stage=PatchRetrievalStage.__new__(PatchRetrievalStage)
    stage.validation_mode='research';stage.validation_warnings=[]
    stage.preparer=NS(prepare=lambda r:replace(r,image_path=str(image)))
    failed=replace(roi,metadata=dict(roi.metadata,roi_qc_status='fail',roi_mucosa_fraction=.29))
    passed=replace(roi,roi_id='passed',metadata=dict(roi.metadata,roi_qc_status='pass',roi_mucosa_fraction=.30))
    result=stage._augment_image_qc([failed,passed])
    assert [r.metadata['roi_qc_status'] for r in result]==['fail','pass']
