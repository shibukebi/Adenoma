import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from adenoma_agent.agentflow.contracts.observation_context import configured_context,resolve_context,user_text,configure_backend
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import PathoReasonerR1ReviewerBackend
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.neutral import fingerprint
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.independent import describe_task,bind_description
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.fragment_classification import bind_classification,FragmentClassifier,validate_classification
from adenoma_agent.agentflow.stages.stage5_evidence.independent_assessment import chief_payload,check_citation
from agentflow.stage4.test_independent_classified import independent_task

ROOT=Path(__file__).resolve().parents[3]


def context():
    return configured_context(dict(specimen_site='colorectal',downstream_task='colorectal_polyp_subtype_assessment',source=dict(kind='explicit_configuration',reference='configs/test_crc_dataset.yaml#observation_context')))


def provenance(image,ctx,system='Colorectal specimen, image-grounded descriptions only.'):
    effective=dict(system=system,user=user_text(image['magnification'],ctx),system_sha256=hashlib.sha256(system.encode()).hexdigest())
    return dict(observation_context=ctx,prompt_version='fixture_v2',effective_prompt=effective,prompt_hash=fingerprint(dict(system=system,user=effective['user'],context=ctx)))


def test_explicit_source_and_no_filename_or_label_inference():
    assert resolve_context(None,[('case_metadata',dict(filename='gastric_polyp.png',truth='adenoma',mil=.9))]) is None
    with pytest.raises(ValueError):configured_context(dict(specimen_site='colorectal',downstream_task='colorectal_polyp_subtype_assessment'))
    ctx=context();assert ctx['source']['reference'].startswith('configs/')
    assert resolve_context(ctx,[('case_metadata',dict(specimen_site='colorectal',observation_metadata_source='dataset_manifest:site'))])['corroborating_sources']


@pytest.mark.parametrize('key,value',[('specimen_site','gastric'),('downstream_task','other_task')])
def test_conflicting_metadata_is_reported_not_overwritten(key,value):
    ctx=context();before=copy.deepcopy(ctx)
    with pytest.raises(ValueError,match='observation_context_conflict'):resolve_context(ctx,[('case_metadata',{key:value,'observation_metadata_source':'case_metadata.json'})])
    assert ctx==before


def test_effective_prompt_context_version_and_cache_fingerprint():
    backend=PathoReasonerR1ReviewerBackend('unused','scripts/agentflow_patho_single_runner.py',observation_mode='independent_patch_classified_chief_v1')
    old=backend.independent_generation_fingerprint
    configure_backend(backend,dict(prompt='projects/agentflow/prompts/independent_patch_observer_v2.md',observation_context={k:v for k,v in context().items() if k in ('specimen_site','downstream_task','source')}),ROOT)
    assert old!=backend.independent_generation_fingerprint
    text=backend.system_prompt+'\n'+user_text(10,backend.observation_context)
    assert 'colorectal specimen' in text and 'colorectal polyp subtype assessment' in text
    for forbidden in ('secret_target','monotonous_tubular_architecture','MIL','conch_similarity','retrieval_description','Tubular adenoma'):
        assert forbidden not in text
    other=copy.deepcopy(backend.observation_context);other['source']['reference']='another_explicit_manifest'
    first=backend.independent_generation_fingerprint;backend.observation_context=other
    assert first!=backend.independent_generation_fingerprint


def test_one_image_messages_keep_context_separate_from_paths():
    from scripts.agentflow_patho_single_runner import build_messages
    prompt=user_text(10,context());messages=build_messages('private_case_image.png',prompt,'generic system')
    assert [r['type'] for r in messages[1]['content']]==['image','text']
    assert 'private_case_image.png' not in messages[1]['content'][1]['text']
    assert user_text(10,None)=='Actual magnification: 10x. Describe the current image.'


def test_context_cache_isolation_and_legal_reuse(tmp_path):
    t=independent_task(tmp_path,1);calls=[]
    class Backend:
        independent_generation_fingerprint='fixed_fixture'
        observation_context=None
        def resolve_observation_context(self,task):return self.observation_context
        def invoke_independent(self,images,directory,observation_context=None):
            calls.append(observation_context);results=[]
            for i,image in enumerate(images):
                raw=directory/'raw.txt';raw.write_text('Glands are visible.')
                p=provenance(image,observation_context) if observation_context is not None else {}
                results.append(dict(raw_path=str(raw),image_sha256=image['image_sha256'],sample_image_count=1,generate_calls=1,provenance=p))
            return results
    stage=NS(output_dir=tmp_path/'run',backend=Backend())
    assert describe_task(stage,t).neutral_description.to_dict()['counts']['image_observation_calls']==1
    stage.backend.observation_context=context()
    new=describe_task(stage,t).neutral_description.to_dict()
    assert new['counts']['reused_observations']==0
    assert describe_task(stage,t).neutral_description.to_dict()['counts']['reused_observations']==1
    assert len(calls)==2


def test_context_conflict_prevents_model_and_is_durable(tmp_path):
    t=independent_task(tmp_path,1);t=replace(t,provenance=dict(t.provenance,observation_metadata=dict(specimen_site='gastric',observation_metadata_source='known_case_metadata')))
    backend=PathoReasonerR1ReviewerBackend('unused','scripts/agentflow_patho_single_runner.py',observation_mode='independent_patch_classified_chief_v1');backend.observation_context=context()
    stage=NS(output_dir=tmp_path/'run',backend=backend)
    result=describe_task(stage,t)
    assert result.failure['stage']=='observation_context' and result.artifacts['image_observation_calls']==0
    assert json.loads(next((tmp_path/'run').glob('independent_observations/*/*/observation_context.json')).read_text())['status']=='failed'


def test_classification_background_is_not_visual_evidence_even_if_category_is_wrong(tmp_path):
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.independent import make_patch_set
    t=independent_task(tmp_path,1);ps=make_patch_set(t);image=ps['images'][0]
    text='Colorectal specimen. Glands are evenly spaced.';ctx=context();d=bind_description(text,image,provenance(image,ctx))
    fragments=[]
    for quote,origin in [('Colorectal specimen.','supplied_metadata'),('Glands are evenly spaced.','visual_description')]:
        fragments.append(dict(quote=quote,start=None,end=None,category='morphology_observation',evidence_origin=origin,reason='Fixture origin'))
    c=bind_classification(dict(schema_version='patch_text_classification_v2',fragments=fragments),d,{})
    validate_classification(c,d)
    row=dict(image=image,description=d,classification=c,availability='classified')
    visible=chief_payload(t,ps,[row]);assert visible['patches'][0]['metadata_is_visual_evidence'] is False
    assert [f['quote'] for f in visible['patches'][0]['fragments']]==['Colorectal specimen.','Glands are evenly spaced.']
    f=c['fragments'][0];cite=dict(description_id=d['description_id'],patch_id=image['patch_id'],fragment_id=f['fragment_id'],quote=f['quote'],start=f['start'],end=f['end'])
    assert check_citation(cite,row,('morphology_observation',))==cite


def test_classifier_input_separates_metadata_and_raw_observations(tmp_path):
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.independent import make_patch_set
    t=independent_task(tmp_path,1);image=make_patch_set(t)['images'][0];d=bind_description('Glands are present.',image,provenance(image,context()))
    class Model:
        model='fixture'
        def generate(self,messages,*args):
            p=json.loads(messages[1]['content']);assert p['metadata_is_visual_evidence'] is False
            assert p['supplied_metadata']['specimen_site']=='colorectal' and p['formal_text']=='Glands are present.'
            assert 'target' not in p and 'mil_probabilities' not in p
            v=dict(schema_version='patch_text_classification_v2',fragments=[dict(quote=p['formal_text'],start=None,end=None,category='morphology_observation',evidence_origin='visual_description',reason='Direct text')])
            return NS(answer=lambda:json.dumps(v),finish_reason='stop')
    c,reused=FragmentClassifier(Model()).classify(d,tmp_path/'classification')
    assert c['validation_policy']=='trusted_extraction_v2' and not reused


def test_context_source_and_prompt_tamper_rejected(tmp_path):
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.independent import make_patch_set,validate_description
    image=make_patch_set(independent_task(tmp_path,1))['images'][0];d=bind_description('Glands.',image,provenance(image,context()))
    bad=copy.deepcopy(d);bad['provenance']['observation_context']['source']['reference']='tampered'
    with pytest.raises(ValueError):validate_description(bad)


def test_background_and_source_cannot_change_during_resume():
    from adenoma_agent.agentflow.contracts.observation_context import validate_resume_metadata
    previous=dict(specimen_site='colorectal',downstream_task='colorectal_polyp_subtype_assessment',observation_metadata_source='known_manifest_v1')
    validate_resume_metadata(previous,{})
    validate_resume_metadata(previous,previous)
    for key,value in [('specimen_site','gastric'),('downstream_task','other'),('observation_metadata_source','new_source')]:
        with pytest.raises(ValueError,match='resume_mismatch'):validate_resume_metadata(previous,dict(previous,**{key:value}))


def test_wrong_organ_text_is_not_replaced_and_only_affected_fragment_is_limited(tmp_path):
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.independent import make_patch_set
    t=independent_task(tmp_path,1);ps=make_patch_set(t);image=ps['images'][0]
    raw='Normal gastric mucosa. Glands have open lumina.'
    d=bind_description(raw,image,provenance(image,context()))
    value=dict(schema_version='patch_text_classification_v2',fragments=[
        dict(quote='Normal gastric mucosa.',start=None,end=None,category='unverifiable_or_ambiguous',evidence_origin='mixed_or_uncertain',reason='Site assignment conflicts with supplied metadata'),
        dict(quote='Glands have open lumina.',start=None,end=None,category='morphology_observation',evidence_origin='visual_description',reason='Direct visible description')])
    c=bind_classification(value,d,{})
    assert c['fragments'][0]['quote']=='Normal gastric mucosa.' and c['fragments'][0]['consumption_eligible']
    assert c['fragments'][1]['consumption_eligible']
    visible=chief_payload(t,ps,[dict(image=image,description=d,classification=c,availability='classified')])
    assert [f['quote'] for f in visible['patches'][0]['fragments']]==['Normal gastric mucosa.','Glands have open lumina.']
    assert d['formal_text']==raw


def test_backend_records_effective_rendered_context_and_rejects_audit_mismatch(tmp_path,monkeypatch):
    from agentflow.stage4.test_neutral_patch_group import task
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.neutral import build_group,write
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm import reviewer
    image=build_group(task(tmp_path,1)).to_dict()['images'][0]
    backend=PathoReasonerR1ReviewerBackend('unused','scripts/agentflow_patho_single_runner.py',observation_mode='independent_patch_classified_chief_v1')
    configure_backend(backend,dict(prompt='projects/agentflow/prompts/independent_patch_observer_v2.md',observation_context={k:v for k,v in context().items() if k in ('specimen_site','downstream_task','source')}),ROOT)
    corrupt=[False]
    def run(command,**kwargs):
        directory=Path(command[command.index('--output')+1]);payload=json.loads((directory/'generation_request.json').read_text())
        assert set(payload['samples'][0])=={'image_path','image_sha256','magnification'}
        assert payload['observation_context']['specimen_site']=='colorectal'
        user=user_text(image['magnification'],payload['observation_context'])
        rendered=payload['system_prompt']+'\n<|vision_start|><|image_pad|><|vision_end|>'+user
        audit=dict(status='verified',sample_image_count=1,vision_image_count=1,placeholder_count=1,image_grid_thw=[[1,2,2]],
            image_sha256=image['image_sha256'],context_reuse=False,generate_calls=1,processor={},runner_sha256='fixture',
            observation_context=payload['observation_context'],system_prompt=payload['system_prompt'],user_text=user,rendered_prompt=rendered)
        if corrupt[0]:audit['user_text']='unrecorded context'
        write(directory/'audit.json',audit);(directory/'raw.txt').write_text('Glands are visible.')
        write(directory/'independent_results.json',[dict(audit_path=str(directory/'audit.json'),raw_path=str(directory/'raw.txt'))])
        return dict(returncode=0,stderr='')
    monkeypatch.setattr(reviewer,'run_command',run)
    outputs=backend.invoke_independent([image],tmp_path/'backend')
    assert outputs[0]['provenance']['observation_context']['source']['reference'].startswith('configs/')
    assert outputs[0]['provenance']['effective_prompt']['rendered_prompt_sha256']
    corrupt[0]=True
    failed=backend.invoke_independent([image],tmp_path/'corrupt')
    assert 'mismatch' in failed[0]['error']
