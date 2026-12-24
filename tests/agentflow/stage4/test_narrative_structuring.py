import copy
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.narrative import (
    TextStructurer, NarrativeFailure, validate_extraction, formal_description, task_projection,
    observer_prompt, validate_observation, OUTPUT_VERSION)
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.validation import ReviewerJsonSchemaValidator

RAW='Crypt dilation is present in this local field. This image is adequate for assessment.'


def request():
    return NS(request_id='PRIVATE_ID',reviewer='MorphologyReviewer',task_profile='free_morphology_observation',
        target_features=('crypt_dilation',),primary_roi=NS(roi_id='PRIVATE_ROI',scale=20),
        model_input=dict(observation_goal='Describe crypt dilation',morphological_definition='Expansion of crypt lumina',
            target_features=['crypt_dilation'],primary_roi=dict(image_ref='/secret/image.png',image_sha256='secret'),
            context_views=[],extra=dict(MIL=.9,ranking='bad')))


def extraction(req=None):
    req=req or request()
    return dict(schema_version=OUTPUT_VERSION,targets=[dict(feature_id=t,coverage='covered',status='present',
        evaluability='adequate',scope='roi_local',assertion_quote=t.replace('_',' ').capitalize()+' is present in this local field.',
        evaluability_quote='This image is adequate for assessment.',scope_quote=t.replace('_',' ').capitalize()+' is present in this local field.',limitations=[]) for t in req.target_features],contradictions=[],limitations=[])


class Backend:
    json_mode=True
    model='offline_fixture'
    def __init__(self,value):self.value=value;self.calls=[]
    def generate(self,messages,*args):
        self.calls.append(messages)
        if isinstance(self.value,Exception):raise self.value
        return NS(answer=lambda:json.dumps(self.value),finish_reason='stop')


def test_normal_extraction_has_quotes_null_confidence_and_bound_identity(tmp_path):
    req=request();backend=Backend(extraction());obs=TextStructurer(backend).structure(RAW,req,tmp_path)
    assert obs.schema_version=='reviewer_observation_v2'
    assert obs.request_id==req.request_id and obs.findings[0].status_confidence is None
    assert obs.quality['status_confidence'] is None and obs.overall_evidence_strength=={'level':'unavailable','score':None}
    for cite in obs.source_description['citations']:assert RAW[cite['start']:cite['end']]==cite['quote']
    validate_observation(req,obs);ReviewerJsonSchemaValidator(require_dependency=True).validate_observation(obs.to_dict())
    text=json.dumps(backend.calls)
    for private in ('PRIVATE_ID','PRIVATE_ROI','/secret','image_sha256','MIL','ranking','OUTPUT CONTRACT TEMPLATE'):
        assert private not in text and private not in observer_prompt(req)
    assert json.loads((tmp_path/'request.json').read_text())['constrained_decoding']=='unavailable'


def test_unmentioned_is_uncovered_not_uncertain(tmp_path):
    value=extraction();row=value['targets'][0];row.update(coverage='not_covered')
    for key in ('status','evaluability','scope','assertion_quote','evaluability_quote','scope_quote'):row[key]=None
    obs=TextStructurer(Backend(value)).structure('Red blood cells are visible.',request(),tmp_path)
    assert not obs.findings and obs.target_coverage[0]['coverage']=='not_covered'


def test_local_absence_requires_explicit_adequacy(tmp_path):
    value=extraction();row=value['targets'][0];row.update(status='absent',assertion_quote='Crypt dilation is absent in this local field.')
    raw='Crypt dilation is absent in this local field. This image is adequate for assessment.'
    row['scope_quote']=row['assertion_quote']
    assert TextStructurer(Backend(value)).structure(raw,request(),tmp_path).findings[0].status=='absent'
    row.update(evaluability=None,evaluability_quote=None)
    with pytest.raises(NarrativeFailure):TextStructurer(Backend(value)).structure(raw,request(),tmp_path/'bad')


@pytest.mark.parametrize('mutation',[
    lambda v:v.update(request_id='invented'),
    lambda v:v['targets'][0].update(assertion_quote='Crypt dilation is present elsewhere.'),
    lambda v:v['targets'][0].update(evaluability_quote='The quality is adequate.'),
    lambda v:v['targets'][0].update(status_confidence=.9),
    lambda v:v['targets'][0].update(status='invalid'),
    lambda v:v['targets'][0].update(scope='whole_slide'),
    lambda v:v['targets'][0].update(feature_id='other_target')])
def test_fabricated_or_unsupported_extraction_rejected(tmp_path,mutation):
    value=extraction();mutation(value);backend=Backend(value)
    with pytest.raises(NarrativeFailure):TextStructurer(backend).structure(RAW,request(),tmp_path)
    assert len(backend.calls)==2 and len(list(tmp_path.glob('attempt_*/model_output.txt')))==2


def test_missing_evaluability_and_scope_remain_null(tmp_path):
    value=extraction();row=value['targets'][0]
    row.update(evaluability=None,evaluability_quote=None,scope=None,scope_quote=None)
    obs=TextStructurer(Backend(value)).structure(RAW,request(),tmp_path)
    assert obs.findings[0].feature_evaluability is None and obs.findings[0].scope is None


def test_contradiction_not_resolved_by_extractor(tmp_path):
    value=extraction();value['contradictions']=['Crypt dilation is absent.']
    backend=Backend(value)
    obs=TextStructurer(backend).structure(RAW+' Crypt dilation is absent.',request(),tmp_path)
    assert obs.source_description['requires_review'] and len(backend.calls)==1
    assert obs.source_description['extraction']['contradictions']==value['contradictions']
    validate_observation(request(),obs)
    source=copy.deepcopy(obs.source_description);source['warnings']=[]
    with pytest.raises(NarrativeFailure):validate_observation(request(),replace(obs,source_description=source))


@pytest.mark.parametrize('raw',['This is an adenoma.','<think>guess only','<think>guess</think>{"bad":true}'])
def test_diagnostic_and_ambiguous_formal_text_rejected_before_model(tmp_path,raw):
    backend=Backend(extraction())
    with pytest.raises(NarrativeFailure):TextStructurer(backend).structure(raw,request(),tmp_path)
    assert not backend.calls


def test_reasoning_is_excluded_and_raw_preserved(tmp_path):
    backend=Backend(extraction());raw='<think>Possible adenoma; only a guess.</think><answer>'+RAW+'</answer>'
    obs=TextStructurer(backend).structure(raw,request(),tmp_path)
    assert obs.source_description['raw_text']==raw
    assert 'Possible adenoma' not in json.dumps(backend.calls)
    for c in obs.source_description['citations']:assert raw[c['start']:c['end']]==c['quote']
    with pytest.raises(NarrativeFailure):validate_observation(request(),replace(obs,request_id='overwritten'))


def test_model_unavailable_audited(tmp_path):
    with pytest.raises(NarrativeFailure):TextStructurer(None).structure(RAW,request(),tmp_path)
    saved=json.loads((tmp_path/'validation.json').read_text());assert saved['errors'][0]['stage']=='structuring'


def test_historical_bad_json_is_rejected_without_new_model_call(tmp_path):
    root=Path('run/full_agent_141750_20261206_v1/reviewers/raw')
    paths=list(root.rglob('model_output.txt'))
    if not paths:pytest.skip('historical assets unavailable')
    backend=Backend(extraction())
    for i,p in enumerate(paths):
        with pytest.raises(NarrativeFailure):TextStructurer(backend).structure(p.read_text(),request(),tmp_path/str(i))
    assert len(paths)==4 and not backend.calls


def test_diagnostic_sentences_excluded_but_direct_morphology_preserved(tmp_path):
    backend=Backend(extraction());raw=RAW+' This is diagnostic of an adenoma.'
    obs=TextStructurer(backend).structure(raw,request(),tmp_path)
    assert 'adenoma' not in json.dumps(backend.calls)
    assert obs.source_description['raw_text']==raw
    filters=json.loads((tmp_path/'source_filter.json').read_text())
    assert any(x['kind']=='excluded_diagnostic_or_action_sentence' for x in filters['excluded_segments'])
    validate_observation(request(),obs)


@pytest.mark.parametrize('stage', ['image_observation','structuring','final_validation'])
def test_failure_stages_are_durable_valid_ledger_records(tmp_path,stage):
    from agentflow.fixtures import stage_case
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import PathoReasonerR1ReviewerBackend,ModelUnavailableError
    backend=PathoReasonerR1ReviewerBackend('/unused/python','/unused/runner',observation_mode='narrative_then_structure_v1',
        text_structurer=TextStructurer(None))
    backend.synthetic_stub=True
    runtime,_,_,_,_,retrieval=stage_case(tmp_path,backend=backend);runtime.stage4.output_dir=tmp_path/'run'
    def call(req,prompt,artifact_dir):
        if stage=='image_observation':raise ModelUnavailableError('fixture model unavailable')
        raw='This is an adenoma.' if stage=='final_validation' else RAW
        (artifact_dir/'model_output.txt').write_text(raw);return raw,{}
    backend._call=call
    result=runtime.stage4.run(retrieval,max_attempts=1).results[0]
    assert result.failure['stage']==stage
    record=json.loads((tmp_path/'run/reviewers/invocation_records.jsonl').read_text())
    assert record['schema_version']=='reviewer_ledger_record_v2'
    ReviewerJsonSchemaValidator(require_dependency=True).validate_ledger_record(record)


def test_new_contract_cannot_mutate_or_resume_old_partial_run(tmp_path):
    from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import PathoReasonerR1ReviewerBackend
    backend=PathoReasonerR1ReviewerBackend('/unused/python','/unused/runner',observation_mode='narrative_then_structure_v1')
    runtime=AgentFlowV2Orchestrator(reviewer_backend=backend)
    (tmp_path/'state').mkdir();old=tmp_path/'state/latest.json';old.write_text('untouched')
    with pytest.raises(ValueError,match='Historical run'):
        runtime.run('case',tmp_path/'unused_manifest',output_dir=tmp_path)
    assert old.read_text()=='untouched' and not (tmp_path/'stage4/contract.json').exists()


def test_preserved_architecture_does_not_invent_target_evaluability(tmp_path):
    value=extraction();value['targets'][0]['evaluability_quote']='The architecture is well-preserved.'
    obs=TextStructurer(Backend(value)).structure(RAW+' The architecture is well-preserved.',request(),tmp_path)
    assert obs.source_description['warnings'][0]['code']=='evaluability_requires_review'


def test_local_scope_cannot_become_overview(tmp_path):
    value=extraction();value['targets'][0]['scope']='roi_overview'
    obs=TextStructurer(Backend(value)).structure(RAW,request(),tmp_path)
    assert any(w['code']=='scope_requires_review' for w in obs.source_description['warnings'])


@pytest.mark.parametrize('raw',['Expanded gland lumina appear in this local field.', 'Crypt dilation is present with no artifacts in this local field.'])
def test_synonym_and_unrelated_negation_are_descriptive(tmp_path,raw):
    value=extraction();value['targets'][0].update(assertion_quote=raw,scope_quote=raw)
    backend=Backend(value)
    obs=TextStructurer(backend).structure(raw+' This image is adequate for assessment.',request(),tmp_path)
    assert obs.findings[0].status=='present' and len(backend.calls)==1
    validate_observation(request(),obs)


@pytest.mark.parametrize('field',['evaluability_quote','scope_quote'])
def test_nonempty_values_require_quotes(tmp_path,field):
    value=extraction();value['targets'][0][field]=None
    with pytest.raises(NarrativeFailure):TextStructurer(Backend(value)).structure(RAW,request(),tmp_path)


@pytest.mark.parametrize('text',['{"a":1,"a":2}','{"a":NaN}','{"a":1e999}'])
def test_strict_json_rejects_invalid_numbers_and_duplicates(text):
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.narrative import strict_json
    with pytest.raises(ValueError):strict_json(text)


def test_old_policy_stamp_cannot_resume(tmp_path):
    from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import PathoReasonerR1ReviewerBackend
    backend=PathoReasonerR1ReviewerBackend('/unused/python','/unused/runner',observation_mode='narrative_then_structure_v1')
    stamp=tmp_path/'stage4/contract.json';stamp.parent.mkdir()
    stamp.write_text(json.dumps(dict(mode=backend.observation_mode,fingerprint='old_lexical_policy')))
    with pytest.raises(ValueError,match='contract changed'):
        AgentFlowV2Orchestrator(reviewer_backend=backend).run('case',tmp_path/'unused_manifest',output_dir=tmp_path)
    assert json.loads(stamp.read_text())['fingerprint']=='old_lexical_policy'
