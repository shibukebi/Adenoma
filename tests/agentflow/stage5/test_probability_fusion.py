import json
from types import SimpleNamespace as NS
import pytest
from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import (
    VERSION, DSMIL_CLASS_LABELS as LABELS, validate_probabilities, validate_output, fuse, build_payload)


def probs(label='SSL'):
    return {k: float(k == label) for k in LABELS}


def output(label='TVAD'):
    return dict(schema_version=VERSION, probabilities=probs(label), rationale='Evidence adjusts prior',
                claims=[dict(statement='Local finding', evidence_ids=['e1'], observation_scope='reviewed_tissue')], limitations=[])


def inputs(status='absent'):
    from adenoma_agent.agentflow.contracts.domain import EvidenceRecord
    evidence=EvidenceRecord('e1','case','reviewer_evidence','x',status,1.,'same_source','fixture',
        feature_evaluability='not_evaluable' if status=='not_evaluable' else 'adequate',metadata={'observation_scope':'reviewed_tissue'})
    return NS(active_evidence_ids=['e1'],assessment_results=[]),NS(records=[evidence])



@pytest.mark.parametrize('label', LABELS)
def test_unrestricted_class(label):
    state, snapshot = inputs()
    payload = build_payload('case', state, snapshot, probs())
    assert validate_output(output(label), payload)['probabilities'] == probs(label)
    assert not any(k in payload for k in ('candidate_hypotheses','code_decision','evidence_effects','ranking_attribution'))


@pytest.mark.parametrize('change', ['missing','extra','nan','inf','negative','over','sum','bool'])
def test_bad_probabilities(change):
    p = probs()
    if change == 'missing': del p['HP']
    elif change == 'extra': p['extra'] = 0
    else: p['HP'] = dict(nan=float('nan'), inf=float('inf'), negative=-.1, over=2, sum=.2, bool=True)[change]
    with pytest.raises(ValueError): validate_probabilities(p)


@pytest.mark.parametrize('change', ['reference','scope'])
def test_bad_claim(change):
    state,snapshot=inputs();result=output()
    result['claims'][0]['evidence_ids' if change=='reference' else 'observation_scope']=['fake'] if change=='reference' else 'whole_slide'
    assert validate_output(result,build_payload('case',state,snapshot,probs()))==result


class Backend:
    def __init__(self, failures=0): self.calls=0; self.failures=failures
    def generate(self, *args):
        self.calls += 1
        raw = '{}' if self.calls <= self.failures else json.dumps(output())
        return NS(answer=lambda: raw, finish_reason='stop')


@pytest.mark.parametrize('failures',[0,1,2])
def test_retries(tmp_path,failures):
    state,snapshot=inputs();backend=Backend(failures)
    if failures:
        with pytest.raises(ValueError):fuse(NS(backend=backend,max_new_tokens=1000),case_id='case',state=state,snapshot=snapshot,output_dir=tmp_path,mil_probabilities=probs())
    else:
        result=fuse(NS(backend=backend,max_new_tokens=1000),case_id='case',state=state,snapshot=snapshot,output_dir=tmp_path,mil_probabilities=probs())
        assert result['final_label']=='TVAD'
    assert backend.calls==1


def test_no_evidence_and_tie(tmp_path):
    state, snapshot = inputs();snapshot.records=[]
    backend = Backend()
    p = probs(); p['SSL']=.5; p['HP']=.5
    result = fuse(NS(backend=backend),case_id='case',state=state,snapshot=snapshot,output_dir=tmp_path,mil_probabilities=p)
    assert backend.calls == 0
    assert result['probabilities'] == p and result['final_label'] == 'SSL'
    assert result['source'] == 'mil_only_no_evidence'


def test_duplicate_source_preserved():
    state, snapshot = inputs()
    row = snapshot.records[0].to_dict().copy();row['evidence_id']='e2'
    snapshot.records.append(NS(**row,to_dict=lambda:row));state.active_evidence_ids.append('e2')
    payload=build_payload('case',state,snapshot,probs())
    assert len(payload['evidence'])==2
    assert payload['evidence'][0]['source']==payload['evidence'][1]['source']


def test_runtime_artifacts_and_resume_isolation(tmp_path):
    from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
    from adenoma_agent.agentflow.stages.stage5_evidence.deepseek import DeepSeekStage5Diagnosis
    from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import read_prediction
    from agentflow.fixtures import RasterFixtureCropper
    from test_agentflow_v2_runtime import _available_seed, _manifest_row, _write_jsonl
    chief = DeepSeekStage5Diagnosis(Backend(), mode='probability_fusion', evidence_assessment_enabled=False)
    runtime = AgentFlowV2Orchestrator(stage5_mode='direct', stage5_diagnosis=chief,
        output_policy=VERSION, cropper=RasterFixtureCropper(), max_actions=0,
        task_registry={'dysplasia_screening':{'enabled':False,'mandatory':True,'independent_of_top3':True,
            'execution_stage':'stage_3','requires_vlm_observation':True}})
    manifest = _write_jsonl(tmp_path/'manifest.jsonl', [_manifest_row()])
    result = runtime.run('case_001',manifest,dsmil_result=_available_seed(),output_dir=tmp_path/'run')
    decision = json.loads((tmp_path/'run/chief/final_decision.json').read_text())
    run_manifest = json.loads((tmp_path/'run/run_manifest.json').read_text())
    assert read_prediction(decision) == run_manifest['research_prediction'] == result.chief_decision.research_prediction
    assert decision['validated_decision'] is not None
    assert decision['morphology_result']['legacy_code_prediction'] is not None
    assert decision['research_prediction']['source'] == 'mil_only_no_evidence'
    assert chief.agent.backend.calls == 0
    legacy = AgentFlowV2Orchestrator(stage5_mode='direct', max_actions=0)
    with pytest.raises(ValueError,match='output policy|policy|fingerprint'):
        legacy.run('case_001',manifest,dsmil_result=_available_seed(),output_dir=tmp_path/'run')


def test_narrative_scope_overclaim():
    state,snapshot=inputs();result=output();result['claims'][0]['statement']='Whole-slide negative for dysplasia'
    assert validate_output(result,build_payload('case',state,snapshot,probs()))==result


def test_missing_mil_unavailable(tmp_path):
    state,snapshot=inputs()
    with pytest.raises(ValueError):fuse(NS(backend=Backend()),case_id='case',state=state,snapshot=snapshot,output_dir=tmp_path,mil_probabilities={})


def test_composition_projection_omits_raw_patch_rows_and_preserves_measurement():
    from copy import deepcopy
    from dataclasses import replace
    from adenoma_agent.agentflow.stages.stage5_evidence.aggregation import AssessmentAggregator
    state, snapshot = inputs()
    composition = dict(predictions=[dict(patch_id='p1', image_path='/raw/p1.png',
                                         logits=[.2,.8], provenance={'large':'raw-only'})],
                       counts={'tubular':1}, conventional_denominator=1,
                       coverage={'qc_pass_count':1,'qc_excluded_count':2},
                       proportions_all_classified={'tubular':1.}, failures=[])
    record = replace(snapshot.records[0], evidence_type='conch_compositional_ratio',
                     metadata=dict(assessment_type='COMPOSITIONAL_RATIO',composition=composition))
    snapshot.records = [record]
    state.assessment_results = AssessmentAggregator().aggregate(snapshot.records)
    original = deepcopy(state.assessment_results[0].to_dict())
    payload = build_payload('case',state,snapshot,probs())
    measurements = [payload['evidence'][0]['measurement'], payload['aggregates'][0]['components'],
                    payload['aggregates'][0]['metadata']['composition']]
    for value in measurements:
        assert 'predictions' not in value
        assert value['source_patch_ids'] == ['p1']
        for key in ('counts','conventional_denominator','coverage','proportions_all_classified','failures'):
            assert value[key] == composition[key]
    assert state.assessment_results[0].to_dict() == original
    assert snapshot.records[0].metadata['composition']['predictions'][0]['logits'] == [.2,.8]
