"""Controller acceptance uses isolated synthetic sources; no API/model invocation."""
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

P = Path(__file__).resolve().parents[3] / 'scripts/run_agentflow_fixed_test.py'
spec = importlib.util.spec_from_file_location('fixed_runner', P)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
COLUMNS = ['prob_ssl', 'prob_ssl_with_highgrade_dysplasia', 'prob_hp', 'prob_tsa', 'prob_tsa_with_highgrade_dysplasia', 'prob_usa', 'prob_ta', 'prob_ta_with_highgrade_dysplasia', 'prob_tva', 'prob_tva_with_highgrade_dysplasia', 'prob_ip']


@pytest.fixture
def setup_case(tmp_path):
    out = tmp_path
    case = 'case_001'
    source = dict(source='/unit/fold0/predictions.csv', source_sha256='a' * 64, columns=COLUMNS,
                  checkpoint=dict(path='/unit/fold0/checkpoint.pt', sha256='b' * 64))
    item = dict(case_id=case, probabilities=dict.fromkeys(COLUMNS, 1 / 11))
    freeze = dict(execution_version='unit_v1', stage1_sha256='c' * 64, stage1_source=source['source'],
                  recovery=dict(max_model_attempts_per_case=2), model_identity={}, B_system='B', provider_response_models=[])
    m.write(out / 'mucosa_preparation/availability' / (case + '.json'),
            dict(case_id=case, status='available', input_hashes={}, mucosa_dir='/unit', wsi_path='/unit/case.svs'))
    def executor(case, directory, config, availability, prior, freeze):
        from adenoma_agent.agentflow.stages.stage5_evidence.global_argmax import prediction
        p = prediction(dict(status='available', source='mil_only_fallback', probabilities=prior.dsmil_prediction),
                       prior.dsmil_prediction, source_snapshot='unit_snapshot')
        return p, {}
    return out, case, item, source, freeze, executor


def test_atomic_seal_deduplication_version_and_tamper(setup_case):
    out, case, item, source, freeze, executor = setup_case
    r = m.execute_case(out, case, item, source, freeze, {}, executor)
    sealed = m.seal_record(out, r)
    assert m.committed_records(out, [case], 'unit_v1')[case] == sealed
    assert not list((out / 'records').glob('*.tmp'))
    with pytest.raises(ValueError): m.seal_record(out, r)
    with pytest.raises(ValueError): m.committed_records(out, [case], 'unit_v2')
    with pytest.raises(ValueError): m.committed_records(out, ['foreign'], 'unit_v1')
    path = out / 'records' / (case + '.json')
    changed = m.read(path); changed['seven_label'] = 'H_TA'; m.write(path, changed)
    with pytest.raises(ValueError): m.committed_records(out, [case], 'unit_v1')


def test_duplicate_filename_commit_refused(setup_case):
    out, case, item, source, freeze, executor = setup_case
    r = m.execute_case(out, case, item, source, freeze, {}, executor)
    sealed = m.seal_record(out, r)
    m.write(out / 'records/alias.json', sealed)
    with pytest.raises(ValueError): m.committed_records(out, [case], 'unit_v1')


def test_foreign_label_and_answer_fields_never_enter_prior(setup_case):
    out, case, item, source, freeze, executor = setup_case
    item.update(label='DO_NOT_READ', is_correct=True, answer='DO_NOT_READ', truth_path='/unit/truth.csv')
    prior = m.saved_prior(case, item, source)
    assert 'DO_NOT_READ' not in str(prior.to_dict())
    assert 'truth.csv' not in str(prior.to_dict())
    assert prior.provenance['truth_fields_used'] is False


def test_invalid_prior_is_retained_as_unavailable(setup_case):
    out, case, item, source, freeze, executor = setup_case
    item['probabilities'][COLUMNS[0]] = float('nan')
    def never(*args): raise AssertionError('invalid Stage1 must not execute downstream')
    r = m.execute_case(out, case, item, source, freeze, {}, never)
    assert r['completion_status'] == 'final_failure'
    assert r['prediction_availability'] == 'unavailable'
    assert r['seven_label'] is r['eleven_label'] is None
    assert r['failures'][0]['stage'] == 'stage1_input'
    m.seal_record(out, r)
    totals = m.aggregate({case: r})
    assert totals['denominator'] == 10 and totals['unavailable'] == 1 and totals['remaining'] == 9


def test_local_input_failure_retains_legal_exact_mil_fallback(setup_case):
    out, case, item, source, freeze, executor = setup_case
    m.write(out / 'mucosa_preparation/availability' / (case + '.json'), dict(case_id=case, status='unavailable'))
    def never(*args): raise AssertionError('unavailable input must not execute downstream')
    r = m.execute_case(out, case, item, source, freeze, {}, never)
    assert r['completion_status'] == 'partial_failure' and r['mil_fallback']
    assert r['eleven_probabilities'] == m.saved_prior(case, item, source).dsmil_prediction
    assert r['statistics']['http_attempts'] == r['statistics']['new_VLM_calls'] == 0
    m.seal_record(out, r)


def test_durable_runtime_result_recovers_without_new_model_call(setup_case):
    out, case, item, source, freeze, executor = setup_case
    def interrupted(case, directory, config, availability, prior, freeze):
        p, workflow = executor(case, directory, config, availability, prior, freeze)
        m.write(directory / 'chief/final_decision.json', dict(output_policy='single_pass_global_argmax_v1', research_prediction=p))
        m.write(directory / 'run_manifest.json', dict(case_id=case, output_policy='single_pass_global_argmax_v1', research_prediction=p, neutral_workflow=workflow))
        raise KeyboardInterrupt('after runtime persistence before controller commit')
    with pytest.raises(KeyboardInterrupt):m.execute_case(out, case, item, source, freeze, {}, interrupted)
    def never(*args): raise AssertionError('durable final result must not repeat model calls')
    r = m.execute_case(out, case, item, source, freeze, {}, never)
    assert r['case_attempt_count'] == 1 and r['prediction_availability'] == 'available'
    done = {case: m.seal_record(out, r)}
    m.run_cases(out, [case], {case: item}, source, freeze, {}, done, 1, executor=never)
    assert len(list((out / 'cases' / case).glob('attempt_*'))) == 1


def test_interruption_allowance_is_finite_and_all_attempts_retained(setup_case):
    out, case, item, source, freeze, executor = setup_case
    calls = []
    def interrupted(*args): calls.append(1); raise KeyboardInterrupt('mid-execution')
    for _ in range(2):
        with pytest.raises(KeyboardInterrupt):m.execute_case(out, case, item, source, freeze, {}, interrupted)
    r = m.execute_case(out, case, item, source, freeze, {}, interrupted)
    assert len(calls) == 2 and r['mil_fallback'] and r['case_attempt_count'] == 3
    assert len(list((out / 'cases' / case).glob('attempt_*'))) == 3
    assert r['completion_status'] == 'partial_failure'
    m.seal_record(out, r)


def test_real_os_process_lock_is_exclusive_and_released(tmp_path):
    code = "import fcntl,sys; f=open(sys.argv[1],'a+'); fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)"
    command = [sys.executable, '-c', code, str(tmp_path / 'runner.lock')]
    with m.run_lock(tmp_path):
        blocked = subprocess.run(command, capture_output=True)
        assert blocked.returncode != 0
    released = subprocess.run(command, capture_output=True)
    assert released.returncode == 0


def test_real_process_kill_retains_attempt_and_resume_uses_new_directory(setup_case):
    out, case, item, source, freeze, executor = setup_case
    data = dict(out=str(out), case=case, item=item, source=source, freeze=freeze)
    m.write(out / 'unit_fixture.json', data)
    code = """import sys,os,signal,json
sys.path.insert(0,sys.argv[1])
import run_agentflow_fixed_test as m
v=m.read(sys.argv[2])
def killed(*args): os.kill(os.getpid(),signal.SIGKILL)
m.execute_case(v['out'],v['case'],v['item'],v['source'],v['freeze'],{},killed)
"""
    process = subprocess.run([sys.executable, '-c', code, str(P.parent), str(out / 'unit_fixture.json')], capture_output=True)
    assert process.returncode == -9
    assert m.read(out / 'cases' / case / 'attempt_0001/controller_attempt.json')['status'] == 'running'
    r = m.execute_case(out, case, item, source, freeze, {}, executor)
    assert r['case_attempt_count'] == 2 and r['prediction_availability'] == 'available'
    assert r['failures'][0]['stage'] == 'controller_interruption'


def test_budget_reservation_blocks_before_network_and_persists_unknown(tmp_path):
    auth = dict(fee_cap=1., input_rate_per_million=1., output_rate_per_million=1., currency='USD')
    b = m.TextBudget(tmp_path / 'cost.json', auth)
    backend = SimpleNamespace(model='deepseek-flash', endpoint='https://api.deepseek.com/chat/completions')
    calls = []
    def call(*args): calls.append(1); raise RuntimeError('unknown transport')
    with pytest.raises(m.BudgetExhausted):b.invoke(call, backend, [dict(content='text')], 'r', tmp_path, dict(max_new_tokens=2000000))
    assert calls == []
    with pytest.raises(RuntimeError):b.invoke(call, backend, [dict(content='text')], 'r2', tmp_path, dict(max_new_tokens=10))
    restored = m.TextBudget(tmp_path / 'cost.json', auth)
    assert restored.ledger['charges'][0]['accounted_cost'] > 0
    assert restored.ledger['charges'][0]['status'] == 'reserved_unknown_outcome'


@pytest.mark.parametrize('bad', [float('nan'),float('inf'),True,-1,0])
def test_invalid_monetary_budget_rejected(tmp_path, bad):
    auth = dict(fee_cap=bad, input_rate_per_million=1., output_rate_per_million=1., currency='USD')
    with pytest.raises(ValueError):m.TextBudget(tmp_path / 'cost.json', auth)


def test_source_mutation_during_case_prevents_sealing(setup_case):
    out, case, item, source, freeze, executor = setup_case
    watched = out / 'watched.py'; watched.write_text('before')
    freeze['source_manifest'] = {str(watched): m.sha(watched)}
    def changed(*args):
        answer = executor(*args)
        watched.write_text('after')
        return answer
    with pytest.raises(m.ValidityError):
        m.run_cases(out, [case], {case: item}, source, freeze, {}, {}, 1, changed)
    assert not (out / 'records' / (case + '.json')).exists()


def test_actual_provider_model_change_stops_before_second_call(tmp_path):
    auth = dict(fee_cap=1., input_rate_per_million=1., output_rate_per_million=1., currency='USD')
    b = m.TextBudget(tmp_path / 'cost.json', auth, expected_models=['verified_model'])
    backend = SimpleNamespace(model='deepseek-flash', endpoint='https://api.deepseek.com/chat/completions')
    def changed(*args):
        return SimpleNamespace(model_id='different_model', usage=dict(prompt_tokens=2, completion_tokens=2, total_tokens=4))
    with pytest.raises(m.ValidityError):b.invoke(changed, backend, [dict(content='text')], 'r', tmp_path, dict(max_new_tokens=10))
    assert len(b.ledger['charges']) == 1 and b.ledger['charges'][0]['status'] == 'usage_received'


def test_outgoing_prompt_change_rejected_before_transport(tmp_path):
    auth = dict(fee_cap=1., input_rate_per_million=1., output_rate_per_million=1., currency='USD')
    b = m.TextBudget(tmp_path / 'cost.json', auth, expected_systems=dict(stage2_planning=['validated']))
    backend = SimpleNamespace(model='deepseek-flash', endpoint='https://api.deepseek.com/chat/completions')
    def never(*args): raise AssertionError('changed prompt must not be sent')
    with pytest.raises(m.ValidityError):b.invoke(never, backend, [dict(content='changed')], 'r', tmp_path / 'planning/attempt_01', dict(max_new_tokens=10))
    assert b.ledger['charges'] == []


def test_freeze_identity_binds_config_models_inputs_and_recovery():
    f=dict(status='frozen',frozen_at=1,config_sha256='config',model_identity={'id':'model'},recovery={'attempts':2})
    f['execution_version']=m.freeze_version(f)
    m.assert_freeze(f)
    changed=dict(f,recovery={'attempts':3})
    with pytest.raises(m.ValidityError):m.assert_freeze(changed)
    changed=dict(f,model_identity={'id':'other'})
    with pytest.raises(m.ValidityError):m.assert_freeze(changed)


def test_first10_controller_and_independent_scoring_keep_failed_cases(tmp_path,monkeypatch):
    """Population811 and selected10 here are synthetic unit data in tmp_path, never formal test results."""
    import csv
    import json
    sys.path.insert(0,str(P.parent))
    import score_agentflow_fixed_test as score
    population=['141750_650611001']+['unit_%04d'%i for i in range(810)]
    ids=population[:10]
    (tmp_path/'test.csv').write_text('\n'.join(population)+'\n')
    (tmp_path/'selected_test.csv').write_text('\n'.join(ids)+'\n')
    checkpoint=tmp_path/'unit_checkpoint';checkpoint.write_bytes(b'unit-test-only')
    cp=dict(path=str(checkpoint),sha256=m.sha(checkpoint))
    source=dict(source='/unit/fold0/predictions.csv',source_sha256='a'*64,checkpoint=cp,columns=COLUMNS,
        items=[dict(case_id=c,probabilities=dict.fromkeys(COLUMNS,1/11)) for c in population])
    m.write(tmp_path/'stage1_inputs.json',source)
    m.write(tmp_path/'runtime.frozen.yaml',{})
    m.write(tmp_path/'development_exposure.json',dict(known_development_or_audit_exposed_ids=[ids[0]],scope='synthetic unit exposure'))
    m.write(tmp_path/'protocol.json',dict(denominator=811))
    availability={}
    for c in ids:
        p=tmp_path/'mucosa_preparation/availability'/(c+'.json')
        m.write(p,dict(case_id=c,status='unavailable',reason='synthetic unit missing input'))
        availability[c]=m.sha(p)
    freeze=dict(status='frozen',test_sha256=m.sha(tmp_path/'test.csv'),stage1_sha256=m.sha(tmp_path/'stage1_inputs.json'),
        config_sha256=m.sha(tmp_path/'runtime.frozen.yaml'),exposure_sha256=m.sha(tmp_path/'development_exposure.json'),protocol_sha256=m.sha(tmp_path/'protocol.json'),
        source_manifest={},checkpoint=cp,availability_sha256=availability,stage1_source=source['source'],
        recovery=dict(max_model_attempts_per_case=2),model_identity={},B_system='B',provider_response_models=[],api_system_prompts_by_phase={},scope=dict(selected_count=10,selected_test_sha256=m.sha(tmp_path/'selected_test.csv')))
    freeze['execution_version']=m.freeze_version(freeze)
    m.write(tmp_path/'execution_freeze.json',freeze)
    m.write(tmp_path/'validation_gate.json',dict(status='passed_fallback_boundary_only',config_sha256=freeze['config_sha256']))
    m.write(tmp_path/'batch_authorization.json',dict(scope='fixed_first10_text_only',case_ids=ids,authorization_reference='synthetic unit only',fee_cap=1.,currency='USD',input_rate_per_million=1.,output_rate_per_million=1.))
    loaded=m.verify_startup(tmp_path)
    assert loaded[0]==ids and loaded[-1]=={}
    def never(*args):raise AssertionError('unit unavailable inputs must never call a model')
    done={}
    m.run_cases(tmp_path,ids,{v['case_id']:v for v in source['items']},source,freeze,{},done,10,never)
    assert len(done)==10 and all(r['mil_fallback'] for r in done.values())
    assert m.aggregate(done)['API_attempts']==0
    # A second controller pass has no new attempts or executions.
    m.run_cases(tmp_path,ids,{v['case_id']:v for v in source['items']},source,freeze,{},done,10,never)
    assert sum(len(list((tmp_path/'cases'/c).glob('attempt_*'))) for c in ids)==10
    truth=tmp_path/'unit_ready.csv'
    with truth.open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['slide_id','label_value'])
        writer.writerows((c,0 if i%2 else 1) for i,c in enumerate(ids))
    m.write(tmp_path/'split_manifest.json',dict(evidence=[dict(path=str(truth),sha256=m.sha(truth))]))
    original=score.compare
    monkeypatch.setattr(score,'compare',lambda *args:original(*args,resamples=100))
    result=score.score_run(tmp_path,truth)
    assert result['primary_seven']['agentflow']['denominator']==10
    assert result['secondary_eleven']['agentflow']['denominator']==10
    assert result['sensitivity_seven']['agentflow']['denominator']==9
    assert result['operational_metrics']['mil_fallback']==10
    assert result['operational_metrics']['unavailable']==0
    assert (tmp_path/'scoring/paired_cases.csv').exists()
    assert (tmp_path/'scoring/scoring_manifest.json').exists()


def test_command_line_rejects_any_batch_beyond_first10(tmp_path):
    result=subprocess.run([sys.executable,str(P),str(tmp_path),'--limit','50'],capture_output=True,text=True)
    assert result.returncode==2 and 'invalid choice' in result.stderr
    assert not (tmp_path/'runner.lock').exists()
