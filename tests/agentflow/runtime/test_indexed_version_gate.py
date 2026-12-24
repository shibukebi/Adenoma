import importlib.util
from pathlib import Path
import subprocess
import sys
import json
import pytest

ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('indexed_entry',ROOT/'scripts/run_agentflow_fixed_test_indexed.py');entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)


def test_candidate_entry_cannot_start_without_explicit_switch_authorization(tmp_path):
    result=subprocess.run([sys.executable,str(ROOT/'scripts/run_agentflow_fixed_test_indexed.py'),str(tmp_path),'--limit','10'],capture_output=True,text=True)
    assert result.returncode!=0 and 'No authorized execution-version switch' in result.stderr
    assert not (tmp_path/'runner.lock').exists()


def test_candidate_coordinator_cannot_start_without_explicit_switch_authorization(tmp_path):
    result=subprocess.run([sys.executable,str(ROOT/'scripts/run_agentflow_first10_indexed.py'),str(tmp_path),'--preparation-source',str(tmp_path),'--preparation-unit','unit-test-not-live'],capture_output=True,text=True)
    assert result.returncode!=0 and 'No user-approved version switch' in result.stderr
    assert not (tmp_path/'coordinator.lock').exists()


def test_inherited_attempts_calls_cost_and_allowance_are_not_reset(tmp_path):
    import run_agentflow_fixed_test as base
    from adenoma_agent.agentflow.stages.stage1_hypothesis.dsmil import DSMIL_CLASS_LABELS
    from adenoma_agent.agentflow.stages.stage5_evidence.global_argmax import prediction
    case='unit_case';parent=tmp_path/'parent'/case;old=parent/'attempt_0001/planning/round_000/attempt_01';old.mkdir(parents=True)
    base.write(old/'http_request.json',dict(endpoint='https://api.deepseek.com/chat/completions',body=dict(model='deepseek-flash',thinking=dict(type='disabled'),messages=[dict(role='system',content='same planner')],max_tokens=12000)))
    base.write(tmp_path/'cost_ledger.json',dict(currency='USD',charges=[dict(directory=str(old),accounted_cost=.05,status='reserved_unknown_outcome')]))
    base.write(tmp_path/'execution_lineage.json',dict(cases={case:dict(case_directory=str(parent),model_attempt_count=1,known_wall_seconds_before_switch=100,first_attempt_started_at=0,legacy_attempt_directories=[str(parent/'attempt_0001')])}))
    probabilities=dict.fromkeys(DSMIL_CLASS_LABELS,1/11)
    p=prediction(dict(status='available',source='mil_only_fallback',probabilities=probabilities),probabilities,source_snapshot='unit')
    template=dict(completion_status='completed',case_attempt_count=1,cost_accounted=0.,cost_accounting_complete=True,elapsed_seconds_known=1.,failures=[],statistics=dict(http_attempts=0,http_responses=0,http_failures=0,api_elapsed_seconds=0.,new_VLM_calls=0,vlm_failures=0,tokens_known=dict(prompt_tokens=0,completion_tokens=0,total_tokens=0),usage_complete=True,calls_by_phase={},intermediate_failures_by_phase={},vm_latency_seconds=[],audit_boundaries=[],actual_model_ids=[],request_attempt_groups={}),research_prediction=p)
    received=[];original=base.execute_case
    def fake(*args):received.append(args[4]['recovery']['max_model_attempts_per_case']);return template
    base.execute_case=fake
    try:
        entry.enable_parent_attempt_accounting(tmp_path,base)
        r=base.execute_case(tmp_path,case,{}, {},dict(recovery=dict(max_model_attempts_per_case=2),provider_response_models=[],api_system_prompts_by_phase=dict(stage2_planning=['same planner'])),{})
        assert received==[1] and r['case_attempt_count']==2 and r['prior_interrupted_model_attempt_count']==1
        assert r['statistics']['http_attempts']==1 and r['cost_accounted']==.05
        assert not r['cost_accounting_complete'] and not r['statistics']['usage_complete']
        assert r['elapsed_seconds_known']==101 and r['completion_status']=='partial_failure'
    finally:base.execute_case=original
