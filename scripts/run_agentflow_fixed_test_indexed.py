"""Candidate equivalent execution entry. Explicit version-switch authorization required.

This file is not used by the currently frozen v1 run. The inference YAML,
models, prompts, thresholds and consumption outputs remain unchanged; only
normalizer candidate enumeration is replaced after equivalence verification.
"""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def enable_equivalent_normalizer():
    from adenoma_agent.agentflow.runtime import factory
    from adenoma_agent.agentflow.stages.stage5_evidence.normalization_indexed import IndexedEvidenceNormalizer
    original=factory.build_runtime
    def build(*args,**kwargs):
        runtime,cropper=original(*args,**kwargs)
        previous=runtime.stage5.engine.normalizer
        runtime.stage5.engine.normalizer=IndexedEvidenceNormalizer(
            overlap_correlation_iou=previous.overlap_correlation_iou,
            minimum_correlated_independence=previous.minimum_correlated_independence)
        return runtime,cropper
    factory.build_runtime=build


def enable_parent_attempt_accounting(out, base):
    """Keep prior interrupted calls, costs and allowance visible; never rewrite v1."""
    from copy import deepcopy
    import time
    lineage=json.loads((out/'execution_lineage.json').read_text())
    original=base.execute_case
    def execute(output,case,item,source,freeze,config,executor=None):
        prior=lineage.get('cases',{}).get(case)
        count=prior.get('model_attempt_count',0) if prior else 0
        adjusted=deepcopy(freeze)
        adjusted['recovery']['max_model_attempts_per_case']-=count
        if adjusted['recovery']['max_model_attempts_per_case']<0:raise base.ValidityError('inherited attempt allowance exceeded')
        record=original(output,case,item,source,adjusted,config,executor)
        if not prior:return record
        parent_dir=Path(prior['case_directory'])
        old=base.attempt_statistics(parent_dir)
        base.validate_observer_audits(old,freeze)
        stats=record['statistics']
        for key in ('http_attempts','http_responses','http_failures','api_elapsed_seconds','new_VLM_calls','vlm_failures'):
            stats[key]+=old[key]
        for key in stats['tokens_known']:stats['tokens_known'][key]+=old['tokens_known'][key]
        stats['usage_complete']=stats['usage_complete'] and old['usage_complete']
        for key in ('calls_by_phase','intermediate_failures_by_phase'):
            for name,value in old[key].items():stats[key][name]=stats[key].get(name,0)+value
        for name,values in old.get('api_system_prompts_by_phase',{}).items():
            stats.setdefault('api_system_prompts_by_phase',{}).setdefault(name,[]).extend(values)
        for key in ('vm_latency_seconds','audit_boundaries','actual_model_ids'):
            stats[key]=old[key]+stats[key]
        for name,value in old.get('request_attempt_groups',{}).items():
            stats['request_attempt_groups']['inherited_v1/'+name]=value
        ledger=base.read(out/'cost_ledger.json')
        old_charges=[c for c in ledger['charges'] if Path(c['directory']).resolve().is_relative_to(parent_dir.resolve())]
        record['cost_accounted']+=sum(c['accounted_cost'] for c in old_charges)
        record['cost_accounting_complete']=record['cost_accounting_complete'] and all(c['status']=='usage_received' for c in old_charges)
        record['current_version_case_attempt_count']=record['case_attempt_count']
        record['case_attempt_count']+=count
        record['prior_interrupted_model_attempt_count']=count
        record['elapsed_seconds_known']+=prior['known_wall_seconds_before_switch']
        record['elapsed_wall_seconds']=time.time()-prior['first_attempt_started_at']
        record['execution_lineage']=prior
        record['failures'].insert(0,dict(stage='controller_interruption',error='v1 interrupted after explicit approval of an equivalent implementation version; original artifacts retained',source=prior['case_directory']))
        if record['completion_status']=='completed':record['completion_status']='partial_failure'
        return record
    base.execute_case=execute


def main():
    if len(sys.argv)<2:raise SystemExit('output directory required')
    out=Path(sys.argv[1]).resolve()
    permit=out/'optimization_authorization.json'
    if not permit.is_file():raise SystemExit('No authorized execution-version switch; current frozen v1 is not modified')
    approval=json.loads(permit.read_text())
    if approval.get('scope')!='normalizer_candidate_index_equivalent_only' or not approval.get('user_reference'):
        raise SystemExit('Explicit narrow version-switch approval missing')
    freeze=json.loads((out/'execution_freeze.json').read_text())
    if freeze.get('normalization_execution')!='indexed_candidates_equivalent_v1':
        raise SystemExit('new freeze does not bind indexed equivalent implementation')
    enable_equivalent_normalizer()
    import run_agentflow_fixed_test as base
    enable_parent_attempt_accounting(out,base)
    base.main()


if __name__=='__main__':main()
