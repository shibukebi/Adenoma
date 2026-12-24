"""Prepare an explicitly separate equivalent-implementation version; never stops/runs a job."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from run_agentflow_fixed_test import read,write,sha,freeze_version,assert_freeze


def prepare(parent,out):
    parent=Path(parent).resolve();out=Path(out).resolve()
    if out.exists():raise ValueError('new version directory already exists; preserve it')
    if list((parent/'records').glob('*.json')):raise ValueError('prepared transition only applies to0-seal parent; never rerun sealed cases')
    old=read(parent/'execution_freeze.json');assert_freeze(old)
    certificate=read(parent/'normalization_equivalence/real_input_replay.json')
    shadow=read(parent/'normalization_equivalence/full_firstcase_shadow.json')
    if certificate['status']!='passed' or shadow['status']!='passed_offline_shadow':raise ValueError('equivalence proof incomplete')
    out.mkdir()
    for name in ['test.csv','selected_test.csv','split_manifest.json','stage1_inputs.json','development_exposure.json','B_reference.json','runtime.candidate.yaml','runtime.frozen.yaml','pricing_reference.json','protocol.json','scope_request.json','batch_authorization.json']:
        shutil.copyfile(parent/name,out/name)
    shutil.copytree(parent/'mucosa_preparation',out/'mucosa_preparation')
    shutil.copytree(parent/'preflight',out/'preflight')
    (out/'validation_v2').symlink_to(parent/'validation_v2',target_is_directory=True)
    (out/'dependency_probe').symlink_to(parent/'dependency_probe',target_is_directory=True)
    write(out/'status.json',dict(phase='prepared_not_authorized_or_started',requested=10,sealed=0,parent=str(parent),normalization='equivalent candidate index only'))
    write(out/'version_transition_plan.json',dict(parent_run=str(parent),parent_unit='agentflow-first10-eval-20261210-v1.service',parent_execution_version=old['execution_version'],
        requirement='explicit user approval before stopping parent; recheck parent0 seals; no duplicate runner',
        unchanged=['test prefix10','MIL fold0 priors','all model identities','YAML bytes','B actual system/user','generation settings','all thresholds','evidence eligibility/consumption','normalization result and pair order'],
        changed=['computational candidate enumeration implementation','explicit execution-source version'],
        recovery='retain parent raw attempt, count its consumed model attempt toward original2 allowance, carry all prior costs/calls/timing; fresh permitted retry only, no until-success reruns',
        certificate_files=[str(parent/'normalization_equivalence/real_input_replay.json'),str(parent/'normalization_equivalence/full_firstcase_shadow.json')],
        candidate_entry='scripts/run_agentflow_first10_indexed.py',old_run_changed=False,activation_command='python scripts/prepare_agentflow_indexed_version.py finalize PARENT NEW --approval-reference ACTUAL_USER_REPLY'))


def finalize(parent,out,reference):
    import subprocess
    parent=Path(parent).resolve();out=Path(out).resolve()
    if not reference.strip():raise ValueError('actual explicit version-switch approval required')
    if (out/'execution_freeze.json').exists():raise ValueError('new execution freeze exists; no overwrite')
    state=subprocess.run(['systemctl','--user','show','agentflow-first10-eval-20261210-v1.service','-p','ActiveState','--value'],capture_output=True,text=True).stdout.strip()
    if state in ('active','activating','deactivating'):raise ValueError('parent still active; do not start another runner')
    if list((parent/'records').glob('*.json')):raise ValueError('parent now has seals; prepared0-seal transition must not rerun them')
    old=read(parent/'execution_freeze.json');assert_freeze(old)
    lineage=dict(parent_run=str(parent),parent_unit='agentflow-first10-eval-20261210-v1.service',parent_execution_version=old['execution_version'],cases={})
    stopped=time.time()
    for case_dir in (parent/'cases').iterdir():
        if not case_dir.is_dir():continue
        attempts=sorted(case_dir.glob('attempt_*'))
        if not attempts:continue
        times=[read(a/'controller_attempt.json')['started_at'] for a in attempts]
        lineage['cases'][case_dir.name]=dict(parent_execution_version=old['execution_version'],case_directory=str(case_dir),legacy_attempt_directories=list(map(str,attempts)),
            model_attempt_count=len(attempts),first_attempt_started_at=min(times),stop_observed_at=stopped,known_wall_seconds_before_switch=stopped-min(times),reason='explicitly authorized equivalent-implementation transition; parent raw data immutable')
    write(out/'execution_lineage.json',lineage)
    if (parent/'cost_ledger.json').exists():shutil.copyfile(parent/'cost_ledger.json',out/'cost_ledger.json')
    if (parent/'resources.jsonl').exists():shutil.copyfile(parent/'resources.jsonl',out/'resources.jsonl')
    write(out/'optimization_authorization.json',dict(scope='normalizer_candidate_index_equivalent_only',user_reference=reference,prior_results_not_rerun=True,models_prompts_thresholds_and_consumption_unchanged=True))
    freeze=dict(old)
    freeze.update(frozen_at=time.time(),normalization_execution='indexed_candidates_equivalent_v1',
        implementation_equivalence_certificate=dict(source=str(parent/'normalization_equivalence/real_input_replay.json'),sha256=sha(parent/'normalization_equivalence/real_input_replay.json')),
        full_input_shadow_certificate=dict(source=str(parent/'normalization_equivalence/full_firstcase_shadow.json'),sha256=sha(parent/'normalization_equivalence/full_firstcase_shadow.json')),
        execution_lineage_sha256=sha(out/'execution_lineage.json'),inherited_interrupted_attempts_count_toward_original_allowance=True,
        real_validation_boundary='original complete real val plus exact offline normalizer equivalence; no claim of new neural val execution for implementation replacement')
    sources=dict(old['source_manifest'])
    sources.pop(str(parent/'launch_fixed_test.sh'),None)
    for path in [ROOT/'src/adenoma_agent/agentflow/stages/stage5_evidence/normalization_indexed.py',ROOT/'scripts/run_agentflow_fixed_test_indexed.py',ROOT/'scripts/run_agentflow_first10_indexed.py',Path(__file__).resolve()]:sources[str(path)]=sha(path)
    freeze['source_manifest']=sources
    freeze['execution_version']=freeze_version(freeze)
    write(out/'execution_freeze.json',freeze)
    gate=read(parent/'validation_gate.json');gate.update(implementation_equivalence_certificate=freeze['implementation_equivalence_certificate'],implementation_replacement_real_neural_validation=False)
    write(out/'validation_gate.json',gate)
    snapshot=out/'execution_source_snapshot'
    for name in sources:
        path=Path(name)
        if path.is_relative_to(ROOT):
            target=snapshot/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','finalize'));p.add_argument('parent',type=Path);p.add_argument('output',type=Path);p.add_argument('--approval-reference',default='');a=p.parse_args()
    if a.action=='prepare':prepare(a.parent,a.output)
    else:finalize(a.parent,a.output,a.approval_reference)


if __name__=='__main__':main()
