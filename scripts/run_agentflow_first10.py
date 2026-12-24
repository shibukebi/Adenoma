"""Complete only the original test prefix10 and its audit UI. No later batch exists."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from run_agentflow_fixed_test import read,write,sha,run_lock,committed_records


def environment():
    return dict(os.environ,PYTHONPATH=str(ROOT/'src'),OMP_NUM_THREADS='4',
                LD_LIBRARY_PATH='/data1/yuexin/.conda/envs/patho-r1/lib/python3.10/site-packages/nvidia/nvjitlink/lib')


def phase(out,name,**fields):
    records=list((out/'records').glob('*.json'))
    value=dict(scope='original_test_prefix10',phase=name,requested=10,population=811,not_requested=801,
               sealed=len(records),remaining_requested=10-len(records),observed_at=time.time(),**fields)
    write(out/'status.json',value)
    print(json.dumps(value,ensure_ascii=False),flush=True)
    try:
        from render_agentflow_fixed_test_audit import render_run
        render_run(out,only_case='__index_only__')
    except Exception as exc:write(out/'audit_status_render_error.json',dict(error=str(exc)))


def prepare_inputs(out,source,unit):
    ids=(out/'selected_test.csv').read_text().splitlines()
    while True:
        active=subprocess.run(['systemctl','--user','is-active','--quiet',unit]).returncode==0
        count=sum((source/'availability'/(case+'.json')).is_file() for case in ids)
        phase(out,'waiting_selected_input_preparation',prepared_records=count,preparation_unit=unit,preparation_live=active)
        if not active:
            if count!=10:raise RuntimeError('input preparation ended without10 terminal records; no model call started')
            break
        time.sleep(15)
    destination=out/'mucosa_preparation/availability';destination.mkdir(parents=True,exist_ok=True)
    for case in ids:
        path=source/'availability'/(case+'.json');record=read(path)
        if record['case_id']!=case:raise ValueError('input preparation identity mismatch')
        record.update(source_availability_record=str(path),source_availability_sha256=sha(path),preparation_attempts=[])
        for file in sorted((source/'cases'/case).glob('attempt_*/attempt.json')):
            record['preparation_attempts'].append(dict(record=read(file),attempt_meta_path=str(file),
                log_path=str(file.parent/'execution.log'),mucosa_manifest=str(file.parent/'mucosa/manifest.json')))
        dest=destination/(case+'.json')
        if dest.exists():
            if read(dest)!=record:raise ValueError('prepared input record changed; preserve previous version')
        else:write(dest,record)


@contextmanager
def local_conch(out,logdir,env):
    logdir.mkdir(parents=True,exist_ok=True)
    with (logdir/'conch.log').open('a') as log:
        child=subprocess.Popen([sys.executable,str(ROOT/'scripts/conch_roi_server.py'),'--port','18210','--device','cpu'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(60):
                if child.poll() is not None:raise RuntimeError('dedicated CONCH exited; no model work continued')
                try:
                    with urllib.request.urlopen('http://127.0.0.1:18210/docs',timeout=2) as response:
                        if response.status==200:break
                except Exception:pass
                time.sleep(5)
            else:raise RuntimeError('dedicated CONCH startup timeout')
            yield
        finally:
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:child.kill();child.wait()


def free_gpu_and_port():
    import socket
    result=subprocess.run(['nvidia-smi','--id=2','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    if int(result.stdout.strip())<21504:raise RuntimeError('GPU2 is occupied; no external task is stopped')
    with socket.socket() as sock:sock.bind(('127.0.0.1',18210))


def command(arguments,logpath,env):
    with Path(logpath).open('a') as log:
        result=subprocess.run([sys.executable]+list(map(str,arguments)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('child failed (%d), see %s'%(result.returncode,logpath))


def validate(out,env):
    from audit_agentflow_fixed_test import audit_validation
    val=out/'validation_v2'
    if (val/'validation_audit.json').exists():return read(val/'validation_audit.json')
    if (val/'execution_failure.json').exists():raise RuntimeError('validation failed; preserve attempt and require a new technical version')
    phase(out,'real_validation_before_test',case_id='141681_668128003',validation_not_part_of_test10=True)
    if not (val/'result.json').exists():
        free_gpu_and_port()
        with local_conch(out,val,env):command([val/'run_experiment.py'],val/'execution.log',env)
    return audit_validation(out,'validation_v2')


def run(out,source,unit):
    env=environment()
    with (out/'coordinator.lock').open('a+') as lock:
        import fcntl
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'scoring/scoring_manifest.json').exists() and read(out/'scoring/scoring_manifest.json')['complete']:
            from score_agentflow_fixed_test import inference_seal_gate
            selected,committed,frozen=inference_seal_gate(out)
            manifest=read(out/'scoring/scoring_manifest.json')
            if manifest['execution_version']!=frozen['execution_version'] or manifest['sealed_record_hashes']!={c:committed[c]['seal_sha256'] for c in selected}:raise ValueError('scoring manifest does not match the10 sealed predictions')
            phase(out,'predictions_already_complete_rendering_only')
        else:
            prepare_inputs(out,source,unit)
            validate(out,env)
            from audit_agentflow_fixed_test import freeze_run
            if not (out/'execution_freeze.json').exists():freeze_run(out,'validation_v2')
            freeze=read(out/'execution_freeze.json');ids=(out/'selected_test.csv').read_text().splitlines()
            records=committed_records(out,ids,freeze['execution_version'])
            if len(records)<10:
                phase(out,'executing_first10_only')
                free_gpu_and_port()
                startup=out/'startup'/('attempt_'+str(time.time_ns()));startup.mkdir(parents=True)
                resource_log=(startup/'resource_sampler.log').open('w')
                sampler=subprocess.Popen([sys.executable,str(ROOT/'scripts/sample_agentflow_resources.py'),str(out/'resources.jsonl')],cwd=ROOT,env=env,stdout=resource_log,stderr=subprocess.STDOUT)
                try:
                    with local_conch(out,startup,env):command([ROOT/'scripts/run_agentflow_fixed_test.py',out,'--limit','10','--auto-batches'],startup/'execution.log',env)
                finally:
                    if sampler.poll() is None:sampler.terminate();sampler.wait(timeout=20)
                    resource_log.close()
                records=committed_records(out,ids,freeze['execution_version'])
            if len(records)!=10:raise RuntimeError('first10 not fully sealed; do not score or claim completion')
            phase(out,'scoring_sealed_first10_only')
            split=read(out/'split_manifest.json')
            truth=next(e['path'] for e in split['evidence'] if 'ready' in Path(e['path']).name and e['path'].endswith('.csv'))
            command([ROOT/'scripts/score_agentflow_fixed_test.py',out,'--truth-ready-csv',truth],out/'scoring.log',env)
        phase(out,'rendering_complete_audit_interface')
        command([ROOT/'scripts/render_agentflow_fixed_test_audit.py',out],out/'audit_render.log',env)
        phase(out,'predictions_complete_browser_audit_pending',sealed_count=10,automatic_followup_batches=False)
        # Browser acceptance is a separate local read-only check; its absence is never called completion.
        browser_python=Path('/tmp/agentflow_ui_checks_20261210_py310/bin/python')
        if browser_python.is_file():
            browser_env=dict(env,PLAYWRIGHT_BROWSERS_PATH='/tmp/agentflow_ui_checks_20261210_py310/browsers',PLAYWRIGHT_HOST_PLATFORM_OVERRIDE='ubuntu20.04-x64')
            with (out/'audit_browser.log').open('a') as log:
                checked=subprocess.run([str(browser_python),str(ROOT/'scripts/check_agentflow_audit_browser.py'),str(out)],cwd=ROOT,env=browser_env,stdout=log,stderr=subprocess.STDOUT)
            if checked.returncode:raise RuntimeError('predictions sealed but browser audit failed; repair presentation without model rerun')
            phase(out,'completed_first10_and_full_audit',automatic_followup_batches=False)
            command([ROOT/'scripts/render_agentflow_fixed_test_audit.py',out],out/'audit_render.log',env)
        else:raise RuntimeError('predictions complete; isolated browser check environment missing')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    parser.add_argument('--preparation-source',type=Path,required=True)
    parser.add_argument('--preparation-unit',required=True)
    args=parser.parse_args();out=args.output.resolve()
    try:run(out,args.preparation_source.resolve(),args.preparation_unit)
    except Exception as exc:
        phase(out,'stopped_with_preserved_artifacts',error=str(exc))
        raise


if __name__=='__main__':main()
