"""Prepared v2 coordinator; explicit approval and stopped-parent proof are mandatory."""
import argparse
import json
import subprocess
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--preparation-source',type=Path,required=True);p.add_argument('--preparation-unit',required=True);a=p.parse_args();out=a.output.resolve()
    permit=out/'optimization_authorization.json'
    if not permit.exists():raise SystemExit('No user-approved version switch; no model/client initialized')
    approval=json.loads(permit.read_text())
    if approval.get('scope')!='normalizer_candidate_index_equivalent_only' or not approval.get('user_reference'):raise SystemExit('narrow version-switch approval missing')
    lineage=json.loads((out/'execution_lineage.json').read_text());parent=Path(lineage['parent_run'])
    state=subprocess.run(['systemctl','--user','show',lineage['parent_unit'],'-p','ActiveState','--value'],capture_output=True,text=True).stdout.strip()
    if state in ('active','activating','deactivating'):raise SystemExit('v1 still active; refuse a second runner')
    if list((parent/'records').glob('*.json')):raise SystemExit('parent has sealed cases; do not rerun them under prepared0-seal transition')
    import run_agentflow_first10 as coordinator
    original=coordinator.command
    def command(arguments,logpath,env):
        arguments=list(arguments)
        if Path(arguments[0]).name=='run_agentflow_fixed_test.py':arguments[0]=ROOT/'scripts/run_agentflow_fixed_test_indexed.py'
        return original(arguments,logpath,env)
    coordinator.command=command
    coordinator.run(out,a.preparation_source.resolve(),a.preparation_unit)


if __name__=='__main__':main()
