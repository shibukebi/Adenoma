"""Continue the existing first10 run using independently managed GPU services."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import run_agentflow_first10 as base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--preparation-source', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    os.environ['AGENTFLOW_FAST_RUN'] = str(out)
    os.environ['AGENTFLOW_PATHREASONER_URL'] = 'http://127.0.0.1:18211'
    os.environ['AGENTFLOW_CONCH_HIERARCHICAL_URL'] = 'http://127.0.0.1:18210'
    command = base.command

    def resident_command(arguments, logpath, env):
        arguments = list(arguments)
        if Path(arguments[0]).name == 'run_agentflow_fixed_test.py':
            arguments[0] = ROOT / 'scripts/run_agentflow_fast.py'
        return command(arguments, logpath, env)

    def ready():
        for endpoint in (os.environ['AGENTFLOW_PATHREASONER_URL'], os.environ['AGENTFLOW_CONCH_HIERARCHICAL_URL']):
            with urlopen(endpoint + '/health', timeout=5) as response:
                if json.load(response)['status'] != 'ready':
                    raise RuntimeError('Resident service is not ready: ' + endpoint)

    @contextmanager
    def existing_conch(*args):
        ready()
        yield

    def reuse_prepared_inputs(output, source, unit):
        ids = (output / 'selected_test.csv').read_text().splitlines()
        for case in ids:
            record = base.read(output / 'mucosa_preparation/availability' / (case + '.json'))
            if record['case_id'] != case:
                raise ValueError('prepared case identity mismatch')

    base.command = resident_command
    base.free_gpu_and_port = ready
    base.local_conch = existing_conch
    base.prepare_inputs = reuse_prepared_inputs
    try:
        base.run(out, args.preparation_source.resolve(), 'agentflow-first10-mucosa-20261210-v1.service')
    except Exception as exc:
        base.phase(out, 'stopped_with_preserved_artifacts', error=str(exc))
        raise


if __name__ == '__main__':
    main()
