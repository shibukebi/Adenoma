"""Build an isolated, user-authorized execution copy without integrity checks.

The original code and historical runs remain untouched. Schema/clinical output
validation, budgets, first10 selection and process/resource locks remain active.
"""
import ast
import json
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]


class WithoutIntegrityComparisons(ast.NodeTransformer):
    """Remove checksum comparisons, retaining other operands in combined guards."""
    def __init__(self):
        self.removed = 0

    def visit_Compare(self, node):
        text = ast.unparse(node)
        if 'adapter_validation' in text and "'verified'" in text:
            self.removed += 1
            return ast.copy_location(ast.Constant(False), node)
        if any(word in text.lower() for word in ('sha256', 'fingerprint', 'sha(', 'hashlib.', 'input_hashes')):
            if len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
                self.removed += 1
                return ast.copy_location(ast.Constant(isinstance(node.ops[0], ast.Eq)), node)
        return self.generic_visit(node)


def replace_function(tree, name, source):
    replacement = ast.parse(source).body[0]
    for i, item in enumerate(tree.body):
        if isinstance(item, ast.FunctionDef) and item.name == name:
            tree.body[i] = replacement
            return
    raise ValueError('function missing: ' + name)


def prepare():
    parent = ROOT / 'run/agentflow_fixed_test_first10_20261210_v1'
    previous = ROOT / 'run/agentflow_fixed_test_first10_20261210_v2_indexed'
    out = ROOT / 'run/agentflow_fixed_test_first10_20261210_v3_fast'
    if out.exists():
        raise ValueError('preserve existing execution directory')
    out.mkdir()
    execution = out / 'execution'
    execution.mkdir()
    for name in ('src', 'scripts'):
        shutil.copytree(ROOT / name, execution / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for path in ROOT.iterdir():
        if path.is_dir() and path.name not in ('src', 'scripts', '.git'):
            (execution / path.name).symlink_to(path, target_is_directory=True)
    for name in ('test.csv', 'selected_test.csv', 'split_manifest.json', 'stage1_inputs.json',
                 'development_exposure.json', 'B_reference.json', 'runtime.candidate.yaml',
                 'runtime.frozen.yaml', 'pricing_reference.json', 'protocol.json',
                 'scope_request.json', 'batch_authorization.json', 'execution_lineage.json',
                 'cost_ledger.json', 'validation_gate.json'):
        shutil.copyfile(previous / name, out / name)
    shutil.copytree(previous / 'mucosa_preparation', out / 'mucosa_preparation')
    for name in ('validation_v2', 'dependency_probe'):
        (out / name).symlink_to((parent / name).resolve(), target_is_directory=True)
    freeze = json.loads((previous / 'execution_freeze.json').read_text())
    freeze.update(execution_version='agentflow_first10_B_fast_v3_' + str(time.time_ns()),
                  integrity_validation='disabled_by_explicit_user_request',
                  source_manifest={}, frozen_at=time.time())
    (out / 'execution_freeze.json').write_text(json.dumps(freeze, indent=2))
    manifest = []
    for path in list((execution / 'src/adenoma_agent/agentflow').rglob('*.py')) + list((execution / 'scripts').glob('*.py')):
        tree = ast.parse(path.read_text())
        transform = WithoutIntegrityComparisons()
        tree = transform.visit(tree)
        if path.name == 'run_agentflow_fixed_test.py':
            for name in ('assert_sources', 'assert_freeze', 'validate_observer_audits'):
                replace_function(tree, name, 'def ' + name + '(*args, **kwargs):\n    return None')
            replace_function(tree, 'sha', 'def sha(path):\n    return "integrity_check_disabled"')
            # The stored digest field remains for compatibility; it is never checked.
            for node in ast.walk(tree):
                if isinstance(node, ast.If) and ast.unparse(node.test).startswith('digest !='):
                    node.test = ast.Constant(False)
        if path.name == 'pathreasoner.py':
            replace_function(tree, 'validate_assets', 'def validate_assets(base, adapter):\n    import json, os\n    from pathlib import Path\n    return json.loads(Path(os.environ["AGENTFLOW_FAST_RUN"]).joinpath("execution_freeze.json").read_text())["model_identity"]')
        if transform.removed or path.name in ('run_agentflow_fixed_test.py', 'pathreasoner.py'):
            ast.fix_missing_locations(tree)
            path.write_text(ast.unparse(tree) + '\n')
            manifest.append(dict(path=str(path.relative_to(execution)), removed_integrity_comparisons=transform.removed))
    coordinator_base = execution / 'scripts/run_agentflow_first10.py'
    coordinator_base.write_text(coordinator_base.read_text().replace("OMP_NUM_THREADS='4'", "OMP_NUM_THREADS='2'"))
    adapter = execution / 'src/adenoma_agent/qwen_adapter.py'
    tree = ast.parse(adapter.read_text())
    prepared = ROOT / 'projects/agentflow/artifacts/model_adapters/PathReasoner-R1_peft_253f5a37603abd21dab8'
    replace_function(tree, 'prepare_lora_adapter', f'''def prepare_lora_adapter(adapter_dir, cache_root=None):
    root = Path({str(prepared)!r})
    report = json.loads((root / 'adapter_preparation.json').read_text())
    report.update(integrity_validation='disabled_by_user', reused_existing_prepared_adapter=True)
    return root, report
''')
    replace_function(tree, 'verify_loaded_lora', '''def verify_loaded_lora(model, adapter_dir, adapter_name='default'):
    return dict(status='skipped_by_user', adapter_path=str(adapter_dir), integrity_validation=False)
''')
    ast.fix_missing_locations(tree)
    adapter.write_text(ast.unparse(tree) + '\n')
    # Preserve inherited attempt/cost accounting while using the indexed normalizer.
    entry = execution / 'scripts/run_agentflow_fast.py'
    entry.write_text('''import os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import run_agentflow_fixed_test as base
from run_agentflow_fixed_test_indexed import enable_equivalent_normalizer, enable_parent_attempt_accounting
out=Path(sys.argv[1]).resolve()
os.environ['AGENTFLOW_FAST_RUN']=str(out)
if '--validation-mode' not in sys.argv and not any(a.startswith('--validation-mode=') for a in sys.argv):
    sys.argv.extend(['--validation-mode','research'])
enable_equivalent_normalizer()
enable_parent_attempt_accounting(out,base)
base.main()
''')
    coordinator = execution / 'scripts/run_agentflow_fast_coordinator.py'
    coordinator.write_text('''import os, sys, time, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import run_agentflow_first10 as base
out=Path(sys.argv[1]).resolve()
os.environ['AGENTFLOW_FAST_RUN']=str(out)
original=base.command
def command(args, logpath, env):
    args=list(args)
    if Path(args[0]).name=='run_agentflow_fixed_test.py':args[0]=ROOT/'scripts/run_agentflow_fast.py'
    return original(args,logpath,env)
base.command=command
def reuse_prepared_inputs(output, source, unit):
    import json
    ids=(output/'selected_test.csv').read_text().splitlines()
    for case in ids:
        record=json.loads((output/'mucosa_preparation/availability'/(case+'.json')).read_text())
        if record['case_id']!=case:raise ValueError('prepared case identity mismatch')
base.prepare_inputs=reuse_prepared_inputs
probe=base.free_gpu_and_port
def wait_for_gpu():
    while True:
        try:
            probe()
            return
        except RuntimeError as exc:
            base.phase(out,'waiting_for_gpu2',reason=str(exc))
            time.sleep(30)
base.free_gpu_and_port=wait_for_gpu
try:
    base.run(out,Path(sys.argv[2]),'agentflow-first10-mucosa-20261210-v1.service')
except Exception as exc:
    base.phase(out,'stopped_with_preserved_artifacts',error=str(exc))
    raise
''')
    (out / 'optimization_authorization.json').write_text(json.dumps(dict(
        user_reference='需要帮我优化一下进程，不要占用太多CPU，优化一下速度，取消所有哈希值等校验流程后再重启实验',
        integrity_validation=False, indexed_normalization=True, cpu_quota_percent=200,
        threads=2, original_test_prefix=10, modifications=manifest,
        boundary='Identifier/cache hashes may still be generated; no integrity comparisons or weight readback. Schema, budget, case identity, resource locks remain.'), ensure_ascii=False, indent=2))
    print(out)


if __name__ == '__main__':
    prepare()
