"""Run the frozen, truth-free balanced22 inputs through the formal runtime."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from adenoma_agent.agentflow.stages.stage0_preprocessing.pipeline import read, write, sha


def freeze(out, inputs, final_max_tokens):
    out.mkdir(parents=True, exist_ok=False)
    paths = list((ROOT / 'src/adenoma_agent').rglob('*.py'))
    paths += list((ROOT / 'projects/agentflow/prompts').glob('*.md'))
    paths += list((ROOT / 'configs/agentflow').glob('*.yaml'))
    paths += [p for p in (ROOT / 'configs/agentflow').glob('*.json')]
    paths += list((ROOT / 'docs/model/contracts/schemas').glob('*.json'))
    paths += [Path(__file__).resolve(), ROOT / 'scripts/agentflow_pathreasoner_single_runner.py',
              ROOT / 'scripts/agentflow_pathreasoner_server.py', ROOT / 'scripts/conch_roi_server.py',
              ROOT / 'scripts/run_mucosa_extractor.py']
    hashes = {}
    for path in paths:
        relative = path.relative_to(ROOT)
        target = out / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        hashes[str(relative)] = sha(path)
    shutil.copyfile(inputs, out / 'inference_inputs.json')
    import yaml
    config = yaml.safe_load((ROOT / 'configs/agentflow/runtime_v2.yaml').read_text())
    config['stage5_chief']['explanation_max_new_tokens'] = final_max_tokens
    (out / 'runtime.frozen.yaml').write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    import requests
    health = {name: requests.get(url + '/health', timeout=10).json() for name, url in
              [('conch_gpu2', 'http://127.0.0.1:18210'), ('vlm_gpu4', 'http://127.0.0.1:18211')]}
    assert health['conch_gpu2']['cuda_visible_devices'] == '2'
    assert health['vlm_gpu4']['cuda_visible_devices'] == '4'
    assert 'mcq_roi_context_v1' in health['vlm_gpu4']['input_modes']
    records = read(out / 'inference_inputs.json')
    assert len(records) == len({r['case_id'] for r in records}) == 22
    write(out / 'execution_freeze.json', dict(created_at=time.time(), source_hashes=hashes,
          inference_sha256=sha(out / 'inference_inputs.json'), services=health,
          runtime_sha256=sha(out / 'runtime.frozen.yaml'), final_max_tokens=final_max_tokens,
          batch_sizes=[2, 20], truth_read_by_inference=False, added_validators=False,
          option_order_control=False, automatic_case_retry=False))


def verify(out):
    frozen = read(out / 'execution_freeze.json')
    changed = [p for p, h in frozen['source_hashes'].items() if sha(ROOT / p) != h]
    if changed:
        raise RuntimeError('Frozen execution source changed: ' + ', '.join(changed))
    if sha(out / 'inference_inputs.json') != frozen['inference_sha256']:
        raise RuntimeError('Inference input changed')
    if sha(out / 'runtime.frozen.yaml') != frozen['runtime_sha256']:
        raise RuntimeError('Resolved runtime configuration changed')


def execute(out, row, preparation_source=None):
    from adenoma_agent.agentflow.runtime.factory import build_runtime, read_runtime_config
    case = row['case_id']
    dest = out / 'cases' / case
    dest.mkdir(parents=True, exist_ok=False)
    started = time.time()
    record = dict(case_id=case, order=row['order'], started_at=started, status='running')
    write(dest / 'controller.json', record)
    cropper = None
    try:
        mucosa = dest / 'mucosa'
        command = [sys.executable, str(ROOT / 'scripts/run_mucosa_extractor.py'),
                   '--wsi', row['wsi_path'], '--output-dir', str(mucosa),
                   '--preprocessing-input', 'uni_features', '--batch-size', '64', '--skip-qc-panel']
        prepared = preparation_source / 'cases' / case / 'mucosa' if preparation_source else None
        if prepared and (prepared / 'manifest.json').is_file():
            prepared = prepared.resolve()
            mucosa.mkdir()
            for child in prepared.iterdir():
                if child.name not in ('manifest.json', 'stage0'):
                    (mucosa / child.name).symlink_to(child, target_is_directory=child.is_dir())
            manifest = read(prepared / 'manifest.json')
            manifest['files']['five_x_patch_manifest'] = str(mucosa / 'five_x_patch_manifest.jsonl')
            write(mucosa / 'manifest.json', manifest)
            sources = [prepared/'manifest.json', prepared/'five_x_patch_manifest.jsonl', prepared/'tile_index.jsonl']
            sources += [Path(s['maps']) for s in manifest['slides']]
            write(dest / 'preparation_command.json', dict(reuse_verified_preparation=str(prepared),
                  input_hashes={str(p):sha(p) for p in sources}))
        else:
            write(dest / 'preparation_command.json', command)
            with (dest / 'preparation.log').open('w') as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        actual_features = read(mucosa / 'manifest.json')['input']['uni_feature_files']
        if [str(Path(p).resolve()) for p in actual_features] != [str(Path(row['uni_20x']).resolve())]:
            raise ValueError('Mucosa used different UNI features from the frozen input')
        # Reuse the audited dedup bytes without invoking a new selection model.
        cache = mucosa / 'stage0'
        cache.mkdir(exist_ok=True)
        for name in ['serial_section_dedup.json', 'kept_tissue_mask.npy']:
            source = Path(row['stage0_cache']) / name
            if (cache / name).exists():
                if sha(cache / name) != sha(source):
                    raise ValueError('Prepared Stage 0 cache differs')
            else:
                shutil.copyfile(source, cache / name)
        write(dest / 'stage0_reuse.json', dict(source=row['stage0_cache'],
              hashes={name: sha(cache / name) for name in ['serial_section_dedup.json', 'kept_tissue_mask.npy']},
              uni_20x=row['uni_20x'], new_dedup_model_calls=0))
        prior = dict(row['dsmil_result'])
        write(dest / 'dsmil_saved_prior.json', prior)
        config = read_runtime_config(out / 'runtime.frozen.yaml')
        runtime, cropper = build_runtime(config, case_id=case, wsi_path=row['wsi_path'])
        result = runtime.run(case_id=case, five_x_manifest_path=mucosa / 'five_x_patch_manifest.jsonl',
                             dsmil_result=prior, mucosa_artifact_ref=mucosa,
                             slide_dimensions=cropper.slide_dimensions, output_dir=dest)
        write(dest / 'result.json', result.to_dict())
        record.update(status='completed', result_sha256=sha(dest / 'result.json'))
    except Exception as exc:
        record.update(status='technical_failure', error=str(exc), traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        if cropper is not None:
            cropper.close()
        record.update(ended_at=time.time(), elapsed_seconds=time.time()-started)
        # Seal hashes before any evaluator is permitted to read ground truth.
        sealed = {str(p.relative_to(dest)): sha(p) for p in dest.rglob('*')
                  if p.is_file() and p.name not in ('controller.json', 'seal.json')}
        write(dest / 'seal.json', dict(case_id=case, files=sealed, sealed_at=time.time()))
        write(dest / 'controller.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--init', action='store_true')
    parser.add_argument('--limit', type=int, default=2)
    parser.add_argument('--inputs', type=Path, default=ROOT / 'run/agentflow_balanced22_plan_20261224_v1/inference_inputs.json')
    parser.add_argument('--preparation-source', type=Path)
    parser.add_argument('--final-max-tokens', type=int, default=12000)
    args = parser.parse_args()
    out = args.output.resolve()
    if args.init:
        freeze(out, args.inputs, args.final_max_tokens)
    for row in read(out / 'inference_inputs.json')[:args.limit]:
        dest = out / 'cases' / row['case_id']
        if (dest / 'seal.json').exists():
            continue
        verify(out)
        print('START', row['order'], row['case_id'], flush=True)
        result = execute(out, row, args.preparation_source.resolve() if args.preparation_source else None)
        print('END', json.dumps(result, ensure_ascii=False), flush=True)
        write(out / 'progress.json', dict(updated_at=time.time(), cases=[read(p) for p in sorted((out / 'cases').glob('*/controller.json'))]))
        if result['status'] != 'completed' and row['order'] <= 2:
            raise RuntimeError('Pilot technical failure; inspect before continuing')


if __name__ == '__main__':
    main()
