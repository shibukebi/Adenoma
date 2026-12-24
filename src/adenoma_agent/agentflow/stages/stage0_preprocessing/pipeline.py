"""Prepare missing fixed-test Mucosa inputs with the existing frozen local pipeline.

This performs local preprocessing only. It never calls DeepSeek or reads truth.
"""
import argparse
import hashlib
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[5]
def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


EXPECTED_CONFIG = {
    'source_magnification': '20x', 'source_tile_size_px': [256, 256],
    'source_stride_px': [256, 256], 'mask_downsample': 32.,
    'min_tissue_coverage': .05, 'mucosa_threshold': .30,
    'mucosa_formula': 'normal_epi_context + abnormal_epithelial_candidate',
    'mapping_version': 'context_mapping_v1.0',
    'presence_calibration_status': 'unvalidated',
    'presence_area_threshold': .005, 'presence_peak_threshold': .5,
    'five_x_patch_size_px': [256, 256], 'five_x_grid_origin_level0': [0, 0],
}


def inspect_mucosa(case, directory, preflight):
    """Validate identity, actual source parameters and physical candidate contracts."""
    from adenoma_agent.agentflow.stages.stage3_retrieval.candidates import ManifestROICandidateBuilder
    directory = Path(directory).resolve()
    manifest = read(directory / 'manifest.json')
    if manifest.get('schema_version') != 'mucosa_extractor_v1_compact':
        raise ValueError('unsupported Mucosa schema')
    sources = manifest.get('input', {}).get('wsi_paths', [])
    if len(sources) != 1 or Path(sources[0]).resolve() != Path(preflight['wsi_candidates'][0]).resolve() or Path(sources[0]).stem != case:
        raise ValueError('Mucosa/WSI identity mismatch')
    expected_config = dict(EXPECTED_CONFIG)
    if manifest.get('input', {}).get('mode') == 'external_uni_features':
        expected_config.update(source_stride_px=None, min_tissue_coverage=None)
    if manifest.get('config') != expected_config:
        raise ValueError('Mucosa source parameters differ from audited pipeline')
    if manifest.get('status') not in ('complete', 'complete_with_tile_errors'):
        raise ValueError('Mucosa extraction incomplete')
    tile_index = directory / 'tile_index.jsonl'
    patch_manifest = directory / 'five_x_patch_manifest.jsonl'
    if not tile_index.is_file() or not patch_manifest.is_file():
        raise ValueError('Mucosa routing/candidate manifest missing')
    tile_count = 0
    with tile_index.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('slide_id') != case:
                raise ValueError('foreign slide in Mucosa tile index')
            tile_count += 1
    if not tile_count:
        raise ValueError('no actual Mucosa tissue predictions')
    # build() validates row identity, coordinates, actual magnification and physical provenance.
    candidates = ManifestROICandidateBuilder(enable_serial_section_dedup=False).build(
        patch_manifest, case_id=case, slide_dimensions=tuple(preflight['dimensions']))
    if not candidates:
        raise ValueError('no eligible physical candidates')
    return dict(case_id=case, status='available', wsi_path=preflight['wsi_candidates'][0],
                mucosa_dir=str(directory), candidate_count=len(candidates), tile_count=tile_count,
                mucosa_status=manifest['status'], mucosa_tile_errors=manifest.get('counts', {}).get('errors', 0),
                input_hashes={str(p): sha(p) for p in (directory / 'manifest.json', tile_index, patch_manifest)},
                truth_read=False)


def init(out):
    out = out.resolve()
    dest = out / 'mucosa_preparation'
    dest.mkdir(exist_ok=False)
    old = read(ROOT / 'projects/conch_text_architecture/artifacts/conch_text_architecture_poc_v1/mucosa_backfill/provenance/backfill_provenance.json')
    model_records = {k: v for k, v in old['checkpoint_records'].items() if 'prism' in k.lower()}
    source_paths = [ROOT / 'src/adenoma_agent/mucosa_extractor.py', ROOT / 'src/adenoma_agent/wsi.py',
                    ROOT / 'scripts/run_mucosa_extractor.py', ROOT / 'scripts/uni_prismnet_roi_server.py',
                    Path(__file__).resolve(), ROOT / 'scripts/prepare_agentflow_mucosa.py',
                    ROOT / 'src/adenoma_agent/agentflow/stages/stage3_retrieval/candidates.py']
    plan = dict(version='fixed811_mucosa_uni_features_v1', test_sha256=sha(out / 'test.csv'),
                source_manifest={str(p): sha(p) for p in source_paths}, models=model_records,
                source_config=dict(EXPECTED_CONFIG, source_stride_px=None, min_tissue_coverage=None),
                preprocessing_input='uni_features', pipeline_batch_size=16, endpoint='',
                python='/data1/yuexin/.conda/envs/patho-r1/bin/python', max_attempts=2,
                case_timeout_seconds=10800, minimum_free_disk_gib=20,
                order='original test.csv; reuse verified assets, otherwise prepare locally',
                inventory_sha256=sha(out / 'mucosa_inventory_v2.json'), external_calls=False,
                gpu='none; saved UNI features with CPU PathPrism only', write_qc_panels=False, serial_section_dedup=dict(enable_serial_section_dedup=True,
                    min_area_ratio=.05, merge_fragment_max_area_ratio=.12, merge_fragment_max_distance=0.0, min_group_area_ratio=.5, morph_open_kernel=0, overview_downsample=32))
    import yaml
    config_path = ROOT / 'configs/agentflow/runtime_fixed_test_fold0_B_v1.yaml'
    configured = yaml.safe_load(config_path.read_text()) or {}
    plan['serial_section_dedup'].update(configured.get('serial_section_dedup', {}))
    source_dir = Path(__file__).parent
    for path in sorted(source_dir.glob('*.py')):
        plan['source_manifest'][str(path)] = sha(path)
    prompt = ROOT / 'projects/agentflow/prompts/serial_section_dedup_v1.md'
    plan['source_manifest'][str(prompt)] = sha(prompt)
    plan['external_calls'] = 'local resident VLM for serial-section dedup only'
    write(dest / 'preparation_freeze.json', plan)


def prepare_overview(wsi_path, cache_dir, downsample=32):
    """Persist the existing color tissue mask, never the model valid_mask."""
    import numpy as np
    from PIL import Image
    from adenoma_agent.mucosa_extractor import _overview_and_tissue_mask
    from adenoma_agent.wsi import WSIReader
    cache=Path(cache_dir);cache.mkdir(parents=True,exist_ok=True)
    source=Path(wsi_path).resolve();stat=source.stat()
    identity=dict(path=str(source),size=stat.st_size,mtime_ns=stat.st_mtime_ns,
                  downsample=downsample,algorithm='overview_color_tissue_v1')
    meta=cache/'tissue_mask.json'
    if meta.exists() and (cache/'tissue_mask.npy').exists() and (cache/'thumbnail.png').exists():
        record=read(meta)
        if record['source_identity']==identity:
            return Image.open(cache/'thumbnail.png').convert('RGB'),np.load(cache/'tissue_mask.npy',allow_pickle=False),record['coordinate'],identity
    reader=WSIReader(source)
    try:
        image,mask=_overview_and_tissue_mask(reader,downsample)
        coordinate=dict(level0_window=[0,0,*reader.dimensions],mask_downsample=float(downsample))
    finally:
        reader.close()
    image.save(cache/'thumbnail.png');np.save(cache/'tissue_mask.npy',mask.astype(bool))
    write(meta,dict(source_identity=identity,coordinate=coordinate))
    return image,mask,coordinate,identity


def prepare_case(*, case, preflight, dest, plan, inventory=()):
    """Single-case overview → Mucosa → serial-section cache orchestration."""
    dest = Path(dest)
    overview_dir = dest / 'cases' / case / 'stage0'
    thumbnail, tissue, coordinate, identity = prepare_overview(
        preflight['wsi_candidates'][0], overview_dir,
        downsample=plan.get('serial_section_dedup', {}).get('overview_downsample', 32))
    result = None
    rejected = []
    for candidate in (inventory if plan.get('preprocessing_input', 'raw_wsi') == 'raw_wsi' else []):
        try:
            result = inspect_mucosa(case, candidate['root'], preflight)
            result.update(preprocessing_source='verified_existing', source_reference=candidate['root'])
            break
        except Exception as exc:
            rejected.append(dict(directory=candidate['root'], error=str(exc)))
    if result is None:
        for attempt in range(1, plan['max_attempts'] + 1):
            directory = dest / 'cases' / case / ('attempt_%04d' % attempt)
            if directory.exists():
                # An interrupted attempt consumes its allowance; never overwrite it.
                continue
            if shutil.disk_usage(dest).free < plan['minimum_free_disk_gib'] * 1024**3:
                raise RuntimeError('preprocessing paused before case: free disk below frozen limit')
            if plan.get('preprocessing_input', 'raw_wsi') == 'raw_wsi':
                import requests
                try:
                    response = requests.get(plan['endpoint'].replace('/predict', '/docs'), timeout=5)
                    response.raise_for_status()
                except requests.RequestException as exc:
                    raise RuntimeError('dedicated PathPrism service unavailable; no case attempt started') from exc
            directory.mkdir(parents=True)
            scratch = directory / 'scratch'
            scratch.mkdir()
            command = [plan['python'], str(ROOT / 'scripts/run_mucosa_extractor.py'),
                       '--wsi', preflight['wsi_candidates'][0], '--output-dir', str(directory / 'mucosa'),
                       '--preprocessing-input', plan.get('preprocessing_input', 'raw_wsi'),
                       '--pathprism-url', plan['endpoint'] or '', '--batch-size', '16', '--timeout-seconds', '240',
                       '--mask-downsample', '32', '--min-tissue-coverage', '.05', '--mucosa-threshold', '.30',
                       '--skip-qc-panel']
            write(directory / 'attempt.json', dict(case_id=case, command=command, status='started'))
            started = time.monotonic()
            try:
                with (directory / 'execution.log').open('w') as log:
                    completion = subprocess.run(command, cwd=ROOT, env=dict(os.environ, TMPDIR=str(scratch)),
                                                stdout=log, stderr=subprocess.STDOUT, timeout=plan['case_timeout_seconds'])
                if completion.returncode:
                    raise RuntimeError('Mucosa subprocess exit %d' % completion.returncode)
                result = inspect_mucosa(case, directory / 'mucosa', preflight)
                result.update(preprocessing_source='new_local_preprocessing', elapsed_seconds=time.monotonic() - started,
                              attempt=attempt, source_reference=str(directory), previous_rejected_candidates=rejected)
                write(directory / 'attempt.json', dict(case_id=case, status='completed', elapsed_seconds=result['elapsed_seconds']))
                break
            except Exception as exc:
                write(directory / 'attempt.json', dict(case_id=case, status='failed', error=str(exc), elapsed_seconds=time.monotonic() - started))
        if result is None:
            result = dict(case_id=case, status='unavailable', preprocessing_source='finite_local_attempts_exhausted',
                          attempt_limit=plan['max_attempts'], previous_rejected_candidates=rejected, truth_read=False)
    if result['status'] == 'available':
        from .serial_sections import deduplicate
        from .transport import build_serial_section_vlm
        config = plan.get('serial_section_dedup', {})
        if config.get('enable_serial_section_dedup', True):
            vlm = build_serial_section_vlm(config.get('vlm', {}))
            cache = Path(result['mucosa_dir']) / 'stage0'
            _, report = deduplicate(case_id=case, tissue_mask=tissue, thumbnail=thumbnail,
                cache_dir=cache, coordinate=coordinate, source_identity=identity,
                min_area_ratio=config.get('min_area_ratio', .05),
                merge_fragment_max_area_ratio=config.get('merge_fragment_max_area_ratio', .12),
                merge_fragment_max_distance=config.get('merge_fragment_max_distance', 0.0),
                min_group_area_ratio=config.get('min_group_area_ratio', .5),
                morph_open_kernel=config.get('morph_open_kernel', 0), vlm=vlm, model_identity=vlm.identity)
            result['serial_section_dedup'] = report
            result['stage0_cache_dir'] = str(cache)
    return result


def run(out, limit):
    out = out.resolve()
    dest = out / 'mucosa_preparation'
    with (dest / 'runner.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = read(dest / 'preparation_freeze.json')
        if sha(out / 'test.csv') != plan['test_sha256'] or sha(out / 'mucosa_inventory_v2.json') != plan['inventory_sha256']:
            raise ValueError('preparation input identity changed')
        for path, digest in plan['source_manifest'].items():
            if sha(path) != digest:
                raise ValueError('preparation source changed: ' + path)
        # Verify only the two required checkpoints once per process, no historical WSI/PNG scan.
        for record in plan['models'].values():
            if sha(record['path']) != record['sha256']:
                raise ValueError('audited preprocessing checkpoint mismatch')
        ids = (out / 'test.csv').read_text().splitlines()
        if len(ids) != 811 or len(set(ids)) != 811:
            raise ValueError('fixed811 required')
        inventory = read(out / 'mucosa_inventory_v2.json')['candidates']
        available_dir = dest / 'availability'
        available_dir.mkdir(exist_ok=True)
        summaries = {}
        for file in available_dir.glob('*.json'):
            record = read(file)
            if record['case_id'] not in ids or record['case_id'] in summaries:
                raise ValueError('foreign/duplicate preprocessing record')
            summaries[record['case_id']] = record
        write(dest / 'process.json', dict(pid=os.getpid(), limit=limit))
        for ordinal, case in enumerate(ids[:limit], 1):
            if case in summaries:
                continue
            preflight = read(out / 'preflight' / (case + '.json'))
            result = prepare_case(case=case, preflight=preflight, dest=dest, plan=plan,
                                  inventory=inventory.get(case, []))
            result.update(ordinal=ordinal, preparation_version=plan['version'])
            write(available_dir / (case + '.json'), result)
            summaries[case] = result
            counts = {key: sum(r['status'] == key for r in summaries.values()) for key in ('available', 'unavailable')}
            write(dest / 'progress.json', dict(recorded=len(summaries), remaining=811 - len(summaries), counts=counts, formal_test_sealed=0))
            print(json.dumps(dict(case_id=case, status=result['status'], source=result['preprocessing_source'], recorded=len(summaries)), ensure_ascii=False), flush=True)

