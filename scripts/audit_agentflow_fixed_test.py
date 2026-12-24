"""Freeze original-prefix10 inputs or audit health/cost; this program never reads truth."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from run_agentflow_fixed_test import (
    read, write, sha, canonical, committed_records, saved_prior, validate_observer_audits,
    aggregate, TextBudget, ValidityError, assert_sources, assert_freeze, freeze_version)


def summarize(records):
    import numpy as np
    values = list(records.values())
    totals = aggregate(records,total=10)
    elapsed = [r['elapsed_wall_seconds'] for r in values]
    totals['elapsed_seconds'] = dict(median=float(np.median(elapsed)) if elapsed else None,
        p90=float(np.quantile(elapsed, .9)) if elapsed else None, cases=len(elapsed), definition='case wall time from first attempt to seal, including interruptions',
        active_timing_incomplete_cases=sum(not r['elapsed_complete'] for r in values))
    totals['case_patch_counts'] = {r['case_id']: r['workflow'].get('selected_patch_count', 0) for r in values}
    totals['case_reuse_counts'] = {r['case_id']: r['workflow'].get('reused_observation_count', 0) for r in values}
    totals['retries'] = dict(API_extra_attempts=sum(
        max(0, count - 1) for r in values for count in r['statistics'].get('request_attempt_groups', {}).values()),
        interrupted_case_attempts=sum(max(0, r['case_attempt_count'] - 1) for r in values))
    totals['rates_on_sealed_denominator'] = dict(
        output_coverage=sum(r['prediction_availability'] == 'available' for r in values) / len(values) if values else None,
        morphology_adoption=totals['morphology_adoption'] / len(values) if values else None,
        mil_fallback=totals['mil_fallback'] / len(values) if values else None)
    phases = ['stage0_preprocessing', 'stage1_input', 'stage2_planning', 'stage3_input', 'stage4_VLM', 'stage4_classification', 'stage5_target_chief', 'stage5_fusion', 'runtime_execution', 'controller_interruption']
    totals['stage_failure_cases'] = {}
    for phase in phases:
        totals['stage_failure_cases'][phase] = sum(
            any(f['stage'] == phase for f in r['failures'])
            or r['statistics']['intermediate_failures_by_phase'].get(phase, 0) > 0
            or (phase == 'stage4_VLM' and r['statistics']['vlm_failures'] > 0)
            or (phase == 'stage5_fusion' and r['fusion_failed']) for r in values)
    totals['stage_failure_rate_definition'] = 'cases with an observed failed attempt or controller failure / sealed cases; includes retries later recovered; terminal task failures separately retained'
    totals['input_not_executed_cases'] = sum(any(f['stage'] == 'stage3_input' for f in r['failures']) for r in values)
    totals['medical_accuracy_scored'] = False
    return totals


def audit_batch(out, milestone):
    out = Path(out)
    population = (out / 'test.csv').read_text().splitlines()
    ids=(out / 'selected_test.csv').read_text().splitlines()
    if ids!=population[:10] or milestone!=10:raise ValidityError('only the first10 milestone is permitted')
    freeze = read(out / 'execution_freeze.json')
    assert_freeze(freeze)
    assert_sources(freeze)
    done = committed_records(out, ids, freeze['execution_version'])
    expected = ids[:milestone]
    if not all(case in done for case in expected) or set(done) != set(ids[:len(done)]):
        raise ValidityError('batch identities must be an uninterrupted original-test prefix')
    source = read(out / 'stage1_inputs.json')
    items = {r['case_id']: r for r in source['items']}
    selected = {case: done[case] for case in expected}
    for case, record in selected.items():
        validate_observer_audits(record['statistics'], freeze)
        if record['mil_fallback']:
            prior = saved_prior(case, items[case], source)
            if record['eleven_probabilities'] != prior.dsmil_prediction:
                raise ValidityError('MIL fallback was numerically changed')
        if record.get('truth_used') is not False:
            raise ValidityError('inference truth-isolation declaration missing')
    budget = TextBudget(out / 'cost_ledger.json', read(out / 'batch_authorization.json'))
    totals = summarize(selected)
    forecast = (totals['cost_accounted'] / milestone) * (10 - milestone) * 1.25
    gate = dict(status='passed', execution_version=freeze['execution_version'], milestone=milestone,
        checked_at=time.time(), summary=totals, budget_accounted=budget.accounted,
        projected_remaining_cost_with_fixed_25pct_margin=forecast, authorized_cap=budget.auth['fee_cap'],
        currency=budget.auth['currency'], source_config_unchanged=True,
        actual_verified_VLM_audits=sum(len(r['statistics']['audit_boundaries']) for r in selected.values()),
        accuracy_or_correctness_read=False)
    if milestone == 10 and budget.accounted + forecast > budget.auth['fee_cap']:
        gate['status'] = 'stopped_budget_projection'
    path = out / ('batch%d_gate.json' % milestone)
    event = out / 'batch_audit_events' / ('batch%d_%d.json' % (milestone, time.time_ns()))
    if path.exists():
        old = read(path)
        if old['execution_version'] != freeze['execution_version'] or old['milestone'] != milestone:
            raise ValidityError('cannot mix batch-gate versions')
        # A completed healthy gate is immutable; budget extensions require a separate audit event.
        if old['status'] == 'passed':
            return old
        write(event.with_name(event.stem + '_previous.json'), old)
    write(event, gate)
    write(path, gate)
    columns = ['case_id', 'completion_status', 'prediction_availability', 'prediction_source', 'seven_label', 'eleven_label', 'seven_probabilities', 'eleven_probabilities', 'morphology_adopted', 'mil_fallback', 'execution_version']
    import csv
    temporary = out / 'predictions_without_truth.csv.tmp'
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for case in ids:
            if case in done:
                row = {key: done[case][key] for key in columns}
                for key in ('seven_probabilities', 'eleven_probabilities'):
                    row[key] = json.dumps(row[key], sort_keys=True, ensure_ascii=False)
                writer.writerow(row)
    temporary.replace(out / 'predictions_without_truth.csv')
    if milestone == 10:
        write(out / 'execution_summary.json', totals)
    if gate['status'] != 'passed':
        raise ValidityError('first10 cost accounting exceeds authorized cap; no remaining-batch launch')
    return gate


def verify_saved_projection(source, split):
    import csv
    path = Path(source['source'])
    expected = next((e for e in split['evidence'] if e['path'] == str(path) and path.name == 'predictions.csv'), None)
    if expected is None or sha(path) != expected['sha256'] or source['source_sha256'] != expected['sha256']:
        raise ValueError('saved Stage1 source differs from audited predictions')
    exported = {item['case_id']: item['probabilities'] for item in source['items']}
    seen = set()
    with path.open() as stream:
        rows = csv.reader(stream)
        header = next(rows)
        indices = [header.index(k) for k in ['slide_id', 'fold', 'split'] + source['columns']]
        for raw in rows:
            case, fold, name, *values = [raw[i] for i in indices]
            if case in seen or fold != '0' or name != 'test':
                raise ValueError('saved Stage1 identity/fold mismatch')
            seen.add(case)
            probabilities = dict(zip(source['columns'], map(float, values)))
            if exported.get(case) != probabilities:
                raise ValueError('projected Stage1 values differ from the real saved model output')
    if seen != set(exported):
        raise ValueError('saved Stage1 projection case set differs')


def audit_validation(out, validation_name='validation_v2'):
    from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import read_prediction
    from adenoma_agent.agentflow.contracts.observation_context import user_text
    out=Path(out).resolve()
    val=(out / validation_name).resolve()
    if not val.is_relative_to(out):raise ValueError('validation must belong to run')
    result=read(val / 'result.json')
    if result['case_id'] != '141681_668128003':raise ValueError('unexpected validation case')
    p=read_prediction(read(val / 'chief/final_decision.json'))
    manifest=read(val / 'run_manifest.json')
    if p != manifest['research_prediction'] or p['status'] != 'available':raise ValueError('validation persistence/prediction unavailable')
    summary=read(val / 'execution_summary.json')
    if not summary['source_unchanged'] or not summary['inputs_unchanged']:raise ValueError('validation sources changed while running')
    prior=read(val / 'dsmil_saved_prior.json')
    if p['source']=='mil_only_fallback' and p['dataset_prediction']['probabilities']!=prior['dsmil_prediction']:
        raise ValueError('validation MIL fallback was changed')
    reference=read(out / 'B_reference.json')
    identity=read(val / 'model_identity.json')
    audits=[read(f) for f in (val / 'independent_observations').rglob('multimodal_audit.json')]
    if not audits:raise ValueError('no actual single-image VLM model audit')
    for a in audits:
        if a['status']!='verified' or a['system_prompt']!=reference['system'] or a['model_identity']!=identity:
            raise ValueError('validation B/model audit mismatch')
        if a['sample_image_count']!=1 or a['context_reuse'] is not False or a['observation_context']['visible_fields']!=['specimen_site']:
            raise ValueError('validation independent site-only input mismatch')
        if a['adapter_validation']['verified_tensors']!=392 or a['adapter_validation']['status']!='verified':
            raise ValueError('actual active adapter not verified')
        if not any(a['user_text']==user_text(m,a['observation_context']) for m in (2.5,5,10,20)):
            raise ValueError('validation actual user text mismatch')
    tokens={k:0 for k in ('prompt_tokens','completion_tokens','total_tokens')};calls=0;http_checks=0
    for file in val.rglob('http_request.json'):
        request=read(file);body=request['body'];http_checks+=1
        if body['model']!='deepseek-flash' or body['thinking']!={'type':'disabled'} or 'reasoning_effort' in body:
            raise ValueError('validation DeepSeek generation policy mismatch')
        if any(not isinstance(m['content'],str) or 'image_url' in m['content'] for m in body['messages']):raise ValueError('non-text validation payload')
        response=file.parent/'response.body'
        if response.exists():
            usage=read(response).get('usage')
            if usage:
                calls+=1
                for k in tokens:tokens[k]+=usage.get(k,0)
    ratios=[]
    for file in (val / 'retrieval/conch_ratio').glob('*.json'):
        r=read(file);ratios.append(dict(file=str(file),coverage=r['coverage'],counts=r['counts'],failures=len(r['failures']),provenance=r['provenance']))
    if any(r['coverage'].get('gate_failure_count',0) for r in ratios):raise ValueError('required local ratio backend still failed')
    workflow=result.get('neutral_workflow',{})
    report=dict(status='completed_valid_score_fusion' if p['source']=='stage5_score_fusion_v2' else 'completed_mil_fallback_only',
        case_id=result['case_id'],actual_B_and_single_image_verified=True,http_payload_checks_passed=True,http_payload_checks_count=http_checks,
        new_VLM_calls=len(audits),observation_reuse=workflow.get('reused_observation_count',0),
        eligible_target_count=len(workflow.get('fusion_input_assessment_ids',[])),
        real_score_fusion=p['source']=='stage5_score_fusion_v2',seven_label=p['final_label'],prediction_source=p['source'],
        normalization_success=p['source']=='stage5_score_fusion_v2',fusion_failures=p.get('fusion_failure'),
        ratios=ratios,api_calls_with_usage=calls,usage=tokens,elapsed_seconds=summary['elapsed_seconds'],accuracy_assessed=False)
    target=val / 'validation_audit.json'
    if target.exists():raise ValueError('validation audit already exists; preserve previous audit')
    write(target,report)
    return report


def freeze_run(out, validation_name='validation_v2'):
    """Publish a versioned execution freeze only when all local readiness gates exist."""
    import yaml
    out = Path(out).resolve()
    validation_root=(out / validation_name).resolve()
    if not validation_root.is_relative_to(out):raise ValueError('validation must belong to this run')
    dependency=read(out / 'dependency_probe/summary.json')
    if dependency['status'] != 'passed':raise ValueError('real ratio dependency probe not passed')
    if (out / 'execution_freeze.json').exists():
        raise ValueError('execution freeze exists; preserve it and use a new version')
    ids = (out / 'test.csv').read_text().splitlines()
    split = read(out / 'split_manifest.json')
    if len(ids) != 811 or len(set(ids)) != 811 or sha(out / 'test.csv') != split['splits']['test']['sha256']:
        raise ValueError('fixed test set mismatch')
    if '141681_668128003' in ids or '141750_650611001' not in ids:
        raise ValueError('known val/test identity mismatch')
    cp = split['checkpoint']
    if sha(cp['path']) != cp['sha256'] or split['checkpoint_fold'] != 0 or split['magnification'] != '10x':
        raise ValueError('audited fold0 checkpoint mismatch')
    source = read(out / 'stage1_inputs.json')
    if source['checkpoint'] != cp:
        raise ValueError('Stage1 checkpoint differs from split audit')
    columns = ['prob_ssl', 'prob_ssl_with_highgrade_dysplasia', 'prob_hp', 'prob_tsa', 'prob_tsa_with_highgrade_dysplasia', 'prob_usa', 'prob_ta', 'prob_ta_with_highgrade_dysplasia', 'prob_tva', 'prob_tva_with_highgrade_dysplasia', 'prob_ip']
    if source['columns'] != columns or source['new_dsmil_forward_calls'] != 0:
        raise ValueError('Stage1 order/input mode mismatch')
    items = {r['case_id']: r for r in source['items']}
    if len(source['items']) != 811 or set(items) != set(ids):
        raise ValueError('uniform Stage1 set mismatch')
    verify_saved_projection(source, split)
    for case in ids:
        saved_prior(case, items[case], source)
    config = yaml.safe_load((out / 'runtime.candidate.yaml').read_text())
    if config != read(validation_root / 'effective_config.json'):
        raise ValueError('candidate config differs from real validation assembly')
    validation = read(validation_root / 'validation_audit.json')
    if not validation['actual_B_and_single_image_verified'] or not validation['http_payload_checks_passed']:
        raise ValueError('actual B or thinking validation incomplete')
    selected=(out / 'selected_test.csv').read_text().splitlines()
    if selected!=ids[:10]:raise ValueError('selection must be the original test prefix10')
    availability_sha = {}
    for case in selected:
        path = out / 'mucosa_preparation/availability' / (case + '.json')
        record = read(path)
        if record['case_id'] != case or record['status'] not in ('available', 'unavailable'):
            raise ValueError('local input preparation not terminal: ' + case)
        availability_sha[case] = sha(path)
    acceptance = read(out / 'acceptance.json')
    if acceptance['status'] != 'passed' or not acceptance['real_process_lock_and_recovery_verified']:
        raise ValueError('controller acceptance incomplete')
    paths = list((ROOT / 'src/adenoma_agent/agentflow').rglob('*.py'))
    paths += list((ROOT / 'projects/agentflow/prompts').glob('*.md'))
    paths += list((ROOT / 'docs/model/contracts/schemas').glob('*.json'))
    paths += [ROOT / p for p in ['scripts/run_agentflow_fixed_test.py', 'scripts/audit_agentflow_fixed_test.py',
        'scripts/score_agentflow_fixed_test.py', 'scripts/run_agentflow_first10.py', 'scripts/sample_agentflow_resources.py', 'scripts/agentflow_pathreasoner_single_runner.py', 'scripts/conch_roi_server.py',
        'src/adenoma_agent/qwen_adapter.py', 'src/adenoma_agent/qwen_inference.py', 'src/adenoma_agent/wsi.py',
        'src/adenoma_agent/architecture_baselines/hierarchical.py', 'src/adenoma_agent/multimodal.py',
        'configs/agentflow/dsmil_pretrained_10x_fold0.json', 'configs/agentflow/reviewer_registry_v1.json',
        'configs/agentflow/knowledge_base_v1.json']]
    launcher=out / 'launch_fixed_test.sh'
    paths.append(launcher)
    model_identity = read(validation_root / 'model_identity.json')
    for root, names in [(model_identity['base_model_path'], ['config.json', 'model.safetensors.index.json']),
                        (model_identity['source_adapter_path'], ['adapter_config.json'])]:
        paths += [Path(root) / name for name in names]
    manifest = {str(p.resolve()): sha(p) for p in paths}
    version = 'agentflow_fixed811_B_score_v1_' + hashlib_short(manifest)
    freeze = dict(status='frozen', execution_version=version, frozen_at=time.time(),
        test_sha256=sha(out / 'test.csv'), config_sha256=sha(out / 'runtime.candidate.yaml'),
        stage1_sha256=sha(out / 'stage1_inputs.json'), stage1_source=source['source'], checkpoint=cp,
        exposure_sha256=sha(out / 'development_exposure.json'), protocol_sha256=sha(out / 'protocol.json'),
        source_manifest=manifest, availability_sha256=availability_sha,
        model_identity=model_identity, B_system=read(out / 'B_reference.json')['system'],
        vlm_runner_sha256=sha(ROOT / 'scripts/agentflow_pathreasoner_single_runner.py'),
        api_system_prompts_by_phase=validated_systems(validation_root),
        recovery=dict(max_model_attempts_per_case=2, durable_final_prediction='recover without new model call',
            interrupted='retain old attempt, new directory consumes one allowance',
            exhausted='deterministic legal MIL fallback or unavailable', sealed='never rerun'),
        scoring=dict(primary_classes=7, secondary_classes=11, denominator=10, population_count=811, bootstrap_seed=20261210,
            bootstrap_resamples=10000, unavailable='accuracy incorrect; true-class FN and unavailable matrix column',
            calibration='uncalibrated; no NLL/Brier/calibration fitting'),
        batches=[10], fixed_order='original test.csv prefix10',
        scope=dict(population_count=811,selected_count=10,not_requested=801,selection='original_test_prefix10',selected_test_sha256=sha(out / 'selected_test.csv'),selected_ids=selected),
        provider_response_models=sorted({read(p)['model'] for p in validation_root.rglob('response.body') if read(p).get('model')}),
        validation_boundary='real valid score fusion and normalization verified' if validation.get('real_score_fusion') else 'fallback chain verified; real valid morphology score fusion NOT verified')
    freeze['execution_version'] = freeze_version(freeze)
    # Snapshot only relevant small files, no WSI/PNG trees or model-weight duplication.
    for path in paths:
        resolved = path.resolve()
        if resolved.is_relative_to(ROOT):
            target = out / 'execution_source_snapshot' / resolved.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(resolved, target)
    shutil.copyfile(out / 'runtime.candidate.yaml', out / 'runtime.frozen.yaml')
    gate = dict(status='passed' if validation.get('real_score_fusion') else 'passed_fallback_boundary_only', config_sha256=freeze['config_sha256'],
                audit_reference=str(validation_root / 'validation_audit.json'), real_successful_fusion=validation.get('real_score_fusion',False))
    write(out / 'validation_gate.json', gate)
    write(out / 'execution_freeze.json', freeze)
    return freeze


def validated_systems(validation):
    from run_agentflow_fixed_test import phase
    systems = {}
    for file in Path(validation).rglob('http_request.json'):
        key = phase(file)
        text = read(file)['body']['messages'][0]['content']
        if text not in systems.setdefault(key, []):
            systems[key].append(text)
    return systems


def hashlib_short(value):
    import hashlib
    return hashlib.sha256(canonical(value)).hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'batch', 'validation'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--validation-dir',default='validation_v2')
    parser.add_argument('--milestone', type=int, choices=(10,))
    args = parser.parse_args()
    if args.action=='freeze':result=freeze_run(args.output,args.validation_dir)
    elif args.action=='validation':result=audit_validation(args.output,args.validation_dir)
    else:result=audit_batch(args.output,args.milestone)
    print(json.dumps(dict(status=result['status'],execution_version=result.get('execution_version')),ensure_ascii=False))


if __name__ == '__main__':
    main()
