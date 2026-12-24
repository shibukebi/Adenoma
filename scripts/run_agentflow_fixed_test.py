"""Frozen original-test first10 inference controller; no truth is read by this process."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
TERMINAL = ('completed', 'partial_failure', 'final_failure')


def read(path):
    return json.loads(Path(path).read_text())


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
    fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def run_lock(out):
    with (Path(out) / 'runner.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class BudgetExhausted(BaseException):
    """Keep an interrupted attempt; never manufacture a fallback for a spending stop."""


class ValidityError(BaseException):
    """Stop on an execution-version, model or input-boundary defect."""


class TextBudget:
    def __init__(self, path, authorization, expected_models=None, expected_systems=None):
        self.expected_models, self.expected_systems = expected_models, expected_systems
        self.path, self.auth = Path(path), authorization
        for key in ('fee_cap', 'input_rate_per_million', 'output_rate_per_million'):
            value = authorization.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError('positive finite authorized budget/rate required: ' + key)
        if not isinstance(authorization.get('currency'), str) or not authorization['currency']:
            raise ValueError('authorized budget currency required')
        self.ledger = read(path) if self.path.exists() else dict(charges=[], currency=authorization['currency'])
        if self.ledger.get('currency', authorization['currency']) != authorization['currency']:
            raise ValueError('budget currency cannot change on resume')
        if any(type(c.get('accounted_cost')) not in (int, float) or not math.isfinite(c['accounted_cost']) or c['accounted_cost'] < 0 for c in self.ledger['charges']):
            raise ValueError('invalid durable budget ledger')

    @property
    def accounted(self):
        return sum(c['accounted_cost'] for c in self.ledger['charges'])

    def invoke(self, original, backend, messages, request_id, directory, config):
        if any(not isinstance(m.get('content'), str) for m in messages):
            raise ValidityError('only text messages authorized')
        if backend.model != 'deepseek-flash' or backend.endpoint != 'https://api.deepseek.com/chat/completions':
            raise ValidityError('unfrozen API destination/model')
        if not messages or any('image_url' in m['content'] for m in messages):
            raise ValidityError('image content outside authorization')
        if self.expected_systems is not None and messages[0]['content'] not in self.expected_systems.get(phase(str(directory) + '/request.json'), []):
            raise ValidityError('actual outgoing system prompt differs from frozen validated prompt')
        input_bound = len(canonical(messages)) + 4096 * len(messages)
        bound = (input_bound * self.auth['input_rate_per_million'] + config['max_new_tokens'] * self.auth['output_rate_per_million']) / 1e6
        if self.accounted + bound > self.auth['fee_cap']:
            raise BudgetExhausted('fee cap would be exceeded; request was not sent')
        charge = dict(request_id=request_id, directory=str(directory), accounted_cost=bound,
                      status='reserved_unknown_outcome', currency=self.auth['currency'])
        self.ledger['charges'].append(charge)
        write(self.path, self.ledger)
        # Exceptions preserve the conservative reservation, including across process restarts.
        result = original(backend, messages, request_id, directory, config)
        usage = result.usage
        if isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0 for k in ('prompt_tokens', 'completion_tokens')):
            cost = (usage['prompt_tokens'] * self.auth['input_rate_per_million'] + usage['completion_tokens'] * self.auth['output_rate_per_million']) / 1e6
            charge.update(accounted_cost=cost, status='usage_received', usage=usage)
            write(self.path, self.ledger)
            if cost > bound:
                raise BudgetExhausted('provider usage exceeded the conservative reservation; review required')
        if self.expected_models is not None and result.model_id not in self.expected_models:
            raise ValidityError('provider reported a different actual model; preserve attempt and stop')
        return result


@contextmanager
def budget_guard(budget):
    from adenoma_agent.agentflow.stages.stage2_planning.transport import DeepSeekAPIPlanningBackend
    original = DeepSeekAPIPlanningBackend.generate
    def guarded(backend, messages, request_id, artifact_dir, generation_config):
        return budget.invoke(original, backend, messages, request_id, artifact_dir, generation_config)
    DeepSeekAPIPlanningBackend.generate = guarded
    try:
        yield
    finally:
        DeepSeekAPIPlanningBackend.generate = original


def saved_prior(case, item, source):
    from adenoma_agent.agentflow.stages.stage1_hypothesis.dsmil import (
        DSMIL_CLASS_LABELS, DSMILAdapterResult, DSMILHypothesisSeed, direct_11class_probabilities,
        deterministic_top3, normalized_entropy)
    from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import validate_probabilities
    if item.get('case_id') != case:
        raise ValueError('Stage1 case identity mismatch')
    if set(item['probabilities']) != set(source['columns']) or len(source['columns']) != 11:
        raise ValueError('Stage1 probability columns mismatch')
    probs = validate_probabilities(dict(zip(DSMIL_CLASS_LABELS, [item['probabilities'][k] for k in source['columns']])))
    morphology = direct_11class_probabilities(probs)
    reference = source['source'] + '#slide_id=' + case
    seeds = tuple(DSMILHypothesisSeed(
        seed_id='DSMIL_SAVED_' + case + '_' + hid, source_model='UNI-DSMIL',
        model_version='uni-dsmil-11class-10x-fold0', hypothesis_id=hid, score=score, rank=rank,
        evidence_ref=reference,
        calibration_status='uncalibrated_external_validation_only')
        for rank, (hid, score) in enumerate(deterministic_top3(morphology), 1))
    return DSMILAdapterResult(
        case_id=case, status='available', dsmil_prediction=probs, morphology_probabilities=morphology,
        top3_morphology_hypotheses=seeds,
        normalized_entropy=normalized_entropy(morphology),
        checkpoint=dict(id=source['checkpoint']['path'], sha256=source['checkpoint']['sha256'], model_version='uni-dsmil-11class-10x-fold0'),
        provenance=dict(input_mode='explicit_frozen_real_prediction_reuse', source=source['source'],
                        source_sha256=source['source_sha256'], case_id=case, feature_magnification='10x',
                        new_dsmil_forward_calls=0, columns=source['columns'], truth_fields_used=False),
        calibration_status='uncalibrated_external_validation_only')


def validate_record(record):
    from adenoma_agent.agentflow.stages.stage5_evidence.global_argmax import prediction
    from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import read_prediction
    if record['completion_status'] not in TERMINAL:
        raise ValueError('unsealed completion')
    p = record['research_prediction']
    read_prediction(dict(output_policy='single_pass_global_argmax_v1', research_prediction=p))
    if record['prediction_availability'] == 'available':
        reproduced = prediction(dict(status='available', source=p['source'], probabilities=p['dataset_prediction']['probabilities']),
                                 None, source_snapshot=p['source_snapshot'])
        if reproduced['status'] != 'available' or any(p[k] != reproduced[k] for k in ('final_label', 'probabilities', 'dataset_prediction')):
            raise ValueError('prediction mapping/argmax mismatch')
        if record['seven_label'] != p['final_label'] or record['eleven_label'] != p['dataset_prediction']['label']:
            raise ValueError('record labels differ from sealed prediction')
        if record['prediction_source'] != p['source'] or record['seven_probabilities'] != p['probabilities'] or record['eleven_probabilities'] != p['dataset_prediction']['probabilities']:
            raise ValueError('record probability source mismatch')
    elif record['prediction_availability'] == 'unavailable':
        if any(record.get(k) is not None for k in ('seven_label', 'eleven_label', 'seven_probabilities', 'eleven_probabilities')) or p['status'] != 'unavailable':
            raise ValueError('unavailable prediction must not invent a label')
    else:
        raise ValueError('unknown prediction availability')


def seal_record(out, record):
    validate_record(record)
    path = Path(out) / 'records' / (record['case_id'] + '.json')
    if path.exists():
        raise ValueError('sealed case already exists')
    record = dict(record)
    record['seal_sha256'] = hashlib.sha256(canonical(record)).hexdigest()
    write(path, record)
    return record


def committed_records(out, ids, version):
    records = {}
    for path in (Path(out) / 'records').glob('*.json'):
        record = read(path)
        case = record['case_id']
        if case not in ids or case in records or path.stem != case or record['execution_version'] != version:
            raise ValueError('duplicate, foreign identity, filename or execution version')
        digest = record.pop('seal_sha256', None)
        if digest != hashlib.sha256(canonical(record)).hexdigest():
            raise ValueError('sealed record content mismatch')
        validate_record(record)
        record['seal_sha256'] = digest
        records[case] = record
    return records


def read_durable_runtime(directory, case):
    from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import read_prediction
    directory = Path(directory)
    chief, manifest = directory / 'chief/final_decision.json', directory / 'run_manifest.json'
    if not chief.exists() or not manifest.exists():
        return None
    decision, runtime_manifest = read(chief), read(manifest)
    if runtime_manifest['case_id'] != case or runtime_manifest['output_policy'] != 'single_pass_global_argmax_v1':
        raise ValidityError('durable runtime identity/policy mismatch')
    prediction = read_prediction(decision)
    if prediction != runtime_manifest['research_prediction']:
        raise ValidityError('durable runtime projections disagree')
    if prediction['termination_status'] != 'single_pass_completed':
        return None
    return prediction, runtime_manifest.get('neutral_workflow', {})


def phase(path):
    text = str(path)
    if '/planning/' in text: return 'stage2_planning'
    if '/classification/' in text: return 'stage4_classification'
    if '/target_assessment/' in text: return 'stage5_target_chief'
    if '/stage5_probability_fusion/' in text: return 'stage5_fusion'
    return 'other'


def attempt_statistics(case_dir):
    """Read small raw call/audit metadata once for this case, across interrupted attempts."""
    total = dict(http_attempts=0, http_responses=0, http_failures=0, tokens_known=dict(prompt_tokens=0, completion_tokens=0, total_tokens=0),
                 usage_complete=True, api_elapsed_seconds=0., calls_by_phase={}, intermediate_failures_by_phase={},
                 new_VLM_calls=0, vlm_failures=0, vm_latency_seconds=[], audit_boundaries=[], actual_model_ids=[])
    phases, failures = {}, {}
    for request in Path(case_dir).rglob('http_request.json'):
        envelope = read(request)
        body = envelope['body']
        if envelope['endpoint'] != 'https://api.deepseek.com/chat/completions' or body['model'] != 'deepseek-flash' or body.get('thinking') != {'type': 'disabled'} or 'reasoning_effort' in body:
            raise ValidityError('actual API request violates frozen generation policy')
        if any(not isinstance(m['content'], str) or 'image_url' in m['content'] for m in body['messages']):
            raise ValidityError('non-text actual external request')
        total['http_attempts'] += 1
        key = phase(request)
        total.setdefault('api_system_prompts_by_phase', {}).setdefault(key, []).append(body['messages'][0]['content'])
        phases[key] = phases.get(key, 0) + 1
        response = request.parent / 'response.body'
        usage = None
        if response.exists():
            total['http_responses'] += 1
            try:
                provider = read(response)
                usage = provider.get('usage')
                if provider.get('model'): total['actual_model_ids'].append(provider['model'])
                if provider.get('error'): total['http_failures'] += 1
            except ValueError:
                total['http_failures'] += 1
        else:
            total['http_failures'] += 1
        if isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0 for k in total['tokens_known']):
            for token in total['tokens_known']: total['tokens_known'][token] += usage[token]
        else:
            total['usage_complete'] = False
        timing = request.parent / 'http_timing.json'
        if timing.exists(): total['api_elapsed_seconds'] += read(timing).get('elapsed_seconds', 0.)
    for file in Path(case_dir).rglob('attempt_status.json'):
        status = read(file)
        if status.get('status') not in ('validated', 'ready_for_retrieval', 'accepted'):
            key = phase(file)
            failures[key] = failures.get(key, 0) + 1
    for file in Path(case_dir).rglob('multimodal_audit.json'):
        audit = read(file)
        total['new_VLM_calls'] += int(audit.get('generate_calls', 0))
        if audit.get('status') != 'verified': total['vlm_failures'] += 1
        total['vm_latency_seconds'].append(audit.get('latency_ms', 0) / 1000.)
        total['audit_boundaries'].append(dict(path=str(file), status=audit.get('status'),
            model_identity=audit.get('model_identity'), system=audit.get('system_prompt'), user=audit.get('user_text'),
            context=audit.get('observation_context'), image_count=audit.get('sample_image_count'),
            context_reuse=audit.get('context_reuse'), runner_sha256=audit.get('runner_sha256'), adapter_validation=audit.get('adapter_validation'),
            resource_preflight=audit.get('resource_preflight')))
    groups = {}
    for request in Path(case_dir).rglob('http_request.json'):
        key = str(request.parent.parent.relative_to(case_dir))
        groups[key] = groups.get(key, 0) + 1
    total.update(calls_by_phase=phases, intermediate_failures_by_phase=failures, request_attempt_groups=groups)
    return total


def validate_observer_audits(statistics, freeze):
    from adenoma_agent.agentflow.contracts.observation_context import user_text
    if not set(statistics['actual_model_ids']).issubset(set(freeze.get('provider_response_models', statistics['actual_model_ids']))):
        raise ValidityError('actual provider model differs from validated reported identity')
    for kind, systems in statistics.get('api_system_prompts_by_phase', {}).items():
        if not set(systems).issubset(set(freeze.get('api_system_prompts_by_phase', {}).get(kind, []))):
            raise ValidityError('actual external system prompt differs from validated freeze: ' + kind)
    for audit in statistics['audit_boundaries']:
        if audit['status'] != 'verified':
            continue
        if audit.get('runner_sha256') != freeze.get('vlm_runner_sha256', audit.get('runner_sha256')):
            raise ValidityError('actual VLM runner differs from frozen version')
        if audit['model_identity'] != freeze['model_identity'] or audit['system'] != freeze['B_system']:
            raise ValidityError('actual VLM identity/system differs from frozen validated B')
        context = audit['context']
        if context is None or context['visible_fields'] != ['specimen_site']:
            raise ValidityError('VLM metadata visibility differs from B')
        if audit['image_count'] != 1 or audit['context_reuse'] is not False:
            raise ValidityError('VLM requires one independent image and fresh context')
        if audit['adapter_validation'].get('status') != 'verified' or audit['adapter_validation'].get('verified_tensors') != 392:
            raise ValidityError('active adapter validation failed')
        if not any(audit['user'] == user_text(m, context) for m in (2.5, 5, 10, 20)):
            raise ValidityError('actual VLM user text is not the validated neutral B rendering')


def make_record(out, case, freeze, prior, prediction, workflow, directory, failures):
    from adenoma_agent.agentflow.stages.stage5_evidence.global_argmax import prediction as project
    case_dir = Path(out) / 'cases' / case
    if prediction is None:
        prediction = project(dict(status='unavailable', failure_reason='controller_execution_failed'),
                             prior.dsmil_prediction if prior else None,
                             source_snapshot=freeze['stage1_sha256'] + ':' + case,
                             limitations=[f['error'] for f in failures])
    stats = attempt_statistics(case_dir)
    validate_observer_audits(stats, freeze)
    task_failures = [t for t in workflow.get('tasks', []) if t.get('patch_failures') or t.get('assessment_execution_status') not in (None, 'completed')]
    availability_file = Path(out) / 'mucosa_preparation/availability' / (case + '.json')
    availability = read(availability_file) if availability_file.exists() else None
    if availability and availability.get('mucosa_tile_errors', 0):
        failures.append(dict(stage='stage0_preprocessing', error='Mucosa prepared with recorded tile failures', tile_error_count=availability['mucosa_tile_errors']))
    fusion_failed = bool(prediction.get('fusion_failure'))
    available = prediction['status'] == 'available'
    status = 'final_failure' if not available else 'partial_failure' if failures or task_failures or fusion_failed else 'completed'
    attempts = list(case_dir.glob('attempt_*'))
    elapsed = 0.
    elapsed_complete = True
    for attempt in attempts:
        meta = read(attempt / 'controller_attempt.json')
        if meta.get('finished_at') is not None:
            elapsed += meta['finished_at'] - meta['started_at']
        else:
            elapsed_complete = False
    fusion_path = Path(directory) / 'stage5_probability_fusion/result.json'
    fusion_result = read(fusion_path) if fusion_path.exists() else {}
    adopted_claims = fusion_result.get('claims', []) if prediction.get('source') == 'stage5_score_fusion_v2' else []
    cost_ledger = read(Path(out) / 'cost_ledger.json') if (Path(out) / 'cost_ledger.json').exists() else dict(charges=[])
    charges = [c for c in cost_ledger['charges'] if Path(c['directory']).resolve().is_relative_to(case_dir.resolve())]
    return dict(case_id=case, execution_version=freeze['execution_version'], completion_status=status,
                prediction_availability='available' if available else 'unavailable',
                prediction_source=prediction.get('source'), research_prediction=prediction,
                dataset_prediction=prediction.get('dataset_prediction'),
                seven_label=prediction.get('final_label'), eleven_label=prediction['dataset_prediction']['label'] if available else None,
                seven_probabilities=prediction.get('probabilities'), eleven_probabilities=prediction['dataset_prediction']['probabilities'] if available else None,
                failures=failures, workflow=workflow, task_failures=task_failures, fusion_failed=fusion_failed,
                successful_score_fusion=available and prediction.get('source') == 'stage5_score_fusion_v2',
                morphology_adopted=available and prediction.get('source') == 'stage5_score_fusion_v2' and bool(adopted_claims),
                adopted_morphology_claims=adopted_claims, eligible_target_count=len(workflow.get('fusion_input_assessment_ids', [])),
                mil_fallback=available and prediction.get('source') == 'mil_only_fallback',
                preprocessing_availability=availability, fallback_reason=('execution_or_input_failed' if failures else 'final_fusion_failed' if fusion_failed else 'no_eligible_morphology_evidence' if not workflow.get('fusion_input_assessment_ids') else 'runtime_MIL_fallback') if prediction.get('source') == 'mil_only_fallback' else None,
                stage1_source=dict(mode='saved_fold0_predictions_reuse', reference=freeze['stage1_source'], new_forward_calls=0),
                attempt_dir=str(directory), case_attempt_count=len(attempts), statistics=stats,
                elapsed_seconds_known=elapsed, elapsed_complete=elapsed_complete,
                elapsed_wall_seconds=time.time() - min(read(a / 'controller_attempt.json')['started_at'] for a in attempts),
                cost_accounted=sum(c['accounted_cost'] for c in charges),
                cost_accounting_complete=all(c['status'] == 'usage_received' for c in charges),
                source_manifest_ref=str(Path(out) / 'execution_freeze.json'), truth_used=False)


def execute_case(out, case, item, source, freeze, config, executor=None):
    from adenoma_agent.agentflow.contracts.validation import L1ValidationError
    """Recover durable final predictions before considering any new model invocation."""
    out = Path(out)
    case_dir = out / 'cases' / case
    case_dir.mkdir(parents=True, exist_ok=True)
    previous = sorted(case_dir.glob('attempt_*'))
    failures = []
    prior = None
    try:
        prior = saved_prior(case, item, source)
    except Exception as exc:
        if config.get('validation_mode','strict')=='research':raise L1ValidationError('Invalid Stage 1 input: '+str(exc)) from exc
        failures.append(dict(stage='stage1_input', error=str(exc)))
    for directory in reversed(previous):
        meta = read(directory / 'controller_attempt.json')
        if meta.get('status')=='l1_blocked':raise L1ValidationError('Prior L1 block requires a new corrected execution directory: '+str(meta.get('l1_error')))
        if meta['execution_version'] != freeze['execution_version']:
            raise ValidityError('attempt execution version mismatch')
        durable = read_durable_runtime(directory, case)
        if durable is not None:
            if meta.get('finished_at') is None:
                meta.update(finished_at=time.time(), status='recovered_durable_prediction')
                write(directory / 'controller_attempt.json', meta)
            return make_record(out, case, freeze, prior, durable[0], durable[1], directory, failures)
        if meta.get('status') in ('technical_failure', 'interruption_recovery_fallback', 'stage1_unavailable'):
            failures.extend(meta.get('failures', []))
            return make_record(out, case, freeze, prior, None, {}, directory, failures)
        failures.append(dict(stage='controller_interruption', attempt=str(directory), error='interrupted attempt retained; no sealed prediction found'))
    number = len(previous) + 1
    directory = case_dir / ('attempt_%04d' % number)
    directory.mkdir()
    meta = dict(case_id=case, execution_version=freeze['execution_version'], status='running', started_at=time.time(), finished_at=None)
    write(directory / 'controller_attempt.json', meta)
    prediction = None
    workflow = {}
    try:
        if prior is None:
            meta['status'] = 'stage1_unavailable'
        elif len(previous) >= freeze['recovery']['max_model_attempts_per_case']:
            failures.append(dict(stage='controller_interruption', error='frozen interrupted-attempt allowance exhausted; no further model calls'))
            meta['status'] = 'interruption_recovery_fallback'
        else:
            write(directory / 'dsmil_saved_prior.json', prior.to_dict())
            availability = read(out / 'mucosa_preparation/availability' / (case + '.json'))
            if availability['case_id'] != case:
                raise ValidityError('preprocessing identity mismatch')
            if availability['status'] != 'available':
                failures.append(dict(stage='stage3_input', error='finite local Mucosa preparation unavailable', availability=availability))
                meta['status'] = 'technical_failure'
            else:
                for path, digest in availability['input_hashes'].items():
                    if sha(path) != digest:
                        raise ValidityError('frozen Mucosa input content changed: ' + path)
                if executor is None:
                    prediction, workflow = run_runtime(case, directory, config, availability, prior, freeze)
                else:
                    prediction, workflow = executor(case, directory, config, availability, prior, freeze)
                meta['status'] = 'completed'
    except (L1ValidationError,OSError) as exc:
        meta.update(status='l1_blocked',finished_at=time.time(),l1_error=str(exc))
        write(directory/'controller_attempt.json',meta)
        raise
    except Exception as exc:
        failures.append(dict(stage='runtime_execution', error=str(exc), traceback=traceback.format_exc()))
        meta['status'] = 'technical_failure'
    finally:
        if meta['status'] != 'running':
            meta.update(finished_at=time.time(), failures=failures)
            write(directory / 'controller_attempt.json', meta)
    return make_record(out, case, freeze, prior, prediction, workflow, directory, failures)


def run_runtime(case, directory, config, availability, prior, freeze):
    from adenoma_agent.agentflow.runtime.factory import build_runtime
    from adenoma_agent.agentflow.runtime.inputs import MucosaEvidenceBridge
    runtime = cropper = None
    try:
        bridge = MucosaEvidenceBridge().load(case, availability['mucosa_dir'], slide_id=case)
        runtime, cropper = build_runtime(config, case_id=case, wsi_path=availability['wsi_path'])
        if runtime.reviewer_backend.model_identity != freeze['model_identity']:
            raise ValidityError('assembled model identity differs from validated freeze')
        write(directory / 'model_identity.json', runtime.reviewer_backend.model_identity)
        result = runtime.run(case_id=case, five_x_manifest_path=Path(bridge['five_x_manifest_path']),
                             initial_evidence=tuple(bridge['evidence_records']), slide_dimensions=cropper.slide_dimensions,
                             output_dir=directory, dsmil_result=prior,
                             mucosa_artifact_ref=Path(availability['mucosa_dir']), mucosa_wsi_id=case)
        write(directory / 'result.json', result.to_dict())
        durable = read_durable_runtime(directory, case)
        if durable is None:
            raise RuntimeError('runtime returned without a durable final prediction')
        return durable
    finally:
        if cropper:
            cropper.close()


def aggregate(records, total=10):
    values = list(records.values())
    return dict(sealed=len(values), remaining=total - len(values), denominator=total, population_count=811, not_requested=801,
                success_fusion=sum(r['successful_score_fusion'] for r in values), morphology_adoption=sum(r['morphology_adopted'] for r in values), mil_fallback=sum(r['mil_fallback'] for r in values),
                unavailable=sum(r['prediction_availability'] == 'unavailable' for r in values),
                partial_failure=sum(r['completion_status'] == 'partial_failure' for r in values),
                new_VLM_calls=sum(r['statistics']['new_VLM_calls'] for r in values),
                API_attempts=sum(r['statistics']['http_attempts'] for r in values),
                tokens_known={k: sum(r['statistics']['tokens_known'][k] for r in values) for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')},
                token_usage_complete=all(r['statistics']['usage_complete'] for r in values),
                cost_accounted=sum(r['cost_accounted'] for r in values), scoring_started=False)


def assert_sources(freeze):
    for path, digest in freeze.get('source_manifest', {}).items():
        if sha(path) != digest:
            raise ValidityError('frozen execution source changed: ' + path)


def run_cases(out, ids, items, source, freeze, config, done, limit, executor=None):
    for case in ids[:limit]:
        if case in done:
            continue
        assert_sources(freeze)
        record = execute_case(out, case, items.get(case), source, freeze, config, executor=executor)
        assert_sources(freeze)
        done[case] = seal_record(out, record)
        write(Path(out) / 'progress.json', aggregate(done,total=len(ids)))
        try:
            from render_agentflow_fixed_test_audit import render_run
            render_run(out,only_case=case)
        except Exception as exc:
            with (Path(out) / 'audit_render_failures.jsonl').open('a') as stream:stream.write(json.dumps(dict(case_id=case,error=str(exc)))+'\n')
        print(json.dumps(dict(case_id=case, completion_status=record['completion_status'], prediction_source=record['prediction_source'], sealed=len(done))), flush=True)
    return done


def freeze_version(freeze):
    identity = {k: v for k, v in freeze.items() if k not in ('execution_version', 'frozen_at', 'status')}
    return 'agentflow_first10_B_score_v1_' + hashlib.sha256(canonical(identity)).hexdigest()[:20]


def assert_freeze(freeze):
    if freeze.get('status') != 'frozen' or freeze.get('execution_version') != freeze_version(freeze):
        raise ValidityError('execution identity does not bind the entire frozen policy/input/model contract')


def verify_startup(out):
    out = Path(out)
    freeze, auth = read(out / 'execution_freeze.json'), read(out / 'batch_authorization.json')
    assert_freeze(freeze)
    if freeze['status'] != 'frozen' or auth.get('scope') != 'fixed_first10_text_only' or not auth.get('authorization_reference'):
        raise ValueError('execution freeze and explicit first10 text scope authorization required')
    validation = read(out / 'validation_gate.json')
    if validation['status'] not in ('passed', 'passed_fallback_boundary_only') or validation['config_sha256'] != freeze['config_sha256']:
        raise ValueError('matching real validation missing')
    for path, digest in freeze['source_manifest'].items():
        if sha(path) != digest:
            raise ValidityError('frozen execution source changed: ' + path)
    for relative, key in [('runtime.frozen.yaml', 'config_sha256'), ('test.csv', 'test_sha256'), ('stage1_inputs.json', 'stage1_sha256'), ('development_exposure.json', 'exposure_sha256'), ('protocol.json', 'protocol_sha256')]:
        if sha(out / relative) != freeze[key]:
            raise ValidityError('frozen input changed: ' + relative)
    population = (out / 'test.csv').read_text().splitlines()
    if len(population) != 811 or len(set(population)) != 811 or '141681_668128003' in population or '141750_650611001' not in population:
        raise ValidityError('fixed811 population identity mismatch')
    ids=(out / 'selected_test.csv').read_text().splitlines()
    if ids != population[:10] or freeze['scope']['selected_count'] != 10 or sha(out / 'selected_test.csv') != freeze['scope']['selected_test_sha256']:
        raise ValidityError('only original first10 are authorized for this execution')
    if auth.get('case_ids') != ids:raise ValidityError('text authorization does not match exact first10 identities')
    source = read(out / 'stage1_inputs.json')
    if source['checkpoint'] != freeze['checkpoint'] or sha(freeze['checkpoint']['path']) != freeze['checkpoint']['sha256']:
        raise ValidityError('Stage1 checkpoint provenance mismatch')
    items = {i['case_id']: i for i in source['items']}
    if len(items) != 811 or len(source['items']) != 811 or set(items) != set(population):
        raise ValidityError('uniform Stage1 identity coverage mismatch')
    for case in ids:
        file = out / 'mucosa_preparation/availability' / (case + '.json')
        if sha(file) != freeze['availability_sha256'][case] or read(file)['case_id'] != case:
            raise ValidityError('Mucosa availability version changed')
    budget = TextBudget(out / 'cost_ledger.json', auth, expected_models=freeze['provider_response_models'], expected_systems=freeze['api_system_prompts_by_phase'])
    done = committed_records(out, ids, freeze['execution_version'])
    return ids, source, items, freeze, budget, done


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--limit', type=int, choices=(10,), default=10)
    p.add_argument('--auto-batches', action='store_true')
    p.add_argument('--validation-mode', choices=('strict','research'), default='research')
    p.add_argument('--verify-only', action='store_true')
    args = p.parse_args()
    out = args.output.resolve()
    with run_lock(out):
        ids, source, items, freeze, budget, done = verify_startup(out)
        if args.verify_only:
            print(json.dumps(dict(status='startup_verified_no_inference',execution_version=freeze['execution_version'],sealed=len(done))))
            return
        from adenoma_agent.agentflow.runtime.factory import read_runtime_config
        config = read_runtime_config(out / 'runtime.frozen.yaml')
        config['validation_mode']=args.validation_mode
        mode_record=out/'validation_policy.json'
        expected_mode=dict(validation_mode=args.validation_mode,validation_policy='upstream_research_v3')
        if mode_record.exists() and read(mode_record)!=expected_mode:raise ValidityError('Validation policy changed; use a new output directory')
        if not mode_record.exists():
            if done and args.validation_mode=='research':raise ValidityError('Historical sealed run requires a new output directory for research validation')
            write(mode_record,expected_mode)
        write(out / 'process.json', dict(pid=os.getpid(), execution_version=freeze['execution_version'], limit=args.limit, started_at=time.time()))
        try:
            with budget_guard(budget):
                for milestone in (10,):
                    if milestone > args.limit:
                        break
                    if milestone > 10:
                        previous = 10 if milestone == 50 else 50
                        gate = out / ('batch%d_gate.json' % previous)
                        if args.auto_batches and (not gate.exists() or read(gate)['status'] != 'passed'):
                            from audit_agentflow_fixed_test import audit_batch
                            audit_batch(out, previous)
                        if not gate.exists() or read(gate)['status'] != 'passed' or read(gate)['execution_version'] != freeze['execution_version']:
                            raise ValidityError('previous batch health/cost audit missing')
                    run_cases(out, ids, items, source, freeze, config, done, milestone)
                    if args.auto_batches:
                        from audit_agentflow_fixed_test import audit_batch
                        audit_batch(out, milestone)
        except (BudgetExhausted, ValidityError, KeyboardInterrupt) as exc:
            write(out / 'process_status.json', dict(status='stopped_at_gate', error=str(exc), sealed=len(done), remaining=10 - len(done)))
            raise
        write(out / 'process_status.json', dict(status='completed_requested_limit', sealed=len(done), remaining=10 - len(done)))


if __name__ == '__main__':
    main()
