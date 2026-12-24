from adenoma_agent.agentflow.contracts.validation import L1ValidationError
"""Shared VLM invocation for ordinary and mandatory observations. No Ledger writes."""
import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from adenoma_agent.agentflow.contracts.stages import DescriptionBatch, DescriptionResult
from adenoma_agent.agentflow.contracts.evidence_groups import evidence_group
from .reviewer import (
    ModelUnavailableError, ReviewerContractError, build_reviewer_request,
    reviewer_ledger_evidence_record, reviewer_ledger_failure_record,
    validate_repair_preserves_semantics,
)


def _append(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + '\n')


def _write(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


class MorphologyDescriptionStage:
    def __init__(self, backend, registry, validator, output_dir=None, max_retries=1, max_schema_repairs=1):
        self.backend, self.registry, self.validator = backend, registry, validator
        self.output_dir = Path(output_dir) if output_dir else None
        self.max_retries, self.max_schema_repairs = max_retries, max_schema_repairs

    def prepare_request(self, task):
        request = build_reviewer_request(
            task.snapshot_id, task.plan_id, task.action, task.question,
            task.primary_roi, self.registry, task.context_views, task.feature_disagreements,
            task_id=task.task_id, pipeline_id=task.pipeline_id,
            assessment_id=task.assessment_id,
            observation_mode=task.provenance.get("observation_mode"),
            clue_id=task.provenance.get("stage2_clue_id"),
            observation_goal=task.provenance.get("stage2_observation_goal"),
            task_requirements=({key: task.provenance.get(key) for key in
                                ('requested_scales', 'anatomical_context', 'context_requirements', 'stage2_clue_pointer', 'observation_requirements', 'source_target_features')}
                               if task.action.reviewer_id == 'MorphologyReviewer' else None),
            morphological_definition=task.provenance.get("stage2_morphological_definition"),
        )
        self.validator.validate_request(request.to_dict())
        return request

    def run(self, retrieval, *, requests=None, max_attempts=None):
        from adenoma_agent.agentflow.contracts.neutral import MODE
        from adenoma_agent.agentflow.contracts.independent import MODE as INDEPENDENT_MODE
        if getattr(self.backend,'observation_mode',None)==INDEPENDENT_MODE:
            if getattr(self.backend,'mcq_settings',None):
                from .mcq import describe_task
            else:
                from .independent import describe_task
            results=[]
            for task in retrieval.tasks:
                try:results.append(describe_task(self,task))
                except L1ValidationError:raise
                except Exception as exc:
                    results.append(DescriptionResult(task,failure=dict(stage='independent_observation_setup',error=str(exc)),artifacts=dict(image_observation_calls=0)))
            return DescriptionBatch(tuple(results))
        if getattr(self.backend,'observation_mode',None)==MODE:
            from .neutral import describe_task
            return DescriptionBatch(tuple(describe_task(self,task) for task in retrieval.tasks))
        requests = requests or {}
        return DescriptionBatch(tuple(self.describe(task, request=requests.get(task.action.action_id), max_attempts=max_attempts) for task in retrieval.tasks))

    def describe(self, task, *, request=None, max_attempts=None):
        started = time.monotonic()
        request = request or self.prepare_request(task)
        limit = max_attempts or (self.max_retries + 1)
        legacy = task.origin == 'legacy'
        if self.output_dir:
            _append(self.output_dir / 'reviewers/requests.jsonl', request.to_dict())
        observation, error, failure_stage, repair_attempted = None, None, 'model', False
        invocation_id = uuid.uuid4().hex
        count, artifacts = 0, {}
        for index in range(limit):
            count = index + 1
            if task.artifact_dir:
                attempt_dir = Path(task.artifact_dir)
            elif self.output_dir:
                attempt_dir = self.output_dir / 'reviewers/raw' / request.request_id / invocation_id / ('attempt_{0:02d}'.format(count))
            else:
                attempt_dir = None
            metadata = {
                'case_id': task.case_id, 'task_id': task.task_id, 'attempt_id': task.action.action_id,
                'request_id': request.request_id, 'source': task.provenance.get('source', task.origin),
                'evidence_group': evidence_group(dict(task.provenance, task_profile=request.task_profile)),
                'pipeline_id': task.pipeline_id, 'assessment_id': task.assessment_id,
                'reviewer_id': request.reviewer_id,
                'invocation_id': invocation_id,
                'roi_id': task.primary_roi.roi_id, 'complete': False,
                'started_at': datetime.now(timezone.utc).isoformat(),
                'model_id': getattr(self.backend, 'model_id', self.backend.__class__.__name__),
                'prompt_id': request.prompt_id, 'prompt_version': request.prompt_version,
            }
            if attempt_dir:
                attempt_dir.mkdir(parents=True, exist_ok=False)
                _write(attempt_dir / 'request.json', request.to_dict())
            try:
                if legacy and callable(getattr(self.backend, 'invoke_recorded', None)):
                    candidate = self.backend.invoke_recorded(request, attempt_dir)
                elif not legacy and callable(getattr(self.backend, 'invoke_unmodified', None)):
                    candidate = self.backend.invoke_unmodified(request, attempt_dir)
                else:
                    candidate = self.backend.invoke(request)
                payload = candidate.to_dict()
                if attempt_dir:
                    _write(attempt_dir / 'returned_observation.json', payload)
                try:
                    self.registry.validate_observation(request, candidate)
                    self.validator.validate_observation(payload)
                except L1ValidationError:raise
                except (ReviewerContractError, ValueError, TypeError, AttributeError) as exc:
                    error, failure_stage = exc, 'schema_validation'
                    repair = getattr(self.backend, 'repair', None)
                    if legacy and callable(repair) and self.max_schema_repairs > 0:
                        repair_attempted = True
                        recorded = getattr(self.backend, 'repair_recorded', None)
                        if callable(recorded):
                            repaired = recorded(request, candidate, exc, attempt_dir / 'repair' if attempt_dir else None)
                        else:
                            repaired = repair(request, candidate, exc)
                        validate_repair_preserves_semantics(candidate, repaired)
                        self.registry.validate_observation(request, repaired)
                        self.validator.validate_observation(repaired.to_dict())
                        observation, error = repaired, None
                    break
                observation, error = candidate, None
                metadata.update(complete=True, observation_id=candidate.observation_id, model_version=candidate.model_version)
                break
            except OSError:
                raise  # Persistence failure is fatal, never a negative finding.
            except L1ValidationError:raise
            except Exception as exc:
                error = exc
                failure_stage = getattr(exc, 'stage', None) or ('model' if isinstance(exc, ModelUnavailableError) else 'schema_validation' if isinstance(exc, (ReviewerContractError, ValueError, TypeError, AttributeError)) else 'transport')
                metadata['error'] = str(exc)
                if failure_stage == 'schema_validation':
                    break
            finally:
                if attempt_dir:
                    if error is not None:
                        metadata['error'] = str(error)
                    if observation is not None:
                        metadata.update(complete=True, observation_id=observation.observation_id,
                                        model_version=observation.model_version)
                    metadata.update(latency_ms=int((time.monotonic() - started) * 1000),
                                    finished_at=datetime.now(timezone.utc).isoformat())
                    for filename in ('response.body', 'model_output.txt', 'generation_request.json'):
                        path = attempt_dir / filename
                        if path.exists():
                            metadata[filename + '_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
                    metadata['raw_transport_available'] = (attempt_dir / 'response.body').exists()
                    _write(attempt_dir / 'metadata.json', metadata)
                    if observation is None and error is not None:
                        _write(attempt_dir / 'failure.json', {'error': str(error), 'attempt_id': task.action.action_id})
                    artifacts.update(artifact_dir=str(attempt_dir), raw_transport_available=metadata['raw_transport_available'])
        elapsed = int((time.monotonic() - started) * 1000)
        failure = None if observation is not None else {
            'error': str(error), 'error_type': type(error).__name__, 'stage': failure_stage,
            'model_unavailable': isinstance(error, ModelUnavailableError),
        }
        if self.output_dir:
            profile = self.registry.profile(request.reviewer, request.task_profile)
            if observation is not None:
                _append(self.output_dir / 'reviewers/observations.jsonl', observation.to_dict())
                record = reviewer_ledger_evidence_record(
                    task.case_id, request, observation, self.registry,
                    model_id=getattr(self.backend, 'model_id', self.backend.__class__.__name__),
                    model_version=observation.model_version, prompt_id=profile.prompt_id,
                    prompt_version=observation.prompt_version or profile.prompt_version,
                )
            else:
                record = reviewer_ledger_failure_record(
                    task.case_id, request, self.registry, error, failure_stage, count, repair_attempted,
                    model_id=getattr(self.backend, 'model_id', self.backend.__class__.__name__),
                    model_version=getattr(self.backend, 'model_version', 'unavailable'),
                    prompt_id=profile.prompt_id, prompt_version=getattr(self.backend, 'prompt_version', None) or profile.prompt_version,
                )
            if getattr(self.backend, 'observation_mode', '') == 'narrative_then_structure_v1':
                record['schema_version'] = 'reviewer_ledger_record_v2'
            self.validator.validate_ledger_record(record)
            _append(self.output_dir / 'reviewers/invocation_records.jsonl', record)
            audit = {'request_id': request.request_id, 'action_id': request.action_id,
                     'invocation_id': invocation_id,
                     'status': ('description_uncovered' if observation is not None and observation.schema_version == 'reviewer_observation_v2' and not observation.findings else 'evidence') if observation else 'invocation_failure',
                     'attempt_count': count, 'repair_attempted': repair_attempted, 'latency_ms': elapsed}
            if failure:
                audit.update(failure_stage=failure_stage, error=str(error))
            _append(self.output_dir / 'reviewers/invocation_audit.jsonl', audit)
        artifacts.update(synthetic_stub=bool(getattr(self.backend, 'synthetic_stub', False)))
        artifacts['backend_provenance'] = {
            'backend': type(self.backend).__name__,
            'model_id': getattr(self.backend, 'model_id', None),
            'model_version': observation.model_version if observation else getattr(self.backend, 'model_version', None),
            'endpoint': getattr(self.backend, 'endpoint', None) or getattr(self.backend, 'runner_script', None) or 'in_process_fixture',
            'adapter': getattr(self.backend, 'last_response_provenance', {'adapter_reported': True, 'adapter_path': None}),
            'prompt_id': request.prompt_id, 'prompt_version': request.prompt_version,
        }
        return DescriptionResult(
            task, request, observation, failure, count, repair_attempted, elapsed,
            'accepted' if legacy and observation is not None else 'pending', artifacts,
        )
