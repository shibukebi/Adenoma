from adenoma_agent.agentflow.contracts.validation import L1ValidationError
"""Adjudication and state updates. This stage initiates all evidence writes."""
from collections import defaultdict
from dataclasses import replace

from adenoma_agent.agentflow.contracts.domain import EvidenceRecord
from adenoma_agent.agentflow.contracts.stages import EvidenceUpdateResult
from adenoma_agent.agentflow.contracts.tasks import payload_hash
from .engine import reviewer_observation_to_evidence, invocation_failure_evidence
from .dysplasia_interpreter import interpret_task
from .compositional_ratio import compositional_ratio_to_evidence
from .assessment import assess_state
from .reducer import EvidenceReducer
from .groups import project_evidence_groups
from adenoma_agent.agentflow.contracts.evidence_groups import DYSPLASIA_EVIDENCE, SUBTYPE_EVIDENCE, DYSPLASIA_ONLY_FEATURES, evidence_group


def _finding_evidence_group(task, request, feature):
    # A task may have an incidental dysplasia-only output. Resolve each
    # finding independently rather than promoting all findings to subtype.
    if request.pipeline_id == 'DYSPLASIA':
        return DYSPLASIA_EVIDENCE
    if task.provenance.get('evidence_group') in (SUBTYPE_EVIDENCE, DYSPLASIA_EVIDENCE):
        return task.provenance['evidence_group']
    if feature in DYSPLASIA_ONLY_FEATURES:
        return DYSPLASIA_EVIDENCE
    # Ordinary subtype tasks may mention dysplasia-related morphology as a
    # differential clue, but it is accepted as part of the subtype task and
    # does not create a separate pending review module.
    return SUBTYPE_EVIDENCE


def accepted_assessment_evidence(task):
    records = []
    for row in task.observations:
        if row['review_status'] not in ('accepted', 'accepted_automated', 'accepted_unmapped'):
            continue
        if not row.get('reviewed_by') or payload_hash(row['observation']) != row['sha256']:
            raise ValueError('Accepted dysplasia evidence requires a hash-bound acceptance record')
        for value in row.get('evidence_records', ()):
            record = EvidenceRecord.from_dict(value)
            records.append(replace(record, metadata=dict(record.metadata,
                evidence_group=DYSPLASIA_EVIDENCE, assessment_task_id=task.task_id,
                review_status='accepted', reviewed_by=row['reviewed_by'])))
    return tuple(records)


def review_assessment(store, observation_id, decision, reviewed_by, expected_sha256):
    store.record_review(observation_id, decision, reviewed_by, expected_sha256)
    return store.save(interpret_task(store.task), 'observation_reviewed')


class EvidenceUpdateStage:
    def __init__(self, engine, output_dir=None, evidence_review_mode="automated", registry=None, validator=None):
        self.engine = engine
        self.output_dir = output_dir
        self.reducer = EvidenceReducer()
        if evidence_review_mode == "model_only_research":
            evidence_review_mode = "automated"
        if evidence_review_mode not in ("human_review", "automated"):
            raise ValueError("Unsupported evidence_review_mode")
        self.evidence_review_mode = evidence_review_mode
        self.registry, self.validator = registry, validator
        self.target_assessor = None
        self.fragment_classifier = None

    def _has_mapping(self, task, request, record):
        if request.reviewer_id == 'MorphologyReviewer':
            if (record.feature not in task.provenance.get('registered_target_features', ())
                    or record.metadata.get('finding_group') != 'target'):
                return False
        return any(record.feature == rule.feature_id for h in self.engine.knowledge_base.hypotheses
                   for rule in self.engine.knowledge_base.feature_rules(h.hypothesis_id))

    def assess(self, state, snapshot):
        view = self.reducer.reduce(snapshot, active_evidence_ids=state.active_evidence_ids,
                                   evidence_group_filter=SUBTYPE_EVIDENCE)
        return view, assess_state(self.engine.knowledge_base, state, view)

    def evaluate_decision(self, state, queue=None, *, recompute_confidence=False):
        """Read-only decision projection; caller owns the state commit/version."""
        state = project_evidence_groups(state)
        if state.decision_policy_version != 'two_condition_v1':
            return state
        from .confidence import softmax
        from .decision import evaluate_two_conditions
        confidence = dict(state.diagnostic_confidence)
        if recompute_confidence or not confidence:
            confidence = self.engine.decision_policy.evaluate(
                state, {row.hypothesis_id: row.evidence_score for row in state.hypotheses}, self.engine.policy_fingerprint)
            fusion = confidence.get('fusion_scores', {})
            ranking = dict(zip(fusion, softmax(list(fusion.values())))) if fusion else {}
            confidence['ranking_source'] = 'prior_guided_fusion' if fusion else 'uncalibrated_acquisition_fallback'
            state = replace(state, hypotheses=tuple(replace(row,
                ranking_score=ranking.get(row.hypothesis_id, row.ranking_score),
                calibrated_prior=confidence.get('calibrated_prior', {}).get(row.hypothesis_id),
                fusion_score=fusion.get(row.hypothesis_id),
                diagnostic_confidence=confidence.get('probabilities', {}).get(row.hypothesis_id),
            ) for row in state.hypotheses), diagnostic_confidence=confidence)
        queue = state.evidence_queue if queue is None else queue
        report = evaluate_two_conditions(state, state.hypotheses, confidence, queue, self.engine.decision_policy)
        for key in ('normalization', 'coverage_diagnostics'):
            if key in state.diagnostic_readiness:
                report[key] = state.diagnostic_readiness[key]
        report['policy_sha256'] = self.engine.policy_fingerprint
        report['decision_policy_sha256'] = self.engine.decision_policy.fingerprint
        return replace(state, diagnostic_readiness=report, evidence_queue=queue)

    def initialize_state(self, case_id, **kwargs):
        """New Stage 5 callers explicitly enter the assessment-based contract."""
        return self.engine.initialize_state(case_id, include_legacy_discriminators=False, **kwargs)

    def commit_validation_audit(self, ledger, audit):
        return ledger.append_validation_audit(audit)

    def ingest_initial(self, records, ledger):
        return ledger.append_many(records)

    def ingest_assessment(self, task, ledger):
        records = accepted_assessment_evidence(task)
        existing = {record.evidence_id: record for record in ledger.snapshot().records}
        reusable = []
        for record in records:
            previous = existing.get(record.evidence_id)
            if previous is None:
                reusable.append(record)
                continue
            def stable(value):
                payload = value.to_dict()
                metadata = dict(payload.get('metadata') or {})
                for key in ('review_status', 'reviewed_by'):
                    metadata.pop(key, None)
                payload['metadata'] = metadata
                return payload
            if stable(previous) != stable(record):
                raise ValueError('Evidence identity cannot be reused for a different payload')
        records = tuple(reusable)
        if records and self.engine is not None:
            self._validate_new_records(records, ledger)
        return ledger.append_many(records)

    def refresh(self, state, snapshot, **kwargs):
        """Recompute state when replay discovers newly committed evidence."""
        updated = self.engine.update(state, snapshot, **kwargs)
        self._save_assessments(updated)
        return updated

    def _save_assessments(self, state):
        if self.output_dir and state.evidence_processing_version == 'assessment_v1':
            from adenoma_agent.agentflow.storage.assessments import AssessmentResultStore
            AssessmentResultStore(self.output_dir).save(state)

    def _validate_new_records(self, records, ledger):
        current = {record.evidence_id: record for record in ledger.snapshot().records}
        for record in records:
            if record.case_id != ledger.case_id:
                raise L1ValidationError('Evidence case does not match the Ledger')
            previous = current.get(record.evidence_id)
            if previous is not None and previous.to_dict() != record.to_dict():
                raise ValueError('Evidence identity cannot be reused for a different payload')
            current[record.evidence_id] = record
        self.engine.normalizer.normalize(tuple(current.values()))

    def ingest_compositional_ratio(self, result, ledger, *, case_id, task_id=None, action_id=None, source_version="", quality=1.0, **assessment_context):
        """Commit CONCH ratio evidence through the normal Stage 5 ledger boundary."""
        records = compositional_ratio_to_evidence(
            case_id,
            result,
            task_id=task_id,
            action_id=action_id,
            source_version=source_version,
            quality=quality, **assessment_context,
        )
        self._validate_new_records(records, ledger)
        ledger.append_many(records, created_after_action_id=action_id)
        return records

    @staticmethod
    def compositional_measurements(state, snapshot):
        """Expose active, accepted measurements for Stage 4 input reuse."""
        active_ids = set(state.active_evidence_ids)
        return tuple(record for record in snapshot.records
                     if record.evidence_id in active_ids
                     and record.evidence_type == 'conch_compositional_ratio'
                     and record.status == 'measurement'
                     and record.metadata.get('review_status') in ('accepted', 'accepted_automated', 'accepted_unmapped'))

    def run_compositional_ratio(self, result, *, task, state, ledger, source_version="", quality=1.0):
        """Commit one Stage 4 CONCH ratio result and refresh AgentState.

        CONCH ratio output is already an assessment measurement, so it follows
        the explicit compositional-ratio ledger path rather than the focal
        ReviewerObservation path. The task and source clue remain in runtime
        history for replay and subsequent planning.
        """
        if task.case_id!=state.case_id or ledger.case_id!=state.case_id:raise L1ValidationError('Auxiliary task/state case mismatch')
        if getattr(self,'validation_mode','strict')=='research' and result.to_dict().get('protocol_id')=='conch_hierarchical_architecture_v1':
            from ..stage4_description.conch_zero_shot_all_patches.hierarchical import validate_measurement,HierarchicalResult
            payload=result.to_dict();validate_measurement(payload,validation_mode='research');result=HierarchicalResult(payload)
            if payload['measurement_status']=='no_valid_measurement':
                updated=replace(state,state_id=state.state_id+'_AUX_SKIP',previous_state_id=state.state_id,state_version=state.state_version+1,
                    review_history=state.review_history+(dict(task_id=task.task_id,status='auxiliary_skipped',validation_warnings=payload['validation_warnings']),))
                return EvidenceUpdateResult(updated,ledger.snapshot())
        if result.to_dict().get('protocol_id') == 'conch_hierarchical_architecture_v1':
            from ..stage4_description.conch_zero_shot_all_patches.hierarchical import WEIGHTS
            source_version = 'conch_hierarchical_architecture_v1:sha256:' + WEIGHTS
        before = ledger.snapshot()
        spec = dict(task.assessment_spec or {})
        clue_ids = tuple(spec.get("clue_ids") or ())
        if not clue_ids and spec.get("clue_id"):
            clue_ids = (str(spec["clue_id"]),)
        from .planning_context import absence_significance
        significance = absence_significance(task.provenance, spec)
        inference_key = result.provenance.get('inference_key')
        shared_records = tuple(record for record in self.compositional_measurements(state, before)
            if inference_key and result.provenance.get('model_invoked') is False
            and record.metadata.get('composition', {}).get('provenance', {}).get('inference_key') == inference_key
            and record.metadata.get('lesion_id') == task.primary_roi.metadata.get('lesion_id')
            and record.source_version == source_version and record.quality == quality
            and record.metadata.get('absence_significance') == significance
            and record.metadata.get('ratio_definition') == (spec.get('ratio_definition') or None)
            and record.metadata.get('hypotheses_mapping') == (task.provenance.get('hypotheses_mapping') or None))
        records = () if shared_records else self.ingest_compositional_ratio(
            result,
            ledger,
            case_id=state.case_id,
            task_id=task.task_id,
            action_id=task.action.action_id,
            source_version=source_version,
            quality=quality,
            clue_ids=clue_ids,
            absence_significance=significance,
            ratio_definition=spec.get('ratio_definition'),
            hypotheses_mapping=task.provenance.get('hypotheses_mapping'),
            lesion_id=task.primary_roi.metadata.get("lesion_id"),
            sampling_coverage=dict(result.coverage),
            supersedes_evidence_ids=tuple(record.evidence_id for record in self.compositional_measurements(state, before)
                if inference_key and record.metadata.get('composition', {}).get('provenance', {}).get('inference_key') == inference_key
                and record.metadata.get('protocol_id') == 'conch_hierarchical_architecture_v1'),
        )
        updated = self.engine.update(state, ledger.snapshot(), round_id=state.round_id + 1)
        history_row = {
            "action_id": task.action.action_id,
            "request_id": task.task_id,
            "task_id": task.task_id,
            "clue_id": task.provenance.get("stage2_clue_id") or result.clue_id,
            "clue_ids": list(clue_ids),
            "feature_name": task.provenance.get("stage2_feature_name"),
            "planning_invocation_id": task.provenance.get("stage2_invocation_id"),
            "stage2_attempt_id": task.provenance.get("stage2_attempt_id"),
            "assessment_type": "COMPOSITIONAL_RATIO",
            "assessment_route": "conch_zero_shot_all_patches",
            "assessment_task_id": spec.get("assessment_task_id") or task.task_id,
            "execution_status": "reused" if result.provenance.get('model_invoked') is False else "observed",
            "model_invoked": result.provenance.get('model_invoked', True),
            "inference_key": inference_key,
            "inference_task_id": result.provenance.get('inference_task_id', task.task_id),
            "status": result.to_dict().get("measurement_status", "measurement"),
            "coverage": dict(result.coverage),
            "review_status": "accepted",
            "patch_count": len(result.predictions),
            "counts": dict(result.counts),
            "proportions": dict(result.proportions),
            "evidence_ids": [record.evidence_id for record in (shared_records or records)],
            "source_version": source_version,
        }
        merged_history = {row.get("action_id"): row for row in state.review_history if row.get("action_id")}
        merged_history[task.action.action_id] = history_row
        updated = replace(updated, review_history=tuple(merged_history.values()))
        if updated.decision_policy_version == "two_condition_v1":
            updated = self.evaluate_decision(updated)
        self._save_assessments(updated)
        snapshot = ledger.snapshot()
        return EvidenceUpdateResult(
            updated,
            snapshot,
            tuple(records),
            progress=(snapshot.snapshot_id != before.snapshot_id or updated.review_history != state.review_history),
        )

    def interpret_assessment(self, task):
        return interpret_task(task)

    def _persist_narrative(self, request, observation, task):
        import json
        from pathlib import Path
        from ..stage4_description.roi_retrieval_vlm.narrative import validate_observation
        validate_observation(request, observation)
        key = payload_hash(dict(raw_sha256=observation.source_description['raw_sha256'],
            image_sha256=request.primary_roi.image_sha256, targets=sorted(request.target_features), pipeline_id=task.pipeline_id))
        if self.output_dir:
            path = Path(self.output_dir) / 'stage5/descriptive_observations' / (key + '.json')
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                saved = json.loads(path.read_text())
                refs = saved['request_ids']
                if request.request_id not in refs:refs.append(request.request_id)
            else:
                saved = dict(source_key=key, request_ids=[request.request_id], observation=observation.to_dict(),
                    observer_model_version=observation.model_version, observer_prompt_version=observation.prompt_version,
                    image_sha256=request.primary_roi.image_sha256, evidence_group=evidence_group(dict(task.provenance,task_profile=request.task_profile)),
                    source_use='descriptive_only', numeric_scoring_eligible=False, fusion_eligible=False,
                    reason='observation_confidence_and_strength_unavailable')
            path.write_text(json.dumps(saved,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        return key

    def complete_assessment(self, task, result):
        observation, request = result.observation, result.request
        if observation is None:
            raise ValueError('A plan or failed invocation cannot complete an assessment')
        if observation.schema_version == 'reviewer_observation_v2':
            self._persist_narrative(request, observation, result.task)
            return replace(task, workflow_status='blocked', failure_reason='descriptive_only_numeric_authorization_unavailable')
        payload = observation.to_dict()
        records = reviewer_observation_to_evidence(task.case_id, request, observation)
        records = [replace(record, metadata=dict(record.metadata,
            evidence_group=DYSPLASIA_EVIDENCE, assessment_task_id=task.task_id)) for record in records]
        row = {
            'observation': payload, 'sha256': payload_hash(payload),
            'review_status': 'accepted', 'reviewed_by': 'stage4_contract_validator',
            'evidence_group': DYSPLASIA_EVIDENCE,
            'source': 'system_mandatory_screening',
            'attempt_id': result.task.action.action_id,
            'model_version': observation.model_version, 'prompt_version': observation.prompt_version,
            'synthetic_stub': result.artifacts.get('synthetic_stub', False),
            'raw_transport_available': result.artifacts.get('raw_transport_available', False),
            'evidence_records': [record.to_dict() for record in records],
        }
        return interpret_task(replace(
            task, workflow_status='completed', failure_reason=None,
            observations=task.observations + (row,), observation_ids=task.observation_ids + (observation.observation_id,),
        ))

    def _consume_independent(self, results, state):
        import hashlib
        import time
        import uuid
        from pathlib import Path
        from ..stage4_description.roi_retrieval_vlm.independent import validate_bundle,validate_description,make_patch_set
        from ..stage4_description.roi_retrieval_vlm.fragment_classification import validate_classification
        from ..stage4_description.roi_retrieval_vlm.neutral import write
        from .independent_assessment import validate_bound
        history=list(state.review_history);assessments={a['assessment_id']:a for a in state.chief_target_assessments}
        for result in results:
            task=result.task;started=time.monotonic()
            directory=Path(self.output_dir or '/tmp/agentflow_independent')/'stage5/independent_assessments'/task.task_id/uuid.uuid4().hex
            directory.mkdir(parents=True,exist_ok=False)
            row=dict(task_id=task.task_id,action_id=task.action.action_id,reviewer=task.action.reviewer_id,task_profile=task.task_profile,
                pipeline_id=task.pipeline_id,status='independent_description_failed',evidence_ids=[],numeric_scoring_eligible=False,
                selected_patch_count=len(task.selected_patches or (task.primary_roi,)),model_calls=0,joint_vlm_calls=0,
                image_observation_calls=result.artifacts.get('image_observation_calls',0),classification_calls=0,chief_target_call_count=0,
                reused_observations=result.artifacts.get('reused_observations',0),classification_reuse_count=0,assessment_execution_status='not_started')
            patches=[]
            try:
                if result.neutral_description is None:raise ValueError(str(result.failure or 'No independent descriptions'))
                bundle=result.neutral_description.to_dict()
                mcq = bundle.get('schema_version') == 'mcq_roi_context_v1'
                if mcq:
                    from ..stage4_description.roi_retrieval_vlm.independent import validate_set
                    validate_set(bundle['patch_set'], verify_files=False)
                else:
                    validate_bundle(bundle,state.case_id,verify_samples=False)
                patch_set=bundle['patch_set']
                if patch_set['input_origin']=='production_single_magnification' and patch_set!=make_patch_set(task,context_supplied=mcq):raise L1ValidationError('Stage 5 task/patch-set identity differs')
                if patch_set['input_origin']=='historical_comparison_replay' and not task.provenance.get('historical_comparison_replay'):
                    raise ValueError('Historical comparison must be explicitly authorized by its replay task')
                for sample in bundle['samples']:
                    patch=dict(image=sample['image'],availability='observation_failed',**({'mcq_source':True} if mcq else {}))
                    try:
                        if mcq:
                            if sample['status']!='mcq_answered':raise ValueError(sample.get('error','MCQ answer unavailable'))
                            observation=sample['mcq_observation']
                            if Path(observation['raw_path']).read_text()!=observation['raw_text']:raise L1ValidationError('Raw MCQ output changed')
                            patch.update(availability='mcq_answered',mcq_observation=observation,raw_path=observation['raw_path'])
                            patches.append(patch)
                            continue
                        if sample['status']!='described':raise ValueError(sample.get('error','Visual description unavailable'))
                        d=sample['description'];validate_description(d,sample['image'])
                        if hashlib.sha256(Path(sample['image']['image_path']).read_bytes()).hexdigest()!=sample['image']['image_sha256']:raise L1ValidationError('Image hash mismatch')
                        if Path(sample['raw_path']).read_text()!=d['raw_text']:raise L1ValidationError('Raw description changed')
                        patch.update(description=d,raw_path=sample['raw_path'],availability='classification_failed')
                        if self.fragment_classifier is None:raise ValueError('Fragment classifier unavailable')
                        cdir=directory/'classification'/d['description_id']
                        try:
                            classification,reused=self.fragment_classifier.classify(d,cdir)
                        finally:row['classification_calls']+=len(list(cdir.glob('attempt_*/request.json')))
                        validate_classification(classification,d)
                        row['classification_reuse_count']+=int(reused)
                        row.setdefault('validation_warnings',[]).extend(classification.get('validation_warnings',[]))
                        patch.update(availability='classified',classification=classification)
                    except (OSError,L1ValidationError):raise
                    except (ValueError,KeyError,OSError,TypeError) as exc:patch.update(error=str(exc))
                    patches.append(patch)
                write(directory/'patches.json',patches)
                row.update(status='independent_described',description_coverage=bundle['description_coverage'],
                    classified_patch_count=sum(p['availability']=='classified' for p in patches),
                    mcq_answered_patch_count=sum(p['availability']=='mcq_answered' for p in patches),description_id=bundle['bundle_id'])
                if self.target_assessor is None:raise ValueError('Independent target assessor unavailable')
                row['assessment_execution_status']='running'
                adir=directory/'target_assessment'
                try:assessment=self.target_assessor.assess(task,patch_set,patches,adir)
                finally:row['chief_target_call_count']=len(list(adir.glob('attempt_*/request.json')))
                validate_bound(assessment);assessments[assessment['assessment_id']]=assessment
                row.setdefault('validation_warnings',[]).extend(assessment.get('provenance',{}).get('validation_warnings',[]))
                row.setdefault('validation_warnings',[]).extend(assessment.get('validation_warnings',[]))
                row.setdefault('validation_warnings',[]).extend(dict(code='assessment_warning',warning=w) for t in assessment['consumption'] for p in t['patch_results'] for w in p.get('warnings',[]))
                row.update(assessment_execution_status='completed',status='independent_target_assessed',target_assessment_id=assessment['assessment_id'],
                    target_relations=[dict(target_id=t['target_id'],relation=t['relation'],reason=t['reason'],cross_patch_disagreement=t['cross_patch_disagreement'],eligible=t['eligible'],reasons=t['reasons']) for t in assessment['consumption']],
                    fusion_eligible=assessment['fusion_eligible'])
            except (OSError,L1ValidationError):raise
            except (ValueError,KeyError,OSError,TypeError) as exc:
                row.update(error=str(exc),failure_stage='independent_source_or_target_assessment')
                if row['assessment_execution_status']=='running':row['assessment_execution_status']='failed'
            row['patch_failures']=[dict(patch_id=p['image']['patch_id'],availability=p['availability'],error=p.get('error')) for p in patches if p['availability'] not in ('classified','mcq_answered')]
            row['latency_ms']=int((time.monotonic()-started)*1000)
            history=[h for h in history if h['action_id']!=row['action_id']]+[row];write(directory/'consumption.json',row)
        return replace(state,review_history=tuple(history),chief_target_assessments=tuple(assessments.values()))

    def _consume_neutral(self, results, state):
        import json
        from pathlib import Path
        from ..stage4_description.roi_retrieval_vlm.neutral import validate_description,build_group,write
        from .target_assessment import validate_bound,target_spec
        history=list(state.review_history);assessments={r['assessment_id']:r for r in state.chief_target_assessments}
        for result in results:
            task=result.task
            row=dict(action_id=task.action.action_id,task_id=task.task_id,reviewer=task.action.reviewer_id,
                task_profile=task.task_profile,pipeline_id=task.pipeline_id,assessment_id=task.assessment_id,
                selected_patch_count=len(task.selected_patches or (task.primary_roi,)),model_calls=result.artifacts.get('model_calls',0),
                context_image_count=len(result.patch_group.payload['images'])-result.patch_group.payload['selected_count'] if result.patch_group else 0,
                chief_target_call_count=0,evidence_ids=[],numeric_scoring_eligible=False,status='neutral_description_failed',execution_status='failed')
            if result.neutral_description is not None:
                try:
                    group=result.patch_group.to_dict();description=result.neutral_description.to_dict()
                    if group!=build_group(task).to_dict() or task.case_id!=state.case_id:raise ValueError('Stage 5 group/task identity mismatch')
                    validate_description(description,group)
                    raw_path=Path(result.artifacts['artifact_dir'])/'model_output.txt'
                    if raw_path.read_text()!=description['raw_text']:raise ValueError('Stage 5 original output overwritten')
                    row.update(description_id=description['description_id'],group_id=group['group_id'],
                        description_coverage=description['coverage'],requires_review=description['requires_review'],
                        status='neutral_described',execution_status='described')
                    if self.target_assessor is None:raise ValueError('Chief target assessor unavailable')
                    prior=next((a for a in assessments.values() if a['source_chain_id']==description['description_id'] and a['task']==target_spec(task)),None)
                    directory=Path(self.output_dir or '/tmp/agentflow_stage5')/'stage5/target_assessments'/task.task_id/description['description_id']
                    try:
                        assessment=prior or self.target_assessor.assess(task,group,description,directory).to_dict()
                    finally:
                        row['chief_target_call_count']=0 if prior else len(list(directory.glob('attempt_*/request.json')))
                    validate_bound(assessment);assessments[assessment['assessment_id']]=assessment
                    row.update(status='target_assessed',target_assessment_id=assessment['assessment_id'],
                        target_statuses=[dict(target_id=t['target_id'],status=t['status']) for t in assessment['assessment']['targets']],
                        requires_review=assessment['requires_review'],fusion_eligible=assessment['fusion_eligible'])
                except OSError:raise
                except (OSError,L1ValidationError):raise
                except Exception as exc:
                    row.update(error=str(exc),failure_stage='chief_target_assessment' if row['execution_status']=='described' else 'neutral_source_validation',fusion_eligible=False)
            else:
                row.update(error=(result.failure or {}).get('error','No neutral description'),failure_stage=(result.failure or {}).get('stage','joint_image_observation'))
            history=[r for r in history if r['action_id']!=row['action_id']]+[row]
            if self.output_dir:
                path=Path(self.output_dir)/'stage5/neutral_consumption'/ (task.task_id+'.json')
                write(path,row)
        return replace(state,review_history=tuple(history),chief_target_assessments=tuple(assessments.values()))

    def run(self, descriptions, *, state, ledger, reviews=()):
        before=ledger.snapshot()
        if before.case_id!=state.case_id or before.snapshot_id!=state.ledger_snapshot_id:
            raise ValueError('Case-level state/Ledger input integrity mismatch')
        from adenoma_agent.agentflow.contracts.neutral import MODE
        from adenoma_agent.agentflow.contracts.stages import DescriptionBatch
        from adenoma_agent.agentflow.contracts.independent import MODE as INDEPENDENT_MODE
        independent=tuple(r for r in descriptions.results if r.task.provenance.get('observation_mode')==INDEPENDENT_MODE)
        if independent:
            state=self._consume_independent(independent,state)
            descriptions=DescriptionBatch(tuple(r for r in descriptions.results if r not in independent))
        neutral=tuple(r for r in descriptions.results if r.task.provenance.get('observation_mode')==MODE)
        if neutral:
            state=self._consume_neutral(neutral,state)
            descriptions=DescriptionBatch(tuple(r for r in descriptions.results if r not in neutral))
        before = ledger.snapshot()
        if before.case_id != state.case_id or before.snapshot_id != state.ledger_snapshot_id:
            raise ValueError('Stage 5 state and Ledger snapshot do not match')
        records, observations, history, failures, projections, questions = [], [], [], [], [], []
        for result in descriptions.results:
            request, observation, task = result.request, result.observation, result.task
            if observation is not None and self.evidence_review_mode == 'automated':
                try:
                    if result.failure or result.review_status in ('rejected', 'rejected_contract', 'invalidated'):
                        raise ValueError('Failed/rejected description cannot be accepted')
                    from ..stage4_description.roi_retrieval_vlm.reviewer import default_reviewer_registry
                    from ..stage4_description.roi_retrieval_vlm.validation import ReviewerJsonSchemaValidator
                    registry = self.registry or default_reviewer_registry()
                    validator = self.validator or ReviewerJsonSchemaValidator()
                    registry.validate_observation(request, observation)
                    validator.validate_request(request.to_dict())
                    validator.validate_observation(observation.to_dict())
                    if not result.artifacts.get('synthetic_stub'):
                        from ..stage4_description.roi_retrieval_vlm.reviewer import validate_image_content
                        for roi in (request.primary_roi,) + tuple(roi for _, roi in request.context_views):
                            validate_image_content(roi)
                        provenance = result.artifacts.get('backend_provenance', {})
                        if not all(provenance.get(key) for key in ('backend', 'model_id', 'model_version', 'endpoint', 'prompt_id', 'prompt_version')):
                            raise ValueError('Incomplete backend provenance')
                        adapter = provenance.get('adapter', {})
                        if not adapter.get('adapter_reported'):
                            raise ValueError('Adapter provenance unavailable')
                        if adapter.get('adapter_path') and (adapter.get('adapter_validation') or {}).get('status') != 'verified':
                            raise ValueError('Adapter validation unavailable')
                        if task.origin == 'llm_plan' and not all(request.model_input.get(key) for key in
                                ('observation_goal', 'morphological_definition', 'target_features')):
                            raise ValueError('Missing source-bound observation requirements')
                    if (task.case_id != state.case_id or request.action_id != task.action.action_id
                            or request.primary_roi.roi_id != task.primary_roi.roi_id
                            or request.task_id != task.task_id):
                        raise ValueError('Stage 5 task/case/action/ROI identity mismatch')
                except (OSError,L1ValidationError):raise
                except (ValueError, TypeError, AttributeError) as exc:
                    result = replace(result, observation=None, failure={'stage': 'schema_validation', 'error': str(exc)})
                    observation = None
            row = {
                'request_id': request.request_id, 'action_id': request.action_id,
                'reviewer': request.reviewer, 'task_profile': request.task_profile,
                'pipeline_id': task.pipeline_id, 'assessment_id': task.assessment_id,
                'task_id': task.task_id,
                'evidence_group': evidence_group(dict(task.provenance, task_profile=request.task_profile)),
                'roi_id': request.primary_roi.roi_id,
            }
            if task.provenance.get('stage2_clue_id'):
                row.update(clue_id=task.provenance['stage2_clue_id'], feature_name=task.provenance['stage2_feature_name'],
                           planning_invocation_id=task.provenance['stage2_invocation_id'])
                row.update({key: task.provenance[key] for key in ('stage2_attempt_id', 'stage2_clue_pointer') if key in task.provenance})
            if observation is not None and observation.schema_version == 'reviewer_observation_v2':
                try:
                    registry = self.registry
                    validator = self.validator
                    if registry is None or validator is None:
                        from ..stage4_description.roi_retrieval_vlm.reviewer import default_reviewer_registry
                        from ..stage4_description.roi_retrieval_vlm.validation import ReviewerJsonSchemaValidator
                        registry = registry or default_reviewer_registry()
                        validator = validator or ReviewerJsonSchemaValidator(require_dependency=True)
                    registry.validate_observation(request, observation)
                    validator.validate_observation(observation.to_dict())
                    if not result.artifacts.get('synthetic_stub'):
                        from pathlib import Path
                        from ..stage4_description.roi_retrieval_vlm.narrative import digest
                        raw_path = Path(result.artifacts['artifact_dir']) / 'model_output.txt'
                        if digest(raw_path.read_text()) != observation.source_description['raw_sha256']:
                            raise ValueError('Stage 5 raw description provenance mismatch')
                    key = self._persist_narrative(request, observation, task)
                    row.update(status='descriptive_only' if observation.findings else 'description_uncovered',
                        execution_status='described', review_status='accepted_descriptive',
                        observation_id=observation.observation_id, source_key=key, evidence_ids=[],
                        target_coverage=list(observation.target_coverage), numeric_scoring_eligible=False)
                    observations.append(observation.observation_id)
                    questions.append('Descriptive observation has no numeric observation confidence: ' + observation.observation_id)
                    history.append(row)
                    continue
                except (OSError,L1ValidationError):raise
                except (ValueError, KeyError, OSError) as exc:
                    observation = None
                    result = replace(result, observation=None, failure={'stage':'final_validation','error':str(exc)})
            if observation is None:
                failure = result.failure
                record = invocation_failure_evidence(state.case_id, request, failure['error'], result.attempt_count)
                records.append(record)
                row.update(failure_stage=failure['stage'], attempt_count=result.attempt_count, error=failure['error'])
                failures.append(dict(row))
                row.update(status='invocation_failure', execution_status='failed', review_status='rejected_contract')
            else:
                if (self.evidence_review_mode == 'automated'
                        and task.origin in ('llm_plan', 'system_mandatory')
                        and result.review_status != 'rejected'):
                    review_status, reviewed_by = 'accepted', 'automated_contract_validation'
                elif task.origin == 'system_mandatory':
                    review_status, reviewed_by = 'pending', None
                elif task.origin in ('llm_plan', 'system_mandatory'):
                    review_status, reviewed_by = 'pending', None
                else:
                    review_status, reviewed_by = result.review_status, None
                observation_hash = payload_hash(observation.to_dict())
                prior_review = None
                for old in state.review_history:
                    if old.get('observation_id') != observation.observation_id:
                        continue
                    if old.get('observation_sha256') and old['observation_sha256'] != observation_hash:
                        raise ValueError('Observation identity reused for a different payload')
                    if old.get('observation_sha256') == observation_hash and old.get('review_status') in ('accepted', 'rejected'):
                        review_status, reviewed_by = old['review_status'], old.get('reviewed_by')
                        prior_review = review_status
                for review in reviews:
                    if review.get('observation_id') == observation.observation_id:
                        if review.get('expected_sha256') != observation_hash or not str(review.get('reviewed_by') or '').strip() or review.get('decision') not in ('accepted', 'rejected'):
                            raise ValueError('Invalid hash-bound observation review')
                        if prior_review is not None and review['decision'] != prior_review:
                            raise ValueError('A finalized review requires a new adjudication observation to change its decision')
                        review_status, reviewed_by = review['decision'], review['reviewed_by']
                converted = reviewer_observation_to_evidence(
                    state.case_id, request, observation,
                    adjudicated_evidence_ids_by_feature=self.adjudication_targets(state, before, request),
                ) if review_status == 'accepted' else []
                converted = [replace(record, metadata=dict(record.metadata,
                    evidence_group=_finding_evidence_group(task, request, record.feature),
                    review_status=(("accepted_automated" if self._has_mapping(task, request, record) else "accepted_unmapped")
                                   if self.evidence_review_mode == "automated" and review_status == "accepted" else review_status), reviewed_by=reviewed_by,
                    assessment_type='FOCAL_PRESENCE', assessment_task_id=task.task_id,
                    pipeline_id=task.pipeline_id, assessment_id=task.assessment_id,
                    task_id=task.task_id, reviewer_id=request.reviewer_id,
                    clue_id=task.provenance.get('stage2_clue_id'),
                    planning_invocation_id=task.provenance.get('stage2_invocation_id'),
                    planning_attempt_id=task.provenance.get('stage2_attempt_id'),
                    source_pointer=task.provenance.get('stage2_clue_pointer'),
                    lesion_id=request.primary_roi.metadata.get('lesion_id'),
                    morphology_description=task.provenance.get('stage2_morphological_definition') or task.provenance.get('stage2_retrieval_description'),
                    observation_scope='local_roi',
                    assessment_domain=('DYSPLASIA' if task.pipeline_id == 'DYSPLASIA' else 'SUBTYPE'),
                    mapping_status=('registered' if self._has_mapping(task, request, record) else 'unmapped'),
                    diagnostic_mapping_status=('registered' if self._has_mapping(task, request, record) else 'unmapped'),
                    evidence_kind=('mapped_reviewer_evidence' if self._has_mapping(task, request, record) else 'descriptive_morphology'),
                    acceptance_status=('accepted_automated' if self.evidence_review_mode == 'automated' and self._has_mapping(task, request, record) else 'accepted_unmapped' if self.evidence_review_mode == 'automated' else 'accepted'),
                    evidence_policy=self.evidence_review_mode,
                    acceptance_source=('automated_contract_validation' if self.evidence_review_mode == 'automated' else 'human_review'),
                    human_reviewed=(self.evidence_review_mode != 'automated'),
                    reviewer_validation_status='passed',
                    backend_provenance=dict(result.artifacts.get('backend_provenance', {})),
                )) for record in converted]
                records.extend(converted)
                by_feature = {record.feature: record.evidence_id for record in converted}
                for finding in observation.findings:
                    projection = {
                        'evidence_group': _finding_evidence_group(task, request, finding.feature_id),
                        'feature': finding.feature_id, 'status': finding.status,
                        'source': observation.reviewer, 'roi_id': observation.primary_roi_id,
                        'magnification': '{0:g}x'.format(observation.primary_magnification),
                        'review_status': review_status, 'observation_id': observation.observation_id,
                    }
                    if finding.feature_id in by_feature:
                        projection['evidence_id'] = by_feature[finding.feature_id]
                    projections.append(projection)
                observations.append(observation.observation_id)
                row.update(
                    observation_id=observation.observation_id, reviewer_ledger_record_id='RLR_' + observation.observation_id,
                    magnification=request.primary_roi.scale,
                    status='evidence' if review_status == 'accepted' else 'observation_pending_review' if review_status == 'pending' else 'observation_rejected',
                    execution_status='observed', review_status=review_status, target_features=list(request.target_features),
                    observation_sha256=observation_hash, reviewed_by=reviewed_by,
                    evidence_ids=[record.evidence_id for record in converted],
                )
                if review_status == 'pending':
                    questions.append('Observation {0} requires review'.format(observation.observation_id))
            history.append(row)
        by_action = {}
        if state.evidence_processing_version == 'assessment_v1':
            self._validate_new_records(records, ledger)
        for record in records:
            by_action.setdefault(record.planner_action_id, []).append(record)
        for action_id, group in by_action.items():
            ledger.append_many(group, created_after_action_id=action_id)
        updated = self.engine.update(state, ledger.snapshot(), round_id=state.round_id + 1)
        if failures:
            failed_reviewers = {row['reviewer'] for row in failures}
            requested_features = {feature for result in descriptions.results if result.failure for feature in result.request.target_features}
            updated = replace(
                updated,
                discriminators=tuple(replace(item, status='blocked') if item.preferred_reviewer in failed_reviewers and item.status not in ('resolved', 'conflicting') else item for item in updated.discriminators),
                contradictions=tuple(replace(item, resolution_status='blocked') if item.feature_id in requested_features else item for item in updated.contradictions),
                tool_reviewer_failures=state.tool_reviewer_failures + tuple(failures),
            )
        merged_history = {row['action_id']: row for row in state.review_history}
        merged_history.update((row['action_id'], row) for row in history)
        merged_observations = {(row.get('observation_id'), row['feature'], row['roi_id']): row for row in state.observed_evidence}
        merged_observations.update(((row.get('observation_id'), row['feature'], row['roi_id']), row) for row in projections)
        updated = replace(
            updated, review_history=tuple(merged_history.values()),
            observation_history=tuple(dict.fromkeys(updated.observation_history + state.observation_history + tuple(observations))),
            observed_evidence=tuple(merged_observations.values()),
        )
        if updated.decision_policy_version == 'two_condition_v1':
            updated = self.evaluate_decision(updated)
            questions.extend(updated.diagnostic_readiness['unresolved_questions'])
        elif updated.evidence_processing_version == 'assessment_v1':
            from .readiness import evaluate_readiness
            readiness = evaluate_readiness(updated, updated.hypotheses, updated.assessment_results,
                                           updated.evidence_effects, updated.evidence_relations,
                                           self.engine.policy.get('assessment_aggregation', {}).get('minimum_assessment_quality', 0.5),
                                           self.engine.policy.get('evidence_margin_threshold', 0.5))
            readiness['normalization'] = updated.diagnostic_readiness.get('normalization', {})
            readiness['policy_sha256'] = self.engine.policy_fingerprint
            updated = replace(updated, diagnostic_readiness=readiness)
            questions.extend(readiness['unresolved_questions'])
        progress = (bool(neutral) or bool(independent) or ledger.snapshot().snapshot_id != before.snapshot_id
                    or updated.review_history != state.review_history
                    or updated.observed_evidence != state.observed_evidence)
        self._save_assessments(updated)
        return EvidenceUpdateResult(updated, ledger.snapshot(), tuple(records), tuple(observations),
                                    unresolved_questions=tuple(questions), progress=progress)

    @staticmethod
    def feature_disagreements(state, snapshot, action):
        records = {record.evidence_id: record for record in snapshot.records}
        output = []
        for relation in state.evidence_relations:
            if relation.relation_type not in ("true_contradiction", "quality_disagreement"):
                continue
            if relation.feature_id not in set(action.target_features):
                continue
            related = [
                records[evidence_id]
                for evidence_id in relation.evidence_ids
                if evidence_id in records
            ]
            if len(related) < 2:
                continue
            observation_ids = []
            for record in related:
                observation_id = dict(record.metadata or {}).get("observation_id") or record.evidence_id
                if observation_id not in observation_ids:
                    observation_ids.append(str(observation_id))
            if len(observation_ids) < 2:
                continue
            row = {
                "feature_id": relation.feature_id,
                "disagreement_kind": (
                    "quality_disagreement"
                    if relation.relation_type == "quality_disagreement"
                    else "status_disagreement"
                ),
                "source_observation_ids": observation_ids,
            }
            if row["disagreement_kind"] == "status_disagreement":
                row["observed_statuses"] = [record.status for record in related]
            else:
                row["observed_evaluabilities"] = [
                    record.feature_evaluability for record in related
                ]
            output.append(row)
        return tuple(output)

    @staticmethod
    def adjudication_targets(state, snapshot, request):
        if not request.model_input.get("feature_disagreements"):
            return {}
        active_ids = set(state.active_evidence_ids)
        snapshot_ids = set(snapshot.evidence_ids)
        output = defaultdict(list)
        requested = set(request.target_features)
        for relation in state.evidence_relations:
            if relation.relation_type not in ("true_contradiction", "quality_disagreement"):
                continue
            if relation.feature_id not in requested:
                continue
            for evidence_id in relation.evidence_ids:
                if evidence_id in active_ids and evidence_id in snapshot_ids:
                    output[relation.feature_id].append(evidence_id)
        return {
            feature_id: tuple(sorted(set(evidence_ids)))
            for feature_id, evidence_ids in output.items()
        }
