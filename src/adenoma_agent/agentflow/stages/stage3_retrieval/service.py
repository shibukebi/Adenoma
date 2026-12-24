from adenoma_agent.agentflow.contracts.validation import L1ValidationError
from adenoma_agent.agentflow.contracts.independent import MODE as INDEPENDENT_MODE, primary_magnification
"""Task selection and physical ROI preparation; never observes or scores evidence."""
import copy
import numpy as np
from dataclasses import replace
from pathlib import Path
from PIL import Image

from adenoma_agent.agentflow.contracts.domain import PlanDecision, ReviewerAction
from adenoma_agent.agentflow.contracts.stages import ObservationTask, RetrievalBatch
from adenoma_agent.agentflow.contracts.stages import RetrievalCompilationResult, RetrievalExecutionBatch
from adenoma_agent.agentflow.contracts.tasks import SCREENING_FEATURES
from adenoma_agent.agentflow.contracts.magnification import PRIMARY_MAGNIFICATION_POLICY, single_primary_magnification
from adenoma_agent.agentflow.contracts.evidence_groups import DYSPLASIA_EVIDENCE, SUBTYPE_EVIDENCE, evidence_group
from .cropper import ROIPreparer, context_matches
from .selection import already_pending, observed_review_status, validate_selection
from .requests import EvidenceRequestAdapter
from .compiler import MorphologyTaskCompiler
from .scheduler import RetrievalScheduler
from .tools import RetrievalToolRegistry, default_retrieval_tool_registry
from .validation import RetrievalPlanValidator
from .mucosa import MucosaAwareCandidatePoolBuilder
from .assessment_planner import ClueAssessmentPlanner
from .task_intent import (
    DYSPLASIA_ASSESSMENT, SHARED_MORPHOLOGY, TaskIntentClassifier,
)


class PatchRetrievalStage:
    def __init__(self, registry, cropper, output_dir=None, selector=None,
                 conch_client=None,
                 compiler=None, scheduler=None, tool_registry=None, request_adapter=None, retrieval_patch_count=5, observation_mode="legacy_json_v1"):
        self.validation_mode="strict"
        self.validation_warnings=[]
        self.observation_mode = observation_mode
        self.retrieval_patch_count = int(retrieval_patch_count)
        if not 1 <= self.retrieval_patch_count <= 5: raise ValueError("retrieval_patch_count must be 1..5")
        self.registry = registry
        self.preparer = ROIPreparer(cropper, output_dir)
        from .focal_selector import CompiledTaskSelector
        self.selector = selector if selector is not None else CompiledTaskSelector()
        self.conch_client = conch_client
        self.request_adapter = request_adapter or EvidenceRequestAdapter()
        self.tool_registry = tool_registry or getattr(compiler, "registry", None) or default_retrieval_tool_registry()
        self.compiler = compiler or MorphologyTaskCompiler(registry=self.tool_registry)
        self.validator = RetrievalPlanValidator(self.tool_registry)
        self.scheduler = scheduler or RetrievalScheduler(self.tool_registry)
        self.mucosa_pool_builder = MucosaAwareCandidatePoolBuilder()

    def retrieve_reference(self, plan, adapter, output_dir=None):
        """Optional legacy reference sidecar; does not claim model consumption."""
        if plan.stop or plan.selected_action is None:
            return plan
        try:
            bundle = adapter.retrieve_for_action(
                plan.selected_action, question=plan.selected_question,
                candidate_hypothesis_ids=tuple(
                    plan.selected_question.discriminates[:2]
                    if plan.selected_question is not None and plan.selected_question.discriminates
                    else (item.hypothesis_id for item in plan.ranked_hypotheses[:2])
                ),
            )
            trace = {"status": "available", "retrieval_id": bundle.provenance.retrieval_id,
                     "result_count": len(bundle.items), "backend": bundle.provenance.backend,
                     "query_hash": bundle.provenance.query_hash, "model_consumed": False}
            if output_dir:
                sidecar = Path(output_dir) / "morphology" / (plan.plan_id + ".json")
                bundle.write_reviewer_sidecar(sidecar, request_id=plan.plan_id)
                trace["sidecar_path"] = str(sidecar)
        except (OSError, RuntimeError, ValueError) as exc:
            trace = {"status": "unavailable", "error": str(exc)}
        return replace(plan, priority_trace=dict(plan.priority_trace, morphology_retrieval=trace))

    def build_mucosa_candidate_pool(self, *, wsi_id, artifact_ref, slide_dimensions=None,
                                    min_mucosa_coverage=None):
        builder = self.mucosa_pool_builder
        if min_mucosa_coverage is not None:
            builder = MucosaAwareCandidatePoolBuilder(min_mucosa_coverage=min_mucosa_coverage,
                enable_serial_section_dedup=self.mucosa_pool_builder.enable_serial_section_dedup,
                serial_section_min_candidates=self.mucosa_pool_builder.serial_section_min_candidates)
        builder.single_image=self.validation_mode=='research' and self.observation_mode==INDEPENDENT_MODE
        builder.validation_mode=self.validation_mode
        return builder.build(wsi_id=wsi_id, artifact_ref=artifact_ref, slide_dimensions=slide_dimensions)

    def compile_retrieval(self, *, planning_result=None, mandatory_task=None,
                          case_id, round_id=0, output_dir=None,
                          previous_failures=(), budget=None):
        """Compile retrieval strategy without changing the source plan or task."""
        requests = self.request_adapter.adapt(
            planning_result=planning_result, mandatory_task=mandatory_task,
        )
        return self.compiler.compile(
            requests,
            case_id=case_id,
            round_id=round_id,
            output_dir=output_dir,
            source_plan_ref=(getattr(planning_result, "invocation_id", None)
                             if planning_result is not None else None),
            previous_failures=previous_failures,
            budget=budget,
        )

    def execute_retrieval(self, compilation, *, context=None, output_dir=None,
                          max_operations=None):
        if not isinstance(compilation, RetrievalCompilationResult):
            raise TypeError("execute_retrieval expects RetrievalCompilationResult")
        report = self.validator.validate(
            compilation.plan,
            self.request_adapter.adapt(),
            available_request_ids=compilation.plan.request_ids,
            available_magnifications=(context or {}).get("available_magnifications"),
        )
        if not report["valid"]:
            return RetrievalExecutionBatch(
                compilation.plan.plan_id, "blocked", (),
                {"reason": "retrieval_plan_validation_failed", "errors": report["errors"]},
            )
        if compilation.plan.status != "ready_for_execution":
            return RetrievalExecutionBatch(
                compilation.plan.plan_id, "blocked", (),
                {"reason": "retrieval_plan_not_executable", "status": compilation.plan.status},
            )
        return self.scheduler.execute(
            compilation.plan, context=context, output_dir=output_dir,
            max_operations=max_operations,
        )

    def compile_and_execute(self, **kwargs):
        """Convenience API; returns both compilation and execution provenance."""
        output_dir = kwargs.get("output_dir")
        execution_kwargs = {
            key: kwargs.pop(key) for key in tuple(kwargs)
            if key in ("context", "max_operations")
        }
        execution_kwargs["output_dir"] = output_dir
        compilation = self.compile_retrieval(**kwargs)
        execution = self.execute_retrieval(compilation, **execution_kwargs)
        return compilation, execution

    def select_plan(self, result, *, state, snapshot, candidates, ranked, round_index,
                    max_actions, availability, mandatory_task=None):
        intent_decisions = TaskIntentClassifier().classify_plan(result.parsed_plan or {})
        intent_by_clue = {item.clue_id: item for item in intent_decisions}
        mandatory_task_id = getattr(mandatory_task, "task_id", None)
        task_intents = []
        supplemental_suggestions = []
        clues = tuple((result.parsed_plan or {}).get("morphology_clues") or ())
        for decision in intent_decisions:
            clue = next((row for row in clues if str(row.get("clue_id")) == decision.clue_id), {})
            row = decision.to_dict()
            row["linked_mandatory_task_id"] = (
                mandatory_task_id if decision.mandatory_task_role != "none" else None
            )
            row["source_clue"] = dict(clue)
            task_intents.append(row)
            if decision.mandatory_task_role != "none" and mandatory_task_id:
                supplemental_suggestions.append({
                    "suggestion_id": decision.suggestion_id(mandatory_task_id, clue),
                    "clue_id": decision.clue_id,
                    "intent": decision.intent,
                    "task_purpose": decision.task_purpose,
                    "pipeline": decision.pipeline,
                    "rationale": decision.rationale,
                    "source_pointer": decision.source_pointer,
                    "attached_to_task_id": mandatory_task_id,
                    "status": "proposed",
                    "review_status": "pending",
                    "clue": dict(clue),
                })
        trace = {'observation_metadata': {k:state.case_context[k] for k in ('specimen_site','downstream_task','observation_metadata_source') if k in state.case_context}, 'stage2_invocation_id': result.invocation_id, 'stage2_status': result.status,
                 'stage2_attempts': [dict(item) for item in result.attempts],
                 'task_intents': task_intents,
                 'task_intent_suggestions': supplemental_suggestions,
                 'task_intent_contract': 'task_intent_v1',
                 }
        if result.attempts:
            trace['stage2_attempt_id'] = 'attempt_{0:02d}'.format(result.attempts[-1]['attempt'])
        if self.selector is None:
            return PlanDecision(
                'PLAN_STAGE2_{0}_{1}'.format(snapshot.snapshot_id, state.state_version), snapshot.snapshot_id,
                'stop', ranked, None, None, True, 'no_useful_action',
                input_state_id=state.state_id, termination_status='unresolved_stop',
                unresolved_questions=('Stage 2 plan is saved; an explicit Stage 3 selector is required.',),
                priority_trace=dict(trace, reason='stage3_selector_not_configured'),
            )
        candidates = self._augment_image_qc(candidates)
        supplied = copy.deepcopy(result)
        adaptation={}
        from .validation import adapt_magnification
        for clue in supplied.parsed_plan.get('morphology_clues',[]):
            req=clue.get('observation_requirements') or {}
            requested=primary_magnification(req)
            try:actual,warning=adapt_magnification(requested,{r.scale for r in candidates},validation_mode=self.validation_mode)
            except ValueError:continue
            if warning:
                adaptation[clue['clue_id']]=warning
                if 'magnification' in req:req['magnification']=actual
                else:req['recommended_magnification']=[actual]
        supplied_before=supplied.to_dict()
        self.selector.validation_mode=self.validation_mode
        selected = self.selector.select(
            supplied, agent_state=state, snapshot=snapshot, roi_candidates=candidates,
            round_index=round_index, max_actions=max_actions, reviewer_availability=availability,
        )
        trace['validation_warnings']=list(result.validation.get('warnings',[]))+list(adaptation.values())+self.validation_warnings
        if supplied.to_dict() != supplied_before:
            raise ValueError('Stage 3 modified its copy of the original Stage 2 plan')
        if not isinstance(selected, PlanDecision) or selected.snapshot_id != snapshot.snapshot_id or selected.input_state_id != state.state_id:
            raise ValueError('Stage 3 returned a mismatched selection contract')
        if selected.termination_status == 'sufficient_evidence_stop':
            raise ValueError('Stage 3 cannot replace the independent evidence stop policy')
        if selected.ranked_hypotheses and tuple(x.hypothesis_id for x in selected.ranked_hypotheses) != tuple(x.hypothesis_id for x in ranked):
            raise ValueError('Stage 3 cannot change the supplied hypothesis order or candidate boundary')
        if not selected.stop:
            clues = result.parsed_plan['morphology_clues']
            actions = tuple(selected.selected_actions or (selected.selected_action,))
            remaining_budget = max(0, int(max_actions) - int(round_index))
            if len(actions) > remaining_budget:
                raise ValueError('Stage 3 selected more actions than the remaining runtime budget')
            supplied_clue_ids = list(selected.priority_trace.get('stage2_clue_ids') or ())
            if not supplied_clue_ids and selected.priority_trace.get('stage2_clue_id'):
                supplied_clue_ids = [selected.priority_trace['stage2_clue_id']]
            if len(supplied_clue_ids) != len(actions):
                raise ValueError('Stage 3 batch selection requires one original clue_id per selected action')
            assessment_tasks, planner_specs = ClueAssessmentPlanner(validation_mode=self.validation_mode).plan_with_tasks(
                result.parsed_plan, infer_missing=True,
            )
            specs_by_clue = {str(spec.clue_id): spec for spec in planner_specs}
            action_traces = []
            normalized_actions = []
            for action, clue_id in zip(actions, supplied_clue_ids):
                clue = next((item for item in clues if item['clue_id'] == clue_id), None)
                if clue is None:
                    raise ValueError('Stage 3 action must reference an original Stage 2 clue_id')
                roi = self.preparer.roi_by_id(candidates, action.roi_id)
                # Stage 2 owns medical requirements; the registry only constrains execution.
                if action.reviewer_id != 'QualityMucosaReviewer' and not (specs_by_clue.get(str(clue_id)) and specs_by_clue[str(clue_id)].assessment_type == 'COMPOSITIONAL_RATIO'):
                    requirements = clue.get('observation_requirements') or {}
                    requested = (primary_magnification(requirements),)
                    if not requested or float(action.scale) not in requested:
                        if clue_id not in adaptation or float(action.scale)!=adaptation[clue_id]['actual_magnification']:raise ValueError('Stage 3 execution scale does not satisfy Stage 2 requested magnifications')
                    if not clue.get('morphological_definition') or not requirements.get('required_anatomical_context'):
                        raise ValueError('Stage 2 morphology definition and anatomical context are required')
                    if self.observation_mode!=INDEPENDENT_MODE and requirements.get('local_roi_assessability') == 'not_assessable' and not requirements.get('context_requirements'):
                        raise ValueError('Nonlocal observation requires explicit Stage 2 context images')
                    # Only explicit Stage 2 component references may retain registered IDs.
                    source_spec = next((row for row in result.parsed_plan.get('clue_assessment_specs', ())
                                        if row.get('clue_id') == clue_id), None)
                    targets = tuple(source_spec['target_components']) if source_spec else ('clue:' + str(clue_id),)
                    action = replace(action, target_features=targets,
                                     reviewer_id='MorphologyReviewer', task_profile='free_morphology_observation',
                                     goal='Determine whether the requested morphology is present in the supplied images.')
                validate_selection(action, roi, self.registry, state.review_history,single_image=self.validation_mode=='research' and self.observation_mode==INDEPENDENT_MODE)
                normalized_actions.append(action)
                assessment_spec = None
                spec = specs_by_clue.get(str(clue_id))
                if spec is not None:
                    assessment_spec = spec.to_dict()
                    assessment_spec['clue_ids'] = list(next(
                        task.clue_ids for task in assessment_tasks if task.task_id == spec.assessment_task_id
                    ))
                action_trace = {
                    'action_id': action.action_id,
                    'stage2_clue_id': clue_id,
                    'stage2_feature_name': clue['feature_name'],
                    'stage2_morphological_definition': clue.get('morphological_definition'),
                    'evaluation_scope': clue.get('evaluation_scope'),
                    'absence_significance': clue.get('absence_significance'),
                    'supports_if_present': copy.deepcopy(clue.get('supports_if_present', [])),
                    'opposes_if_present': copy.deepcopy(clue.get('opposes_if_present', [])),
                    'hypotheses_mapping': copy.deepcopy(result.hypothesis_mapping),
                    'scope_rationale': clue.get('scope_rationale'),
                    'visual_options': copy.deepcopy(clue.get('visual_options')),
                    'stage2_observation_goal': clue.get('observation_goal') or 'Determine whether the following morphology is present: ' + str(clue['feature_name']),
                    'planned_scales': [primary_magnification(clue.get('observation_requirements') or {})],
                    'requested_scales': [action.scale] if clue_id in adaptation else [primary_magnification(clue.get('observation_requirements') or {})],
                    'magnification_adapted': clue_id in adaptation,
                    'anatomical_context': (clue.get('observation_requirements') or {}).get('required_anatomical_context'),
                    'context_requirements': list((clue.get('observation_requirements') or {}).get('context_requirements', ())),
                    'observation_requirements': dict(clue.get('observation_requirements') or {}),
                    'evidence_group': SUBTYPE_EVIDENCE,
                    'pipeline_id': 'MORPHOLOGY',
                    'source_target_features': list(action.target_features),
                    'registered_target_features': (list(action.target_features) if action.reviewer_id == 'MorphologyReviewer'
                        and any(row.get('clue_id') == clue_id for row in result.parsed_plan.get('clue_assessment_specs', ())) else []),
                    'execution_scale_reason': 'Selected ROI scale equals the single Stage 2 primary magnification',
                    'stage2_retrieval_description': clue.get('retrieval_description'),
                    'stage2_clue_pointer': '/morphology_clues/{0}'.format(clues.index(clue)),
                    'assessment_type': assessment_spec.get('assessment_type') if assessment_spec else None,
                    'assessment_spec': assessment_spec,
                    'assessment_route': (
                        'conch_zero_shot_all_patches'
                        if assessment_spec and assessment_spec.get('assessment_type') == 'COMPOSITIONAL_RATIO'
                        else 'roi_retrieval_vlm'
                    ),
                }
                if action.task_profile == 'free_morphology_observation':
                    action_trace['observation_mode'] = 'dynamic_morphology'
                intent = intent_by_clue.get(str(clue_id))
                if intent is not None:
                    action_trace.update(
                        task_intent=intent.intent,
                        task_purpose=intent.task_purpose,
                        linked_mandatory_task_id=(
                            mandatory_task_id if intent.mandatory_task_role != "none" else None
                        ),
                    )
                action_traces.append(action_trace)
            trace.update(
                stage2_clue_ids=list(supplied_clue_ids),
                stage2_feature_names=[row['stage2_feature_name'] for row in action_traces],
                selected_action_count=len(actions),
                selected_action_traces=action_traces,
            )
            if len(actions) == 1:
                trace.update(
                    stage2_clue_id=action_traces[0]['stage2_clue_id'],
                    stage2_feature_name=action_traces[0]['stage2_feature_name'],
                    stage2_clue_pointer=action_traces[0]['stage2_clue_pointer'],
                    assessment_type=action_traces[0]['assessment_type'],
                    assessment_spec=action_traces[0]['assessment_spec'],
                    assessment_route=action_traces[0]['assessment_route'],
                )
        selected = replace(
            selected, ranked_hypotheses=ranked,
            selected_actions=(tuple(normalized_actions) if not selected.stop and 'normalized_actions' in locals() else
                             tuple(selected.selected_actions or (selected.selected_action,))
                             if not selected.stop else ()),
            priority_trace=dict(selected.priority_trace, **trace),
        )
        if not selected.stop:
            traces = {row.get("action_id"): row for row in selected.priority_trace.get("selected_action_traces", ())}
            allowed_actions = tuple(
                action for action in selected.selected_actions
                if (
                    intent_by_clue.get(str(traces.get(action.action_id, {}).get("stage2_clue_id"))) is None
                    or mandatory_task_id is None
                    or intent_by_clue[str(traces.get(action.action_id, {}).get("stage2_clue_id"))].intent
                    != DYSPLASIA_ASSESSMENT
                )
            )
            dropped = tuple(
                action for action in selected.selected_actions if action not in allowed_actions
            )
            if dropped and mandatory_task_id:
                selected_trace = dict(selected.priority_trace,
                    task_intent_dropped_action_ids=[action.action_id for action in dropped],
                    task_intent_dropped_reason="dysplasia_clue_attached_to_existing_mandatory_task",
                )
                if not allowed_actions:
                    selected = PlanDecision(
                        selected.plan_id, selected.snapshot_id, "stop", selected.ranked_hypotheses,
                        None, None, True, "no_useful_action",
                        unresolved_questions=(
                            "Stage 2 Dysplasia clue was attached as a supplemental proposal to the existing Mandatory Assessment.",
                        ), input_state_id=selected.input_state_id,
                        termination_status="unresolved_stop", priority_trace=selected_trace,
                        caused_by_evidence_ids=selected.caused_by_evidence_ids,
                        active_relation_ids=selected.active_relation_ids,
                    )
                else:
                    selected = replace(
                        selected, selected_action=allowed_actions[0], selected_actions=allowed_actions,
                        priority_trace=selected_trace,
                    )
        if not selected.stop:
            selected = self._rerank_focal_action(selected, result, candidates)
        return selected

    def _augment_image_qc(self, candidates):
        if self.validation_mode=='research':
            readable=[]
            for roi in candidates:
                try:
                    prepared=self.preparer.prepare(roi)
                    with Image.open(prepared.image_path) as image:
                        image.load()
                        if min(image.size)<=0:raise ValueError('Invalid resolution')
                    readable.append(replace(prepared,metadata=dict(prepared.metadata,roi_qc_status=prepared.metadata.get('roi_qc_status','fail'))))
                except L1ValidationError:raise
                except (OSError,ValueError) as exc:self.validation_warnings.append(dict(code='unreadable_image_skipped',roi_id=roi.roi_id,reason=str(exc)))
            return tuple(readable)
        """Add cheap image QC after mask QC, without any learned model."""
        out = []
        thresholds = {2.5: 0.03, 5.0: 0.15, 10.0: 0.10, 20.0: 0.15}
        for roi in candidates:
            status = roi.metadata.get("roi_qc_status", "unavailable")
            metadata = dict(roi.metadata)
            path = roi.image_path or metadata.get("image_path")
            try:
                if not path:
                    prepared = self.preparer.prepare(roi)
                    path = prepared.image_path
                with Image.open(path).convert("RGB") as image:
                    arr = np.asarray(image.resize((128, 128)))
                mean = arr.mean(axis=2)
                sat = arr.max(axis=2) - arr.min(axis=2)
                # H&E-like tissue proxy: colored tissue or genuinely dark
                # tissue; near-white low-saturation background stays false.
                tissue = ((mean < 235.0) & (sat > 8.0)) | (mean < 210.0)
                h, w = tissue.shape
                border = np.zeros_like(tissue, dtype=bool)
                margin = max(1, int(round(min(h, w) * 0.15)))
                border[:margin] = border[-margin:] = True
                border[:, :margin] = border[:, -margin:] = True
                central = tissue[margin:-margin, margin:-margin]
                image_tissue = float(tissue.mean())
                central_tissue = float(central.mean()) if central.size else image_tissue
                border_concentration = float((tissue & border).sum() / max(1, tissue.sum()))
                image_status = "pass" if image_tissue >= thresholds.get(float(roi.scale), 0.10) else "fail"
                if status == "pass" and image_status == "fail":
                    status, reason = "fail", "image_tissue_below_role_threshold"
                else:
                    reason = metadata.get("roi_qc_report", {}).get("failure_reason")
                mask_tissue = metadata.get("roi_tissue_fraction")
                disagreement = (mask_tissue is not None and
                                abs(float(mask_tissue) - image_tissue) >= 0.50)
                if disagreement:
                    reason = "mask_image_disagreement"
                metadata.update({"image_tissue_fraction": image_tissue,
                                 "central_tissue_fraction": central_tissue,
                                 "border_concentration": border_concentration,
                                 "mask_image_disagreement": disagreement,
                                 "roi_qc_status": status,
                                 "roi_qc_failure_reason": reason,
                                 "image_qc_policy_version": "basic_roi_image_qc_v1"})
                report = dict(metadata.get("roi_qc_report") or {})
                report.update({"image_tissue_fraction": image_tissue,
                               "central_tissue_fraction": central_tissue,
                               "border_concentration": border_concentration,
                               "mask_image_disagreement": disagreement,
                               "status": status, "failure_reason": reason})
                metadata["roi_qc_report"] = report
            except (OSError, ValueError, TypeError):
                metadata.update({"roi_qc_status": "unavailable",
                                 "roi_qc_failure_reason": "image_qc_unavailable",
                                 "image_qc_policy_version": "basic_roi_image_qc_v1"})
            out.append(replace(roi, metadata=metadata))
        return tuple(out)

    def _rerank_focal_action(self, selected, result, candidates):
        """Rank compiled focal tasks; selector ROI/quality never narrows retrieval."""
        traces = {row['action_id']: row for row in selected.priority_trace['selected_action_traces']}
        actions, audits, failures = [], {}, []
        for action in selected.selected_actions:
            task = traces[action.action_id]
            if task.get('assessment_type') == 'COMPOSITIONAL_RATIO':
                actions.append(action)
                continue
            winner, audit = self.rank_focal_candidates(
                action, candidates, description=task.get('stage2_retrieval_description'),
                scales=task['requested_scales'], contexts=() if self.observation_mode==INDEPENDENT_MODE else task['context_requirements'])
            audit.update(task_identity=task)
            audit['shared_source_action_ids'] = [a.action_id for a in actions if winner is not None and a.roi_id == winner.roi_id]
            audits[action.action_id] = audit
            if winner is None:
                failures.append(dict(action_id=action.action_id, **audit))
                continue
            actions.append(replace(action, roi_id=winner.roi_id, scale=winner.scale,
                score=audit['selected_score'], score_components={'conch_similarity': audit['selected_score']}))
        for action in actions:
            if action.action_id in audits:
                audits[action.action_id]['shared_source_action_ids'] = [a.action_id for a in actions
                    if a.roi_id == action.roi_id and a.action_id != action.action_id]
        trace = dict(selected.priority_trace, conch_focal_retrieval=audits, retrieval_failures=failures)
        if failures:trace.setdefault('validation_warnings',[]).append(dict(level='L2',code='incomplete_plan_warning',failed_actions=[f['action_id'] for f in failures]))
        if not actions:
            return replace(selected, decision='stop', stop=True, selected_action=None, selected_actions=(),
                stop_reason='focal_retrieval_failed', termination_status='unresolved_stop', priority_trace=trace)
        return replace(selected, selected_action=actions[0], selected_actions=tuple(actions), priority_trace=trace)

    def rank_focal_candidates(self, action, candidates, *, description, scales, contexts=()):
        import hashlib
        import math
        from adenoma_agent.agentflow.contracts.neutral import MODE
        audit = dict(selection_method='conch_similarity', query=description,
            query_sha256=hashlib.sha256(str(description or '').encode()).hexdigest(),
            requested_scales=list(scales) if isinstance(scales,(list,tuple)) else scales, primary_magnification_policy=PRIMARY_MAGNIFICATION_POLICY,
            candidate_count=len(candidates), excluded=[],
            attempted_candidate_ids=[], cache_reuse=False, model_call_attempted=False,
            protocol='conch_cosine_v1', score_definition='cosine_l2_image_text',
            model_version=getattr(self.conch_client, 'model_version', None))
        eligible, rows = [], []
        try:
            primary_scale=single_primary_magnification(scales)
            from .validation import adapt_magnification
            primary_scale,warning=adapt_magnification(primary_scale,{r.scale for r in candidates},validation_mode=self.validation_mode)
            if warning:audit.update(warning)
            audit['primary_magnification']=primary_scale
            if not isinstance(description, str) or not description.strip():
                raise ValueError('missing_stage2_retrieval_description')
            if len({r.roi_id for r in candidates}) != len(candidates):
                if self.observation_mode not in (MODE,INDEPENDENT_MODE):raise ValueError('duplicate_candidate_ids')
                unique={}
                for roi in candidates:
                    if roi.roi_id in unique:
                        if roi!=unique[roi.roi_id]:raise L1ValidationError('conflicting_duplicate_roi_identity')
                        audit['excluded'].append(dict(roi_id=roi.roi_id,reason='duplicate_roi'))
                    unique[roi.roi_id]=roi
                candidates=tuple(unique.values())
            task_anchor=next((r for r in candidates if r.roi_id==action.roi_id),None)
            for roi in candidates:
                reason = None
                if self.observation_mode in (MODE,INDEPENDENT_MODE) and task_anchor and (roi.slide_id!=task_anchor.slide_id or roi.metadata.get('lesion_id')!=task_anchor.metadata.get('lesion_id')):
                    audit['excluded'].append(dict(roi_id=roi.roi_id,reason='incompatible_case_or_lesion_scope'));continue
                if float(roi.scale) != primary_scale: reason = 'scale'
                elif roi.allowed_reviewers and action.reviewer_id not in roi.allowed_reviewers: reason = 'authorization'
                elif roi.metadata.get('roi_qc_status') != 'pass': reason = roi.metadata.get('roi_qc_failure_reason') or 'qc_failed_or_unavailable'
                else:
                    for requirement in contexts:
                        matches = [c for c in candidates if context_matches(roi, c, requirement['view_role'])
                            and float(c.scale) in requirement['allowed_magnifications'] and c.metadata.get('roi_qc_status') == 'pass']
                        if not matches: reason = 'context_unavailable'; break
                        self.preparer.prepare(sorted(matches, key=lambda c: c.roi_id)[0])
                if reason:
                    audit['excluded'].append(dict(roi_id=roi.roi_id, reason=reason)); continue
                try:
                    prepared = self.preparer.prepare(roi)
                    if not prepared.image_sha256: raise ValueError('image_hash_unavailable')
                except Exception as exc:
                    audit['excluded'].append(dict(roi_id=roi.roi_id, reason=str(exc))); continue
                eligible.append(roi)
                rows.append(dict(patch_id=roi.roi_id, roi_id=roi.roi_id, image_path=prepared.image_path,
                    image_sha256=prepared.image_sha256, magnification=roi.scale, bbox=list(roi.level0_bbox)))
            audit['attempted_candidate_ids'] = [r['roi_id'] for r in rows]
            audit['excluded_count'] = len(audit['excluded'])
            audit['qc_excluded_count'] = sum(r['reason'] not in ('scale', 'authorization', 'context_unavailable') for r in audit['excluded'])
            if not rows: raise ValueError('no_eligible_candidates')
            if self.conch_client is None: raise ValueError('conch_client_not_configured')
            audit['model_call_attempted'] = True
            ranking = list(self.conch_client.rank_focal_presence(rows, clue=description))
            if not ranking:raise ValueError('retrieval_no_hits')
            ids = [r['roi_id'] for r in ranking]
            if len(set(ids)) != len(ids) or set(ids) != set(audit['attempted_candidate_ids']):
                raise L1ValidationError('invalid_conch_candidate_ids')
            if any(not math.isfinite(float(r['conch_similarity'])) for r in ranking):
                raise L1ValidationError('nonfinite_conch_similarity')
            ranking.sort(key=lambda r: (-float(r['conch_similarity']), r['roi_id']))
            from adenoma_agent.agentflow.contracts.neutral import MODE
            by_id = {r['roi_id']:r for r in rows}
            anchor = next(r for r in eligible if r.roi_id == ranking[0]['roi_id'])
            selected, hashes, boxes = [], set(), set()
            for rank, entry in enumerate(ranking,1):
                roi = next(r for r in eligible if r.roi_id == entry['roi_id'])
                row = by_id[roi.roi_id]
                if self.observation_mode in (MODE,INDEPENDENT_MODE):
                    if roi.slide_id != anchor.slide_id or roi.metadata.get('lesion_id') != anchor.metadata.get('lesion_id'):
                        audit['excluded'].append(dict(roi_id=roi.roi_id,reason='incompatible_case_or_lesion_scope'));continue
                    boxkey=(roi.slide_id,roi.scale,tuple(roi.level0_bbox))
                    if row['image_sha256'] in hashes or boxkey in boxes:
                        audit['excluded'].append(dict(roi_id=roi.roi_id,reason='duplicate_image_source'));continue
                    hashes.add(row['image_sha256']);boxes.add(boxkey)
                selected.append(dict(row,retrieval_rank=rank,conch_similarity=float(entry['conch_similarity'])))
                if len(selected)>=(self.retrieval_patch_count if self.observation_mode in (MODE,INDEPENDENT_MODE) else 1):break
            winner = next(r for r in eligible if r.roi_id == selected[0]['roi_id'])
            overlaps=[]
            for i,left in enumerate(selected):
                for right in selected[i+1:]:
                    a,b=left['bbox'],right['bbox']
                    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
                    shared=set(next(r for r in eligible if r.roi_id==left['roi_id']).source_patch_ids)&set(next(r for r in eligible if r.roi_id==right['roi_id']).source_patch_ids)
                    if intersection or shared:overlaps.append(dict(patch_ids=[left['roi_id'],right['roi_id']],intersection_level0_area=intersection,shared_source_patch_ids=sorted(shared)))
            audit.update(selected_patches=selected,actual_patch_count=len(selected),requested_patch_count=self.retrieval_patch_count if self.observation_mode in (MODE,INDEPENDENT_MODE) else 1,
                         patch_count_shortfall=len(selected)<self.retrieval_patch_count,overlaps=overlaps,independent_sampling=False)
            audit.update(status='success', ranked_candidates=ranking, selected_roi=next(r for r in rows if r['roi_id'] == winner.roi_id),
                selected_score=float(ranking[0]['conch_similarity']))
            return winner, audit
        except OSError:raise
        except L1ValidationError:raise
        except Exception as exc:
            audit.update(status='retrieval_failure', reason=str(exc))
            return None, audit

    def run(self, plan, *, case_id, round_id, candidates, origin='llm_plan', feature_disagreements=(), history=()):
        if plan.stop or not plan.selected_actions:
            return RetrievalBatch(unexecuted=({'reason': plan.stop_reason or 'no_selected_action'},))
        tasks, unexecuted = [], []
        traces = {row.get('action_id'): row for row in plan.priority_trace.get('selected_action_traces', ())}
        disagreements_by_action = feature_disagreements if isinstance(feature_disagreements, dict) else {}
        for action in plan.selected_actions:
            if origin == 'llm_plan' and not plan.priority_trace.get('conch_focal_retrieval') and already_pending(action, history):
                status = observed_review_status(action, history)
                unexecuted.append({'reason': 'already_observed_pending_review' if status == 'pending' else 'already_observed_accepted', 'roi_id': action.roi_id,
                                   'action_id': action.action_id})
                continue
            action_trace = dict(traces.get(action.action_id) or {})
            assessment_spec = dict(action_trace.get('assessment_spec') or {})
            assessment_type = str(assessment_spec.get('assessment_type') or 'FOCAL_PRESENCE')
            assessment_route = ('conch_zero_shot_all_patches'
                                if assessment_type == 'COMPOSITIONAL_RATIO' else 'roi_retrieval_vlm')
            if assessment_route=='roi_retrieval_vlm' and 'requested_scales' in action_trace:
                primary_scale=single_primary_magnification(action_trace['requested_scales'])
                if float(action.scale)!=primary_scale:raise ValueError('Action does not match the single primary magnification')
            roi = self.preparer.roi_by_id(candidates, action.roi_id)
            provenance = {key: value for key, value in plan.priority_trace.items()
                          if key not in ('conch_focal_retrieval', 'retrieval_failures')}
            provenance.update(action_trace)
            provenance['assessment_route'] = assessment_route
            provenance['evidence_group'] = (SUBTYPE_EVIDENCE if assessment_route == 'conch_zero_shot_all_patches'
                                            else evidence_group(action_trace))
            action_disagreements = disagreements_by_action.get(action.action_id, ())
            if assessment_route == 'conch_zero_shot_all_patches':
                from adenoma_agent.architecture_baselines.hierarchical import is_compatible_ratio_components, HIERARCHICAL_VERSION
                if is_compatible_ratio_components(assessment_spec.get('target_components', ())):
                    assessment_spec['protocol_id'] = HIERARCHICAL_VERSION
                tasks.append(ObservationTask(
                    action.action_id, case_id, round_id, origin, plan.plan_id, plan.snapshot_id,
                    action, roi, tuple(), plan.selected_question, tuple(action_disagreements), provenance,
                    assessment_route=assessment_route, assessment_spec=assessment_spec,
                ))
                continue
            profile = self.registry.profile(action.reviewer_id, action.task_profile)
            if self.observation_mode==INDEPENDENT_MODE:
                contexts=()
            elif action.reviewer_id == 'MorphologyReviewer':
                contexts = []
                for requirement in (() if self.observation_mode==INDEPENDENT_MODE else action_trace.get('context_requirements', ())):
                    role = requirement['view_role']
                    matches = [item for item in candidates
                               if context_matches(roi, item, role)
                               and float(item.scale) in requirement['allowed_magnifications']]
                    matches = [item for item in matches if item.metadata.get("roi_qc_status") == "pass"]
                    matches.sort(key=lambda item: item.roi_id)
                    if not matches:
                        raise ValueError('Unsatisfied Stage 2 context requirement: ' + role)
                    contexts.append((role, self.preparer.prepare(matches[0])))
                contexts = tuple(contexts)
            else:
                contexts = tuple((role, self.preparer.prepare(context))
                                 for role, context in self.preparer.context_views(roi, candidates, profile))
            selected_patches, group_contexts = (), ()
            from adenoma_agent.agentflow.contracts.neutral import MODE
            if self.observation_mode in (MODE,INDEPENDENT_MODE):
                audit = plan.priority_trace.get('conch_focal_retrieval',{}).get(action.action_id,{})
                chosen = audit.get('selected_patches',())
                if not chosen: raise ValueError('Neutral group requires real ranked patch selections')
                selected_patches=tuple(self.preparer.prepare(self.preparer.roi_by_id(candidates,r['roi_id'])) for r in chosen)
                if any(r.slide_id!=roi.slide_id or r.metadata.get('lesion_id')!=roi.metadata.get('lesion_id') for r in selected_patches):
                    raise L1ValidationError('Incompatible group case/scope')
                group_contexts=[];links=[]
                for patch in selected_patches:
                    requirements=action_trace.get('context_requirements',())
                    if self.observation_mode==INDEPENDENT_MODE:
                        required_views=[]
                    elif action.reviewer_id!='MorphologyReviewer':
                        required_views=self.preparer.context_views(patch,candidates,profile)
                    else:
                        required_views=[]
                        for requirement in requirements:
                            matches=sorted((c for c in candidates if context_matches(patch,c,requirement['view_role'])
                                and float(c.scale) in requirement['allowed_magnifications'] and c.metadata.get('roi_qc_status')=='pass'
                                and c.slide_id==patch.slide_id and c.metadata.get('lesion_id')==patch.metadata.get('lesion_id')),key=lambda c:c.roi_id)
                            if not matches:raise ValueError('Unsatisfied group context for '+patch.roi_id)
                            required_views.append((requirement['view_role'],matches[0]))
                    for role,context in required_views:
                        group_contexts.append((role,self.preparer.prepare(context)))
                        links.append(dict(patch_id=patch.roi_id,context_patch_id=context.roi_id,role=role))
                primary_scale=single_primary_magnification(action_trace.get('requested_scales'))
                if any(float(r.scale)!=primary_scale for r in selected_patches):raise ValueError('Selected patches violate the single primary magnification')
                provenance.update(observation_mode=self.observation_mode,primary_magnification=primary_scale,primary_magnification_policy=PRIMARY_MAGNIFICATION_POLICY,retrieval_patch_count=self.retrieval_patch_count,
                    selected_patch_ranking=chosen,group_overlaps=audit.get('overlaps',[]),group_context_links=links)
            if getattr(self,'mcq_settings',None):
                settings = self.mcq_settings
                group_contexts = [('roi_context', self.preparer.cropper.crop_context(
                    patch,self.preparer.output_dir,magnification=settings.get('context_magnification',5),
                    pixels=settings.get('context_pixels',256))) for patch in selected_patches]
                provenance['response_format'] = 'mcq_roi_context_v1'
            tasks.append(ObservationTask(
                action.action_id, case_id, round_id, origin, plan.plan_id, plan.snapshot_id,
                action, self.preparer.prepare(roi), contexts, plan.selected_question,
                tuple(action_disagreements), provenance,
                assessment_route=assessment_route, assessment_spec=assessment_spec,
                selected_patches=selected_patches,group_context_views=tuple(group_contexts),
            ))
        return RetrievalBatch(tuple(tasks), tuple(unexecuted),
                              {'selected_action_count': len(plan.selected_actions),
                               'prepared_task_count': len(tasks),
                               'selected_patch_count': sum(len(t.selected_patches or (t.primary_roi,)) for t in tasks if t.assessment_route=='roi_retrieval_vlm'),
                               'planned_joint_vlm_calls': sum(t.assessment_route=='roi_retrieval_vlm' for t in tasks)})

    def mandatory_candidates(self, candidates):
        by_id = {roi.roi_id: roi for roi in candidates}
        eligible = []
        for roi in candidates:
            parent = by_id.get(roi.metadata.get('parent_roi_id'))
            if roi.scale != 20 or roi.metadata.get('roi_qc_status', 'pass') != 'pass' or not parent or parent.scale != 10 or parent.slide_id != roi.slide_id or parent.metadata.get('roi_qc_status', 'pass') != 'pass':
                continue
            child_box, parent_box = roi.level0_bbox, parent.level0_bbox
            contained = parent_box[0] <= child_box[0] and parent_box[1] <= child_box[1] and parent_box[2] >= child_box[2] and parent_box[3] >= child_box[3]
            if contained and (not roi.allowed_reviewers or 'DysplasiaReviewer' in roi.allowed_reviewers):
                eligible.append((roi, parent))
        return sorted(eligible, key=lambda pair: pair[0].roi_id)

    def prepare_mandatory(self, assessment, roi, parent, attempt_id, artifact_dir=None):
        primary = self.preparer.prepare(roi)
        primary = replace(primary, candidate_features=tuple(dict.fromkeys(primary.candidate_features + assessment.target_features)))
        action = ReviewerAction(
            attempt_id, 'Q_MANDATORY_DYSPLASIA', 'DysplasiaReviewer', assessment.task_profile,
            primary.roi_id, 20, assessment.target_features, 'Independent mandatory epithelial screening', 1,
            {'system_mandatory_screening': 1},
        )
        task = ObservationTask(
            assessment.task_id, assessment.case_id, 0, 'system_mandatory', assessment.task_id,
            'MANDATORY_' + attempt_id, action, primary,
            (('parent_architecture', self.preparer.prepare(parent)),),
            provenance={'source': 'system_mandatory_screening', 'attempt_id': attempt_id,
                        'source_pointer': assessment.source_pointer,
                        'assessment_profile': assessment.assessment_profile,
                        'evidence_group': DYSPLASIA_EVIDENCE,
                        'roi_qc_policy_version': primary.metadata.get('child_qc_policy_version'),
                        'primary_roi_qc_status': primary.metadata.get('child_qc_status'),
                        'primary_roi_tissue_fraction': primary.metadata.get('child_tissue_fraction'),
                        'primary_roi_mucosa_fraction': primary.metadata.get('child_mucosa_coverage'),
                        'primary_roi_quality_reasons': primary.metadata.get('child_qc_reason'),
                        'pipeline_id': 'DYSPLASIA', 'assessment_id': assessment.task_id},
            artifact_dir=str(artifact_dir) if artifact_dir else None,
        )
        return RetrievalBatch((task,))


MorphologyGuidedRetrievalStage = PatchRetrievalStage
Stage3RetrievalService = PatchRetrievalStage
