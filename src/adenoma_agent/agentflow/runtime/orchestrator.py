from adenoma_agent.agentflow.contracts.validation import L1ValidationError
from adenoma_agent.agentflow.stages.stage3_retrieval.cropper import (ROICropperError, CropArtifact, ROICropper, ExistingImageROICropper, VirtualROICropper, WSIROICropperV2)
from adenoma_agent.agentflow.contracts.stages import AgentFlowV2Result, RetrievalBatch


import hashlib
import copy
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple


from adenoma_agent.agentflow.chief import RuleBasedChiefAgent, enforce_mandatory_assessment
from adenoma_agent.agentflow.stages.stage1_hypothesis.dsmil import DSMILHypothesisAdapter
from adenoma_agent.agentflow.stages.stage5_evidence.engine import EvidenceEngine
from adenoma_agent.agentflow.contracts.domain import PlanDecision
from adenoma_agent.agentflow.contracts.evidence_groups import EVIDENCE_GROUP_POLICY
from adenoma_agent.agentflow.runtime.tasks import (
    run_mandatory_screening, validate_task_registry, register_mandatory_tasks,
    attach_task_intent_suggestions,
)
from adenoma_agent.agentflow.stages.stage1_hypothesis.initializer import HypothesisInitializer, HypothesisInitializationError, StateInitializer
from adenoma_agent.agentflow.stages.stage1_hypothesis.service import HypothesisGenerationStage
from adenoma_agent.agentflow.stages.stage3_retrieval.service import PatchRetrievalStage
from adenoma_agent.agentflow.stages.stage4_description.service import MorphologyDescriptionStage
from adenoma_agent.agentflow.stages.stage4_description.assessment import AssessmentDescriptionDispatcher
from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.conch import (
    ConchCompositionalRatioResult,
    build_conch_patch_rows,
)
from adenoma_agent.agentflow.stages.stage5_evidence.service import EvidenceUpdateStage
from adenoma_agent.agentflow.stages.stage5_evidence.deepseek import DeepSeekStage5Diagnosis
from adenoma_agent.agentflow.termination import RuntimeTerminationPolicy
from adenoma_agent.agentflow.storage.ledger import EvidenceLedger
from adenoma_agent.agentflow.legacy.planner import LegacyPlanningAgent as PlanningAgent
from adenoma_agent.agentflow.stages.stage2_planning.service import PlanningAgent as Stage2PlanningAgent
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import UnavailableReviewerBackend, default_reviewer_registry
from adenoma_agent.agentflow.stages.stage3_retrieval.candidates import ManifestROICandidateBuilder
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.validation import ReviewerJsonSchemaValidator
from adenoma_agent.agentflow.storage.state import AgentTraceStore, StateStore
from adenoma_agent.agentflow.contracts.state import TerminationState
from adenoma_agent.wsi import WSIReader

STAGE_RUNTIME_VERSION = "agentflow_stages_v3_two_conditions"

def _as_payload(value):
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, Mapping):
        return dict(value)
    return value


class AgentFlowV2Orchestrator(object):
    """Side-effect owner for the v2 DSMIL-seeded Reviewer control loop."""

    def __init__(
        self,
        dsmil_adapter=None,
        roi_builder=None,
        planner=None,
        reviewer_backend=None,
        registry=None,
        chief_agent=None,
        cropper=None,
        max_actions=8,
        morphology_max_actions=None,
        dysplasia_max_actions=None,
        max_planning_rounds=None,
        max_retries_per_reviewer=None,
        max_schema_repairs=None,
        schema_validator=None,
        require_contract_validator=False,
        evidence_engine=None,
        morphology_adapter=None,
        task_registry=None,
        stage2_planner=None,
        stage3_selector=None,
        conch_client=None,
        conch_source_magnification=5.0,
        workflow_mode="direct_11class",
        stage5_mode="iterative",
        output_policy="single_pass_top3_research_v1",
        stage5_diagnosis=None,
        evidence_review_mode="automated",
        retrieval_patch_count=5,
        validation_mode="strict",
        stage1_early_exit=None,
    ):
        from adenoma_agent.agentflow.contracts.validation import validation_mode as check_mode
        self.validation_mode=check_mode(validation_mode)
        self.validation_contract=dict(mode=self.validation_mode,policy='upstream_research_v3',fusion_mode=getattr(stage5_diagnosis,'mode','explanation'))
        if isinstance(planner, Stage2PlanningAgent):
            if stage2_planner is not None and stage2_planner is not planner:
                raise ValueError("Conflicting Stage 2 planners were supplied")
            stage2_planner, planner = planner, None
        self.task_policy = validate_task_registry(task_registry,validation_mode=self.validation_mode)
        if workflow_mode not in ("direct_11class", "separate_dysplasia_pipeline", "unified_stage1_5_dysplasia"):
            raise ValueError("Unsupported workflow_mode")
        self.workflow_mode = str(workflow_mode)
        from ..stages.stage1_hypothesis.early_exit import validate_config
        self.stage1_early_exit = validate_config(stage1_early_exit)
        if stage5_mode not in ("iterative", "direct"):
            raise ValueError("Unsupported stage5_mode: {0}".format(stage5_mode))
        if output_policy not in ("single_pass_top3_research_v1", "legacy_validated_v1", "stage5_probability_fusion_v1", "stage5_score_fusion_v2", "single_pass_global_argmax_v1"):
            raise ValueError("Unsupported output policy")
        fusion = getattr(stage5_diagnosis, "mode", "explanation") in ("probability_fusion", "score_fusion")
        if fusion != (output_policy in ("stage5_probability_fusion_v1", "stage5_score_fusion_v2", "single_pass_global_argmax_v1")):
            raise ValueError("Fusion mode requires stage5_probability_fusion_v1 output policy")
        if output_policy == "stage5_score_fusion_v2" and getattr(stage5_diagnosis, "mode", None) != "score_fusion":
            raise ValueError("Score output requires score_fusion mode")
        if output_policy == "stage5_probability_fusion_v1" and getattr(stage5_diagnosis, "mode", None) != "probability_fusion":
            raise ValueError("Legacy probability output requires probability_fusion mode")
        if fusion and (stage5_mode != "direct" or not stage5_diagnosis.explanation_enabled):
            raise ValueError("Fusion requires enabled Direct Chief")
        if output_policy == "single_pass_global_argmax_v1" and stage5_mode != "direct":
            raise ValueError("Global single-pass policy requires Direct mode")
        self.output_policy = output_policy
        self.stage5_mode = str(stage5_mode)
        self.stage5_diagnosis = stage5_diagnosis
        self.registry = registry or default_reviewer_registry()
        from adenoma_agent.agentflow.knowledge import direct_diagnosis_knowledge_base
        self.planner = planner or PlanningAgent(
            registry=self.registry,
            knowledge_base=direct_diagnosis_knowledge_base() if workflow_mode == "direct_11class" else None,
        )
        if workflow_mode == "direct_11class" and len(self.planner.knowledge_base.hypotheses) != 11:
            raise ValueError("Direct workflow requires eleven independent diagnostic templates")
        self.reviewer_backend = reviewer_backend or UnavailableReviewerBackend()
        self.chief_agent = chief_agent or RuleBasedChiefAgent(
            self.planner.knowledge_base,
            enable_management_recommendation=False,
            require_reviewer_evidence=True,
        )
        self.dsmil_adapter = dsmil_adapter or DSMILHypothesisAdapter()
        self.roi_builder = roi_builder or ManifestROICandidateBuilder()
        self.cropper = cropper or ExistingImageROICropper()
        # ``max_actions`` remains a compatibility alias for callers from the
        # shared-budget era. New runtime configuration uses separate counters.
        self._legacy_shared_budget = (
            morphology_max_actions is None and dysplasia_max_actions is None and int(max_actions) != 8
        )
        self.max_actions = int(max_actions)
        self.morphology_max_actions = int(
            self.max_actions if morphology_max_actions is None else morphology_max_actions
        )
        self.dysplasia_max_actions = int(
            2 if dysplasia_max_actions is None else dysplasia_max_actions
        )
        self.max_planning_rounds = int(
            max_planning_rounds if max_planning_rounds is not None
            else (self.max_actions if self._legacy_shared_budget else 3)
        )
        if min(self.max_actions, self.morphology_max_actions, self.dysplasia_max_actions, self.max_planning_rounds) < 0:
            raise ValueError("Runtime action and planning budgets must be non-negative")
        if self.workflow_mode == "direct_11class":
            self.max_planning_rounds = 1
        retry_policy = self.registry.retry_policy
        self.max_retries_per_reviewer = int(
            retry_policy.get("transport_or_model_retries", 1)
            if max_retries_per_reviewer is None
            else max_retries_per_reviewer
        )
        self.max_schema_repairs = int(
            retry_policy.get("schema_repair_attempts", 1)
            if max_schema_repairs is None
            else max_schema_repairs
        )
        self.schema_validator = schema_validator or ReviewerJsonSchemaValidator(
            require_dependency=require_contract_validator
        )
        self.evidence_engine = evidence_engine or EvidenceEngine(self.planner.knowledge_base)
        if isinstance(self.chief_agent, RuleBasedChiefAgent):
            self.chief_agent.decision_policy = self.evidence_engine.decision_policy
        self.morphology_adapter = morphology_adapter
        self.last_dysplasia_assessment = None
        self.stage2_planner = stage2_planner
        self.stage3_selector = stage3_selector
        self.conch_client = conch_client
        self.conch_source_magnification = float(conch_source_magnification)
        if self.conch_source_magnification <= 0.0:
            raise ValueError("conch_source_magnification must be positive")
        self.last_stage2_result = None
        self.stage1 = HypothesisGenerationStage(self.dsmil_adapter, StateInitializer(self.planner.knowledge_base, self.evidence_engine.decision_policy.version))
        self.stage3 = PatchRetrievalStage(self.registry, self.cropper, selector=stage3_selector, conch_client=conch_client,
            retrieval_patch_count=retrieval_patch_count,observation_mode=getattr(self.reviewer_backend,"observation_mode","legacy_json_v1"))
        self.stage4 = MorphologyDescriptionStage(
            self.reviewer_backend, self.registry, self.schema_validator,
            max_retries=self.max_retries_per_reviewer, max_schema_repairs=self.max_schema_repairs,
        )
        self.assessment_dispatcher = AssessmentDescriptionDispatcher(
            self.stage4, conch_client=conch_client,
        )
        self.evidence_review_mode = "automated" if evidence_review_mode == "model_only_research" else evidence_review_mode
        self.stage5 = EvidenceUpdateStage(self.evidence_engine, evidence_review_mode=evidence_review_mode,
                                          registry=self.registry, validator=self.schema_validator)
        self.chief_evidence_assessor = None
        if stage5_diagnosis is not None and getattr(stage5_diagnosis, 'evidence_assessment_enabled', True):
            from adenoma_agent.agentflow.stages.stage5_evidence.chief_assessment import ChiefEvidenceAssessor
            self.chief_evidence_assessor = ChiefEvidenceAssessor(
                stage5_diagnosis.agent.backend, Path('/tmp/agentflow_stage5_chief'),
                max_new_tokens=getattr(stage5_diagnosis, 'evidence_max_new_tokens', 8000))
        from adenoma_agent.agentflow.contracts.neutral import MODE
        if getattr(self.reviewer_backend,'observation_mode',None) in (MODE,'independent_patch_classified_chief_v1'):
            if self.stage5_mode!='direct':raise ValueError('Neutral group mode requires Direct Stage 5')
            from adenoma_agent.agentflow.stages.stage5_evidence.target_assessment import ChiefTargetAssessor
            backend=getattr(getattr(stage5_diagnosis,'agent',None),'backend',None)
            self.stage5.target_assessor=ChiefTargetAssessor(backend,max_new_tokens=getattr(stage5_diagnosis,'evidence_max_new_tokens',8000))
            if getattr(self.reviewer_backend,'observation_mode',None)=='independent_patch_classified_chief_v1':
                from adenoma_agent.agentflow.stages.stage5_evidence.independent_assessment import IndependentTargetAssessor
                from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.fragment_classification import FragmentClassifier
                self.stage5.target_assessor=IndependentTargetAssessor(backend,max_new_tokens=getattr(stage5_diagnosis,'evidence_max_new_tokens',8000))
                from ..stages.stage2_planning.transport import DeepSeekAPIPlanningBackend
                classifier_backend = backend
                if isinstance(backend, DeepSeekAPIPlanningBackend):
                    classifier_backend = DeepSeekAPIPlanningBackend(api_key=backend.api_key, model=backend.model,
                        endpoint=backend.endpoint, timeout_seconds=backend.timeout_seconds,
                        temperature=backend.temperature, json_mode=backend.json_mode, thinking_type='disabled')
                self.stage5.fragment_classifier=getattr(self.reviewer_backend,'fragment_classifier',None) or FragmentClassifier(classifier_backend)
            self.chief_evidence_assessor=None  # target assessment replaces the legacy evidence-weight call
        self.roi_builder.single_image=(self.validation_mode=='research' or bool(getattr(self.reviewer_backend,'mcq_settings',None))) and getattr(self.reviewer_backend,'observation_mode',None)=='independent_patch_classified_chief_v1'
        self.stage3.mucosa_pool_builder.enable_serial_section_dedup = getattr(self.roi_builder, "enable_serial_section_dedup", True)
        self.stage3.mucosa_pool_builder.serial_section_min_candidates = getattr(self.roi_builder, "serial_section_min_candidates", 10)
        self.stage3.mucosa_pool_builder.single_image=self.roi_builder.single_image
        self.stage3.mcq_settings = getattr(self.reviewer_backend,'mcq_settings',None)
        self.stage4.validation_mode=self.validation_mode
        self.stage3.validation_mode=self.validation_mode
        self.stage3.validator.validation_mode=self.validation_mode
        self.stage5.validation_mode=self.validation_mode
        if stage5_diagnosis is not None:stage5_diagnosis.agent.validation_mode=self.validation_mode
        for component in (self.stage5.target_assessor,self.stage5.fragment_classifier):
            if component is not None:component.validation_mode=self.validation_mode
        self.termination = RuntimeTerminationPolicy(self.planner.behavioral_stop_policy, self.evidence_engine.decision_policy)

    @staticmethod
    def _neutral_summary(state,fusion):
        rows=[r for r in state.review_history if 'selected_patch_count' in r]
        return dict(fusion_proposal_contract=(fusion or {}).get('proposal_contract_version'), normalization_method=(fusion or {}).get('normalization_method'), raw_class_scores=(fusion or {}).get('raw_class_scores'), research_probabilities=(fusion or {}).get('probabilities'), chief_target_contracts=sorted({a['schema_version'] for a in state.chief_target_assessments}),task_count=len(rows),selected_patch_count=sum(r['selected_patch_count'] for r in rows),
            context_image_count=sum(r.get('context_image_count',0) for r in rows),
            joint_vlm_call_count=sum(r.get('model_calls',0) for r in rows),
            image_observation_call_count=sum(r.get('image_observation_calls',0) for r in rows),
            classification_call_count=sum(r.get('classification_calls',0) for r in rows),
            reused_observation_count=sum(r.get('reused_observations',0) for r in rows),
            classified_patch_count=sum(r.get('classified_patch_count',0) for r in rows),
            chief_target_call_count=sum(r.get('chief_target_call_count',0) for r in rows),
            final_fusion_call_count=(fusion or {}).get('attempt_count',len((fusion or {}).get('attempt_errors',[]))+(1 if (fusion or {}).get('explanation_status')=='validated' else 0)),
            described_group_count=sum('description_id' in r for r in rows),
            chief_assessed_group_count=sum(r.get('status') in ('target_assessed','independent_target_assessed') for r in rows),
            target_assessment_ids=[r['assessment_id'] for r in state.chief_target_assessments],
            fusion_input_assessment_ids=(fusion or {}).get('input_target_assessment_ids',[]),
            validation_audit={k:(fusion or {}).get(k) for k in ('validation_mode','explanation_status','validation_warnings','attempt_count')},
            tasks=rows,meaning='Engineering source/structure validation only; not medical accuracy')

    @property
    def stage5_policy_fingerprint(self):
        return hashlib.sha256((self.evidence_engine.policy_fingerprint + "|validation=" + self.validation_mode + "|upstream_research_v3|global_crop=5x_256_wsi_grid_v3|neutral_patch_count=" + str(self.stage3.retrieval_patch_count)
            + "|neutral_assessment=" + str(getattr(getattr(self.stage5.target_assessor,'backend',None),'model',None))
            + "|classification_backend=" + str(getattr(getattr(self.stage5.fragment_classifier,'backend',None),'model',None))
            + "|classification_endpoint=" + str(getattr(getattr(self.stage5.fragment_classifier,'backend',None),'endpoint',None))
            + "|classification_budget=" + str(getattr(self.stage5.fragment_classifier,'max_new_tokens',None))
            + "|deepseek_generation=" + str(getattr(getattr(self.stage5.target_assessor,'backend',None),'generation_policy',None))
            + "|neutral_endpoint=" + str(getattr(getattr(self.stage5.target_assessor,'backend',None),'endpoint',None))
            + "|neutral_token_budget=" + str(getattr(self.stage5.target_assessor,'max_new_tokens',None))
            + "|fusion_payload=composition_summary_with_source_ids_v1|fusion_token_budget=" + str(getattr(getattr(self.stage5_diagnosis, 'agent', None), 'max_new_tokens', None))
            + "|score_contract=" + str(getattr(self.stage5_diagnosis, "mode", "explanation")) + "|score_normalization=max_scale_fsum_v1|score_prompt=" + hashlib.sha256((Path(__file__).resolve().parents[4]/'projects/agentflow/prompts/stage5_score_fusion_v2.md').read_bytes() + (Path(__file__).resolve().parents[4]/'docs/model/contracts/schemas/stage5_score_fusion_v2.schema.json').read_bytes() + (Path(__file__).resolve().parents[4]/'docs/model/contracts/schemas/stage5_normalized_fusion_result_v2.schema.json').read_bytes()).hexdigest() + "|neutral_fusion_prompt=" + hashlib.sha256((Path(__file__).resolve().parents[4]/'projects/agentflow/prompts/neutral_target_fusion_v1.md').read_bytes()).hexdigest() + "|evidence_review=" + self.evidence_review_mode
            + "|global_contract=" + (__import__("adenoma_agent.agentflow.stages.stage5_evidence.global_argmax", fromlist=["FINGERPRINT"]).FINGERPRINT if self.output_policy == "single_pass_global_argmax_v1" else "legacy")
            + "|stage1_early_exit=" + json.dumps(self.stage1_early_exit, sort_keys=True)
            + "|output_policy=" + self.output_policy + "|chief_assessment=" + str(self.chief_evidence_assessor is not None)).encode("utf-8")).hexdigest()

    def run_from_manifest(self, case_id, five_x_manifest_path, **kwargs):
        return self.run(case_id=case_id, five_x_manifest_path=five_x_manifest_path, **kwargs)

    def run(
        self,
        case_id,
        five_x_manifest_path,
        initial_evidence=(),
        slide_dimensions=None,
        output_dir=None,
        case_context=None,
        reviewer_availability=None,
        dsmil_result=None,
        dsmil_prediction_jsonl_path=None,
        uni_cache_dir=None,
        dsmil_checkpoint_path=None,
        dsmil_plugin_path=None,
        dsmil_predictor=None,
        dsmil_manifest_path=None,
        dsmil_features_path=None,
        dsmil_feature_magnification=None,
        mucosa_artifact_ref=None,
        mucosa_wsi_id=None,
        mucosa_min_coverage=0.30,
    ):
        output_path = Path(output_dir) if output_dir else None
        stage4_contract = getattr(self.reviewer_backend, 'observation_mode', 'legacy_json_v1')
        stage4_fingerprint = getattr(self.reviewer_backend, 'observation_policy_fingerprint', None) if stage4_contract != 'legacy_json_v1' else None
        from adenoma_agent.agentflow.contracts.magnification import PRIMARY_MAGNIFICATION_POLICY
        if stage4_contract != 'legacy_json_v1':
            stage4_fingerprint=hashlib.sha256(json.dumps(dict(backend=stage4_fingerprint,primary_magnification_policy=PRIMARY_MAGNIFICATION_POLICY),sort_keys=True).encode()).hexdigest()
        if stage4_contract in ('neutral_patch_group_chief_v1','independent_patch_classified_chief_v1'):
            stage4_fingerprint=hashlib.sha256(json.dumps(dict(backend=stage4_fingerprint,
                retrieval_patch_count=self.stage3.retrieval_patch_count,stage5_policy=self.stage5_policy_fingerprint),sort_keys=True).encode()).hexdigest()
        if output_path:
            stamp = output_path / 'stage4/contract.json'
            if stamp.exists() and (json.loads(stamp.read_text())['mode'] != stage4_contract or json.loads(stamp.read_text()).get('fingerprint') != stage4_fingerprint):
                raise ValueError('Stage 4 observation contract changed; use a new output directory')
            if not stamp.exists() and stage4_contract != 'legacy_json_v1' and ((output_path / 'state/latest.json').exists() or (output_path / 'run_manifest.json').exists()):
                raise ValueError('Historical run lacks narrative contract stamp; use a new output directory')
            if stage4_contract != 'legacy_json_v1':
                self._write_json(stamp, {'mode': stage4_contract, 'fingerprint': stage4_fingerprint})

        if output_path and (output_path / "run_manifest.json").is_file():
            previous_run = json.loads((output_path / "run_manifest.json").read_text(encoding="utf-8"))
            if previous_run.get('stage4_observation_contract','legacy_json_v1') != stage4_contract:
                raise ValueError('Stage 4 observation contract changed; use a new output directory')
            version = previous_run.get("stage_runtime_version")
            if version is not None and version not in (STAGE_RUNTIME_VERSION, 'agentflow_stages_v1', 'agentflow_stages_v2_assessments'):
                raise ValueError("Unsupported stage runtime version; use a compatible runtime or a new output directory")
            mode = "llm_only" if self.stage2_planner is not None else "legacy"
            if previous_run.get("planning_mode", mode) != mode:
                raise ValueError("Cannot resume a case with a different planning mode")
            if previous_run.get('validation_contract',self.validation_contract)!=self.validation_contract:raise ValueError('Validation policy contract changed; use a new output directory')
            if previous_run.get('validation_mode','strict')!=self.validation_mode:raise ValueError('Validation mode changed; use a new output directory')
            if previous_run.get("workflow_mode", "direct_11class") != self.workflow_mode:
                raise ValueError("Cannot resume a case with a different workflow_mode")
            if previous_run.get("stage5_mode", "iterative") != self.stage5_mode:
                raise ValueError("Cannot resume a case with a different stage5_mode")
            decision_version = self.evidence_engine.decision_policy.version if mode == 'llm_only' else 'assessment_readiness_v1'
            if previous_run.get('decision_policy_version', 'assessment_readiness_v1') != decision_version:
                raise ValueError('Decision policy version changed; use explicit compatible replay or a new output directory')
            saved_decision = previous_run.get('decision_policy_sha256')
            if mode == 'llm_only' and saved_decision is not None and saved_decision != self.evidence_engine.decision_policy.fingerprint:
                raise ValueError('Decision/calibration/acquisition policy changed; use a new output directory')
            if previous_run.get("output_policy", "legacy_validated_v1") != (self.output_policy if self.stage5_mode == "direct" else "legacy_validated_v1"):
                raise ValueError("Output policy changed; use a new output directory")
            prior_policy = previous_run.get('stage5_policy_sha256')
            if prior_policy is not None and prior_policy != self.stage5_policy_fingerprint:
                raise ValueError('Stage 5 policy changed; preserve the previous policy for replay or use a new output directory')
        dysplasia_enabled = bool(self.task_policy.get("enabled", True)) and self.workflow_mode == "separate_dysplasia_pipeline"
        self.stage3.preparer.output_dir = output_path
        self.stage3.preparer.cache.clear()
        self.stage4.output_dir = output_path
        self.stage5.output_dir = output_path
        assessment_store = register_mandatory_tasks(case_id, output_path) if dysplasia_enabled else None
        self.last_dysplasia_assessment = assessment_store.task if assessment_store is not None else None
        manifest_path = Path(five_x_manifest_path)
        if not manifest_path.is_file():
            if assessment_store is not None:
                self.last_dysplasia_assessment = assessment_store.save(
                    replace(assessment_store.task, workflow_status="blocked", failure_reason="manifest_missing"),
                    "manifest_missing",
                )
            raise FileNotFoundError("Missing five_x_patch_manifest.jsonl: {0}".format(manifest_path))

        initial_evidence = tuple(initial_evidence)
        self._reject_disabled_runtime_evidence(initial_evidence)
        mucosa_pool = None
        try:
            if mucosa_artifact_ref is not None:
                mucosa_pool = self.stage3.build_mucosa_candidate_pool(
                    min_mucosa_coverage=mucosa_min_coverage,
                    wsi_id=str(mucosa_wsi_id or case_id),
                    artifact_ref=mucosa_artifact_ref,
                    slide_dimensions=slide_dimensions,
                )
                roi_candidates = tuple(mucosa_pool.candidates)
                if not roi_candidates and self.validation_mode=='research':
                    roi_candidates=tuple(self.roi_builder.build(manifest_path,slide_dimensions=slide_dimensions,case_id=case_id))
            else:
                roi_candidates = tuple(self.roi_builder.build(
                    manifest_path, slide_dimensions=slide_dimensions, case_id=case_id,
                ))
        except L1ValidationError:raise
        except Exception as exc:
            if assessment_store is not None:
                assessment_store.save(replace(
                    assessment_store.task, workflow_status="blocked", failure_reason=str(exc),
                ), "roi_initialization_failed")
                self.last_dysplasia_assessment = assessment_store.task
            raise
        if output_path:
            self._write_json(output_path / "retrieval" / "serial_section_filter.json",
                dict(mucosa_pool.generation_config) if mucosa_pool is not None
                else getattr(self.roi_builder, 'last_dedup_report', {}))
        past_morphology_actions = 0
        if output_path:
            previous_states = StateStore.for_output_dir(case_id, output_path, replay=True)
            if previous_states.latest is not None:
                past_morphology_actions = len(previous_states.latest.review_history)
        if dysplasia_enabled:
            mandatory_task, screening_actions_used = run_mandatory_screening(
                assessment_store, roi_candidates,
                self.stage3.preparer.prepare,
                self.reviewer_backend, self.registry, self.schema_validator,
                max(0, self.dysplasia_max_actions - len(assessment_store.task.vlm_attempt_ids))
                if not self._legacy_shared_budget else
                max(0, self.max_actions - len(assessment_store.task.vlm_attempt_ids) - past_morphology_actions),
                reviewer_available=(
                    dict(reviewer_availability or {}).get("DysplasiaReviewer", True)
                    and not isinstance(self.reviewer_backend, UnavailableReviewerBackend)
                ),
                stage3=self.stage3, stage4=self.stage4, stage5=self.stage5, validation_mode=self.validation_mode,
            )
            self.last_dysplasia_assessment = mandatory_task
        else:
            mandatory_task, screening_actions_used = None, 0

        dsmil_payload = self.stage1.predict(
            case_id, manifest_path, dsmil_result=dsmil_result,
            dsmil_features_path=dsmil_features_path, dsmil_feature_magnification=dsmil_feature_magnification,
            uni_cache_dir=uni_cache_dir, dsmil_manifest_path=dsmil_manifest_path,
            dsmil_prediction_jsonl_path=dsmil_prediction_jsonl_path,
            dsmil_checkpoint_path=dsmil_checkpoint_path, dsmil_plugin_path=dsmil_plugin_path,
            dsmil_predictor=dsmil_predictor,
        )
        seed_status = str(dsmil_payload["status"])
        seed_scores = (
            dict(dsmil_payload.get("morphology_probabilities") or {})
            if seed_status == "available"
            else None
        )
        seed_rows = tuple(dsmil_payload.get("top3_morphology_hypotheses", ()))
        output_path = Path(output_dir) if output_dir else None
        if output_path:
            output_path.mkdir(parents=True, exist_ok=True)
            ledger_path = output_path / "ledger" / "evidence.jsonl"
        else:
            ledger_path = None
        initial_evidence = tuple(initial_evidence)
        self._reject_disabled_runtime_evidence(initial_evidence)
        ledger = EvidenceLedger(case_id=case_id, jsonl_path=ledger_path, replay=True)
        self.stage5.ingest_initial(initial_evidence, ledger)
        # Pending observations stay in the assessment journal, not the scored
        # ledger. Accepted records carry their original observation provenance.
        if assessment_store is not None:
            self.stage5.ingest_assessment(assessment_store.task, ledger)
        current_snapshot = ledger.snapshot()
        state_store = (
            StateStore.for_output_dir(case_id, output_path, replay=True)
            if output_path
            else StateStore(case_id)
        )
        trace_store = (
            AgentTraceStore.for_output_dir(case_id, output_path, replay=True)
            if output_path
            else AgentTraceStore(case_id)
        )
        sanitized_context = self._sanitize_case_context(case_context)
        sanitized_context.update(
            {
                "five_x_manifest_ref": str(manifest_path.resolve()),
                "dsmil_status": seed_status,
                "calibration_binding": {"checkpoint_sha256": (dsmil_payload.get("checkpoint") or {}).get("sha256") or (dsmil_payload.get("provenance") or {}).get("checkpoint_sha256")},
            }
        )
        state = state_store.latest
        fresh_stage1 = state is None
        initialization_failure = None
        if state is None:
            # The legacy Planner still consumes the discriminator registry;
            # the new Stage 2 planner receives only its explicit context and
            # must not inherit that legacy checklist.
            initialization = self.stage1.initialize(
                case_id, dsmil_payload, legacy_discriminators=(self.stage2_planner is None),
            )
            if initialization.state is None:
                if output_path:
                    self._write_json(output_path / "initialization_result.json", initialization.to_dict())
                initialization_failure = initialization.failure_reason
                initial_state = self.stage1.failure_state(case_id, legacy_discriminators=(self.stage2_planner is None))
            else:
                initial_state = initialization.state
            state = replace(
                initial_state,
                schema_version="agent_state_v3",
                dysplasia_assessment=mandatory_task,
                global_morphology=tuple(
                    dsmil_payload.get("global_morphology")
                    or sanitized_context.get("global_morphology", ())
                ),
                case_context=sanitized_context,
                budget={
                    "max_actions": self.morphology_max_actions,
                    "actions_used": 0,
                    **({
                        "morphology_max_actions": self.morphology_max_actions,
                        "dysplasia_max_actions": self.dysplasia_max_actions,
                        "morphology_actions_used": 0,
                        "dysplasia_actions_used": screening_actions_used,
                        "planning_rounds_used": 0,
                    } if not self._legacy_shared_budget else {}),
                },
                ledger_snapshot_id=current_snapshot.snapshot_id,
                evidence_history=current_snapshot.evidence_ids,
                active_evidence_ids=current_snapshot.evidence_ids,
            )
            state = self.stage5.evaluate_decision(state, recompute_confidence=True)
            state_store.append(state)
            seed_event = self._state_trace_event(
                case_id=case_id,
                event_id="EVENT_DSMIL_SEED_{0}".format(state.state_version),
                round_id=state.round_id,
                actor="DSMILHypothesisAdapter",
                input_state=state,
                output_state=state,
                action=(
                    "initialize_hypothesis_seed"
                    if seed_status == "available"
                    else "model_unavailable"
                ),
                evidence_ids=current_snapshot.evidence_ids,
            )
            seed_event.update(
                {
                    "dsmil_status": seed_status,
                    "dsmil_seed_ids": [row.get("seed_id") for row in seed_rows],
                    "morphology_probabilities": dict(seed_scores or {}),
                    "dsmil_provenance": dict(dsmil_payload.get("provenance") or {}),
                    "dsmil_unavailable_reason": dsmil_payload.get(
                        "unavailable_reason"
                    ),
                    "seed_is_evidence_effect": False,
                }
            )
            trace_store.append(seed_event)
        else:
            from adenoma_agent.agentflow.contracts.observation_context import validate_resume_metadata
            validate_resume_metadata(state.case_context,sanitized_context)
            expected_decision = self.evidence_engine.decision_policy.version if self.stage2_planner is not None else 'assessment_readiness_v1'
            if state.decision_policy_version != expected_decision:
                raise ValueError('Persisted decision policy version is incompatible')
            saved_decision = state.diagnostic_confidence.get('decision_policy_sha256')
            if state.decision_policy_version == 'two_condition_v1' and saved_decision != self.evidence_engine.decision_policy.fingerprint:
                raise ValueError('Persisted confidence/calibration policy changed')
            if self.stage2_planner is not None and state.evidence_processing_version != 'assessment_v1':
                raise ValueError('Historical LLM evidence uses feature scoring; use explicit legacy replay or a new output directory')
            if self.stage2_planner is None and state.evidence_processing_version != 'legacy_feature_v1':
                raise ValueError('Assessment scoring cannot be resumed as legacy feature scoring')
            if self.stage2_planner is not None and any(
                row.get("clue_id") and row.get("status") == "evidence" and "review_status" not in row
                for row in state.review_history
            ):
                raise ValueError("Historical LLM observations lack explicit review; migrate review records or use a new output directory")
            self._assert_replay_compatible(
                state=state,
                seed_status=seed_status,
                seed_rows=seed_rows,
                dsmil_payload=dsmil_payload,
                manifest_path=manifest_path,
                output_path=output_path,
            )
            if state.dysplasia_assessment != mandatory_task:
                previous_state = state
                state = replace(
                    state, state_id="STATE_{0}_{1:06d}_ASSESSMENT".format(case_id, state.state_version + 1),
                    state_version=state.state_version + 1, previous_state_id=state.state_id,
                    schema_version="agent_state_v3", dysplasia_assessment=mandatory_task,
                    termination_state=TerminationState(),
                )
                state_store.append(state)
        if state.ledger_snapshot_id != current_snapshot.snapshot_id:
            previous_state = state
            if state.termination_state.stopped:
                # A new accepted observation/correction explicitly reopens the
                # inference state while preserving historical stops and budgets.
                state = replace(
                    state, state_id="STATE_{0}_{1:06d}_REOPEN".format(case_id, state.state_version + 1),
                    state_version=state.state_version + 1, previous_state_id=state.state_id,
                    termination_state=TerminationState(),
                )
                state_store.append(state)
                trace_store.append(self._state_trace_event(
                    case_id=case_id, event_id="EVENT_REOPEN_{0}".format(state.state_version),
                    round_id=state.round_id, actor="Runtime", input_state=previous_state,
                    output_state=state, action="reopen_for_new_evidence",
                ))
                previous_state = state
            state = self.stage5.refresh(
                previous_state,
                current_snapshot,
                round_id=previous_state.round_id + 1,
            )
            state_store.append(state)
            trace_store.append(
                self._state_trace_event(
                    case_id=case_id,
                    event_id="EVENT_RESUME_{0}".format(state.state_version),
                    round_id=state.round_id,
                    actor="EvidenceEngine",
                    input_state=previous_state,
                    output_state=state,
                    action="resume_from_new_reviewer_evidence",
                    belief_update=(state.belief_history[-1] if state.belief_history else None),
                )
            )

        availability = defaultdict(lambda: True)
        availability.update(dict(reviewer_availability or {}))
        if isinstance(self.reviewer_backend, UnavailableReviewerBackend):
            for registry_profile in self.registry.profiles:
                availability[registry_profile.reviewer_id] = False
        if output_path:
            if mucosa_pool is not None:
                self._write_json(output_path / "retrieval" / "mucosa_candidate_pool.json", mucosa_pool.to_dict())
            self._write_json(output_path / "dsmil" / "hypothesis_seed.json", dsmil_payload)
            self._write_jsonl(
                output_path / "roi" / "roi_candidates.jsonl",
                [_as_payload(candidate) for candidate in roi_candidates],
            )

        from ..stages.stage1_hypothesis.early_exit import evaluate, finish
        eligible = (fresh_stage1 or state.termination_state.reason == "stage1_margin_exceeded") and not (
            current_snapshot.records or state.review_history or state.observation_history)
        early = evaluate(self.stage1_early_exit, dsmil_payload, self.dsmil_adapter,
                         self.workflow_mode) if eligible else None
        if (early and not initialization_failure and eligible
                and not current_snapshot.records and not state.review_history
                and not state.observation_history):
            return finish(self, early, state, state_store, trace_store, ledger,
                          dsmil_payload, roi_candidates, output_path, ledger_path,
                          stage4_contract, stage4_fingerprint)

        from ..stages.stage5_evidence.research import freeze_initial, project
        research_initial = None
        if self.stage5_mode == "direct" and self.output_policy in ("single_pass_top3_research_v1", "stage5_probability_fusion_v1"):
            research_initial = freeze_initial(state)
            if output_path:
                frozen_path = output_path / "stage5/initial_top3.json"
                if frozen_path.exists():
                    research_initial = json.loads(frozen_path.read_text())
                else:
                    self._write_json(frozen_path, research_initial)
        plans = []
        final_plan = None
        forced_stop = None
        morphology_actions_used = self._morphology_action_count(state.review_history)
        if self._legacy_shared_budget:
            morphology_actions_used += len(mandatory_task.vlm_attempt_ids) if mandatory_task is not None else 0
        loop_start = morphology_actions_used if self._legacy_shared_budget else 0
        planning_limit = self.max_actions if self._legacy_shared_budget else self.max_planning_rounds
        if self.stage5_mode == "direct":
            loop_start = 0
            # The inclusive loop below executes exactly one iteration when
            # the direct planning limit is zero.
            planning_limit = 0
        for round_index in range(loop_start, max(loop_start, planning_limit) + 1):
            snapshot = ledger.snapshot()
            try:
                if forced_stop is not None:
                    plan = replace(forced_stop, input_state_id=state.state_id, snapshot_id=snapshot.snapshot_id)
                elif initialization_failure:
                    raise HypothesisInitializationError(initialization_failure)
                elif self.stage5_mode == "direct" and self.stage2_planner is not None:
                    # Direct is single-pass, but still performs its one full
                    # Stage 2 plan so subtype and unified dysplasia goals are
                    # available to the shared assessment planner.
                    plan = self._plan_with_stage2(
                        state, snapshot, roi_candidates, round_index, output_path, availability,
                        morphology_actions_used=morphology_actions_used,
                    )
                elif self.stage5_mode == "direct":
                    _, ranked = self.stage5.assess(state, snapshot)
                    plan = PlanDecision(
                        plan_id="PLAN_DIRECT_{0}_{1}".format(snapshot.snapshot_id, state.state_version),
                        snapshot_id=snapshot.snapshot_id, decision="stop", ranked_hypotheses=ranked,
                        selected_question=None, selected_action=None, stop=True,
                        stop_reason=("diagnostic_ready" if ranked else "no_useful_action"),
                        termination_status=("sufficient_evidence_stop" if ranked else "unresolved_stop"),
                        input_state_id=state.state_id,
                        priority_trace={"stage5_mode": "direct", "direct_diagnosis": ranked[0].to_dict() if ranked else None},
                        unresolved_questions=() if ranked else ("No hypothesis is available for direct Stage 5 output.",),
                    )
                elif self.stage2_planner is not None:
                    plan = self._plan_with_stage2(
                        state, snapshot, roi_candidates, round_index, output_path, availability,
                        morphology_actions_used=morphology_actions_used,
                    )
                else:
                    plan = self.planner.plan(
                        snapshot, roi_candidates, round_index=round_index,
                        max_actions=self.max_actions, agent_state=state,
                        reviewer_availability=availability,
                    )
            except L1ValidationError:raise
            except Exception as exc:
                plan = PlanDecision(
                    plan_id="PLAN_FAILURE_{0}_{1}".format(case_id, state.state_version),
                    snapshot_id=snapshot.snapshot_id, decision="stop", ranked_hypotheses=tuple(),
                    selected_question=None, selected_action=None, stop=True,
                    stop_reason="no_useful_action", termination_status="failure_stop",
                    input_state_id=state.state_id, priority_trace={"planner_error": str(exc)},
                )
            if self.stage2_planner is None and self.morphology_adapter is not None:
                plan = self.stage3.retrieve_reference(plan, self.morphology_adapter, output_path)
            if (self.workflow_mode == 'unified_stage1_5_dysplasia' and self.last_stage2_result
                    and (self.last_stage2_result.parsed_plan or {}).get('dysplasia_assessment')):
                if assessment_store is None:
                    assessment_store = register_mandatory_tasks(case_id, output_path,
                        assessment_profile=self.last_stage2_result.parsed_plan['dysplasia_assessment']['assessment_profile'])
                if assessment_store.task.assessment_profile != self.last_stage2_result.parsed_plan['dysplasia_assessment']['assessment_profile']:
                    raise ValueError('Dysplasia protocol changed; use a new output directory')
                assessment_store.save(replace(assessment_store.task, source_pointer='/dysplasia_assessment',
                    assessment_profile=self.last_stage2_result.parsed_plan['dysplasia_assessment']['assessment_profile']),
                                      'unified_stage2_handoff')
                available = max(0, self.morphology_max_actions - morphology_actions_used)
                mandatory_task, used = run_mandatory_screening(
                    assessment_store, roi_candidates, self.stage3.preparer.prepare,
                    self.reviewer_backend, self.registry, self.schema_validator, min(1, available),
                    reviewer_available=availability.get('DysplasiaReviewer', True),
                    stage3=self.stage3, stage4=self.stage4, stage5=self.stage5, validation_mode=self.validation_mode,
                    retrieval_handoff=self.last_stage2_result.parsed_plan['dysplasia_assessment'])
                screening_actions_used += used
                morphology_actions_used += used
                self.last_dysplasia_assessment = mandatory_task
                state = replace(state, dysplasia_assessment=mandatory_task)
                remaining = max(0, self.morphology_max_actions - morphology_actions_used)
                if not plan.stop and len(plan.selected_actions) > remaining:
                    actions = tuple(plan.selected_actions[:remaining])
                    plan = (replace(plan, selected_action=actions[0], selected_actions=actions) if actions
                            else self.termination.failure(plan, 'single_pass_budget_exhausted'))
                if output_path:
                    self._write_json(output_path / 'dysplasia' / 'unified_handoff.json', {
                        'source_pointer': '/dysplasia_assessment', 'budget_source': 'morphology_max_actions',
                        'task_id': mandatory_task.task_id, 'workflow_status': mandatory_task.workflow_status,
                        'failure_reason': mandatory_task.failure_reason,
                        'source_plan': self.last_stage2_result.parsed_plan['dysplasia_assessment'],
                        'actions_used': used, 'scope': 'reviewed_tissue',
                        'target_results': {
                            feature: next((
                                {'status': finding.get('status', 'uncertain'),
                                 'observation_id': row['observation']['observation_id']}
                                for row in reversed(mandatory_task.observations)
                                for finding in row['observation'].get('findings', ())
                                if isinstance(finding, dict) and finding.get('feature_id') == feature),
                                {'status': 'failure' if mandatory_task.workflow_status in ('failed', 'blocked') else 'not_evaluable',
                                 'reason': mandatory_task.failure_reason or 'no_valid_target_observation'})
                            for feature in mandatory_task.target_features}})
            retrieval = None
            if not plan.stop:
                try:
                    retrieval = self.stage3.run(
                        plan, case_id=case_id, round_id=state.round_id, candidates=roi_candidates,
                        origin="llm_plan" if self.stage2_planner is not None else "legacy",
                        feature_disagreements={
                            action.action_id: self.stage5.feature_disagreements(state, snapshot, action)
                            for action in plan.selected_actions
                        },
                        history=state.review_history,
                    )
                    if not retrieval.tasks:
                        plan = self.termination.no_progress(plan, retrieval.unexecuted)
                    elif any(
                        task.assessment_route == "conch_zero_shot_all_patches"
                        for task in retrieval.tasks
                    ) and self.conch_client is None:
                        # Ratio tasks must use a real all-patch CONCH client. They
                        # cannot silently fall back to a single ROI Reviewer.
                        plan = self.termination.failure(plan, "assessment_backend_not_configured")
                except OSError:
                    raise  # Storage failure must not proceed to observation or evidence.
                except L1ValidationError:raise
                except Exception as exc:
                    plan = self.termination.failure(plan, "stage3_preparation_failed", str(exc))
            plans.append(plan)
            final_plan = plan
            suggestions = tuple(plan.priority_trace.get("task_intent_suggestions") or ())
            if suggestions and assessment_store is not None and mandatory_task is not None:
                mandatory_task = attach_task_intent_suggestions(
                    assessment_store, mandatory_task, suggestions,
                )
                self.last_dysplasia_assessment = mandatory_task
            if output_path and plan.priority_trace.get("task_intents") and self.last_stage2_result:
                attempts = tuple(self.last_stage2_result.attempts or ())
                if attempts:
                    self._write_json(
                        Path(attempts[-1]["artifact_dir"]) / "task_intents.json",
                        {
                            "schema_version": "task_intent_v1",
                            "stage2_invocation_id": self.last_stage2_result.invocation_id,
                            "task_intents": plan.priority_trace["task_intents"],
                            "supplemental_suggestions": plan.priority_trace.get("task_intent_suggestions", ()),
                            "raw_plan_preserved": True,
                        },
                    )
            previous_state = state
            termination = TerminationState(
                decision=plan.termination_status,
                reason=(plan.stop_reason if plan.stop else None),
                round_id=previous_state.round_id,
                criteria=dict(plan.priority_trace),
                unresolved_discriminator_ids=tuple(
                    item.discriminator_id
                    for item in previous_state.discriminators
                    if item.status != "resolved"
                ),
                blocking_relation_ids=tuple(plan.active_relation_ids),
            )
            state = replace(
                previous_state,
                state_id="STATE_{0}_{1:06d}_PLAN".format(
                    case_id,
                    previous_state.state_version + 1,
                ),
                state_version=previous_state.state_version + 1,
                reviewer_plan=plan.to_dict(),
                dysplasia_assessment=mandatory_task,
                evidence_queue=plan.priority_trace.get('evidence_queue', previous_state.evidence_queue),
                diagnostic_readiness=plan.priority_trace.get('diagnostic_readiness', previous_state.diagnostic_readiness),
                hypotheses=tuple(
                    replace(item, status="resolved")
                    if plan.termination_status == "sufficient_evidence_stop"
                    and plan.ranked_hypotheses
                    and item.hypothesis_id == plan.ranked_hypotheses[0].hypothesis_id
                    else item
                    for item in previous_state.hypotheses
                ),
                contradictions=tuple(
                    replace(item, resolution_status="recheck_planned")
                    if plan.priority_trace.get("reason") == "true_contradiction_recheck"
                    and item.contradiction_id in set(plan.active_relation_ids)
                    else item
                    for item in previous_state.contradictions
                ),
                budget={
                    "max_actions": self.morphology_max_actions,
                    "actions_used": morphology_actions_used,
                    "remaining_actions": max(0, self.morphology_max_actions - morphology_actions_used),
                    **({
                        "morphology_max_actions": self.morphology_max_actions,
                        "dysplasia_max_actions": self.dysplasia_max_actions,
                        "morphology_actions_used": morphology_actions_used,
                        "dysplasia_actions_used": len(mandatory_task.vlm_attempt_ids) if mandatory_task else 0,
                        "planning_rounds_used": round_index,
                    } if not self._legacy_shared_budget else {}),
                },
                termination_state=termination,
                previous_state_id=previous_state.state_id,
            )
            state_store.append(state)
            self.stage5._save_assessments(state)
            trace_store.append(
                self._state_trace_event(
                    case_id=case_id,
                    # A resumed case may produce the same plan from a later
                    # state. Its trace event must not overwrite the earlier one.
                    event_id="EVENT_PLAN_{0:03d}_{1}_STATE_{2}".format(
                        round_index, plan.plan_id, state.state_version,
                    ),
                    round_id=previous_state.round_id,
                    actor="ReviewerPlanner",
                    input_state=previous_state,
                    output_state=state,
                    action=("stop" if plan.stop else "invoke_reviewer"),
                    plan=plan,
                )
            )
            if output_path:
                self._append_jsonl(output_path / "planning" / "plan_decisions.jsonl", plan.to_dict())
            if plan.stop:
                if self.workflow_mode == 'unified_stage1_5_dysplasia' and mandatory_task is not None:
                    self.stage5.ingest_assessment(mandatory_task, ledger)
                    if state.ledger_snapshot_id != ledger.snapshot().snapshot_id:
                        termination = state.termination_state
                        state = self.stage5.refresh(replace(state, termination_state=TerminationState()), ledger.snapshot())
                        state = replace(state, termination_state=termination)
                        state_store.append(state)
                break

            ledger.assert_current(plan.snapshot_id)
            if self.workflow_mode == 'unified_stage1_5_dysplasia' and mandatory_task is not None:
                self.stage5.ingest_assessment(mandatory_task, ledger)
                state = self.stage5.refresh(state, ledger.snapshot())
                state_store.append(state)
            previous_state = state
            try:
                ratio_tasks = tuple(
                    task for task in retrieval.tasks
                    if task.assessment_route == "conch_zero_shot_all_patches"
                )
                focal_tasks = tuple(
                    task for task in retrieval.tasks
                    if task.assessment_route == "roi_retrieval_vlm"
                )
                ratio_results = []
                ratio_updates = []
                descriptions = None
                if ratio_tasks:
                    for task in ratio_tasks:
                        source_magnification = float(
                            (task.assessment_spec or {}).get(
                                "source_magnification", self.conch_source_magnification,
                            )
                        )
                        from ..stages.stage4_description.assessment import composition_scope
                        from ..stages.stage4_description.conch_zero_shot_all_patches.conch import select_composition_scope
                        canonical_candidates = tuple(c for c in select_composition_scope(roi_candidates, composition_scope(task))
                                                     if float(c.scale) == source_magnification and c.source_patch_ids)
                        from ..stages.stage3_retrieval.global_grid import build_global_grid_rows
                        if getattr(self.stage3.preparer.cropper, 'synthetic_stub', False):
                            conch_patches = build_conch_patch_rows(canonical_candidates, self.stage3.preparer,
                                source_magnification=source_magnification)
                        else:
                            conch_patches = build_global_grid_rows(canonical_candidates, self.stage3.preparer,
                                extraction=mucosa_pool.extraction if mucosa_pool is not None else None,
                                scope=composition_scope(task))
                        ratio_result = self.assessment_dispatcher.run(
                            task, conch_patches=conch_patches,
                            previous_results=tuple(record.metadata['composition'] for record in
                                self.stage5.compositional_measurements(state, ledger.snapshot())),
                        )
                        from ..stages.stage4_description.conch_zero_shot_all_patches.hierarchical import HierarchicalResult
                        if not isinstance(ratio_result, (ConchCompositionalRatioResult, HierarchicalResult)):
                            raise TypeError("CONCH dispatcher returned an invalid ratio result")
                        ratio_results.append((task, ratio_result))
                        if output_path:
                            self._write_json(
                                output_path / "retrieval" / "conch_ratio" /
                                (task.action.action_id + ".json"),
                                ratio_result.to_dict(),
                            )
                        update = self.stage5.run_compositional_ratio(
                            ratio_result,
                            task=task,
                            state=state,
                            ledger=ledger,
                            source_version=getattr(
                                self.conch_client, "model_version", "conch_http",
                            ),
                        )
                        ratio_updates.append(update)
                        state = update.state
                        # Batch ratio tasks create intermediate Stage 5 states.
                        # Persist every transition so later ratio/focal updates
                        # reference the actual latest append-only state.
                        state_store.append(state)
                        self.stage5._save_assessments(state)
                if focal_tasks:
                    descriptions = self.stage4.run(
                        RetrievalBatch(focal_tasks, retrieval.unexecuted, retrieval.trace)
                    )
                    update = self.stage5.run(descriptions, state=state, ledger=ledger)
                elif not ratio_tasks:
                    raise ValueError("Retrieval batch contained no executable tasks")
            except OSError:
                raise
            except L1ValidationError:raise
            except Exception as exc:
                # Request/geometry validation can fail before a backend invocation.
                plan = self.termination.failure(plan, "stage4_preparation_failed", str(exc))
                plans.append(plan)
                final_plan = plan
                state = replace(
                    state, state_id="STATE_{0}_{1:06d}_FAILURE".format(case_id, state.state_version + 1),
                    state_version=state.state_version + 1, previous_state_id=state.state_id,
                    termination_state=TerminationState(decision=plan.termination_status, reason=plan.stop_reason,
                                                       round_id=state.round_id, criteria=dict(plan.priority_trace)),
                )
                state_store.append(state)
                if output_path:
                    self._append_jsonl(output_path / "planning/plan_decisions.jsonl", plan.to_dict())
                break
            raw_update_state = update.state
            morphology_actions_used = self._morphology_action_count(raw_update_state.review_history)
            committed_actions = morphology_actions_used
            state = replace(raw_update_state,
                state_id="STATE_{0}_{1:06d}_BATCH".format(case_id, raw_update_state.state_version + 1),
                state_version=raw_update_state.state_version + 1,
                previous_state_id=raw_update_state.state_id,
                budget={
                "max_actions": self.morphology_max_actions,
                "actions_used": committed_actions,
                "selected_patch_count": sum(r.get('selected_patch_count',0) for r in raw_update_state.review_history),
                "image_observation_calls": sum(r.get('image_observation_calls',0) for r in raw_update_state.review_history),
                "classification_calls": sum(r.get('classification_calls',0) for r in raw_update_state.review_history),
                "chief_target_calls": sum(r.get('chief_target_call_count',0) for r in raw_update_state.review_history),
                "remaining_actions": max(0, self.morphology_max_actions - committed_actions),
                **({
                    "morphology_max_actions": self.morphology_max_actions,
                    "dysplasia_max_actions": self.dysplasia_max_actions,
                    "morphology_actions_used": morphology_actions_used,
                    "dysplasia_actions_used": len(mandatory_task.vlm_attempt_ids) if mandatory_task else 0,
                    "planning_rounds_used": round_index + 1,
                } if not self._legacy_shared_budget else {}),
                })
            if not (update.progress or any(item.progress for item in ratio_updates)):
                forced_stop = self.termination.no_progress(plan, ({"reason": "no_new_evidence_or_task_progress"},))
            if focal_tasks:
                # The focal update is derived from the latest ratio state in a
                # mixed batch (or directly from the plan state otherwise).
                # Persist it before appending the budget projection below.
                state_store.append(raw_update_state)
                self.stage5._save_assessments(raw_update_state)
            state_store.append(state)
            for task, ratio_result in ratio_results:
                trace_store.append(self._state_trace_event(
                    case_id=case_id,
                    event_id="EVENT_CONCH_RATIO_" + task.action.action_id,
                    round_id=state.round_id,
                    actor="EvidenceUpdater",
                    input_state=previous_state,
                    output_state=state,
                    action=("conch_compositional_ratio_to_belief_update" if ratio_result.provenance.get('model_invoked', True)
                            else "reuse_conch_compositional_ratio"),
                    plan=plan,
                    request_id=task.task_id,
                    evidence_ids=tuple(next(row['evidence_ids'] for row in state.review_history
                                            if row.get('action_id') == task.action.action_id)),
                    belief_update=state.belief_history[-1] if state.belief_history else None,
                ))
            if descriptions is not None:
                for description in descriptions.results:
                    if description.task.provenance.get('observation_mode') in ('neutral_patch_group_chief_v1','independent_patch_classified_chief_v1'):
                        trace_store.append(self._state_trace_event(case_id=case_id,
                            event_id='EVENT_NEUTRAL_'+description.task.task_id+'_'+str(state.state_version),round_id=state.round_id,
                            actor='NeutralObserverAndTargetChief',input_state=previous_state,output_state=state,
                            action=('independent_patch_to_classification_and_target_assessment' if description.task.provenance.get('observation_mode')=='independent_patch_classified_chief_v1' else 'neutral_group_to_target_assessment'),plan=plan,request_id=description.task.task_id,
                            observation_ids=((description.neutral_description.payload.get('description_id') or description.neutral_description.payload.get('bundle_id')),) if description.neutral_description else (),evidence_ids=()))
                        continue
                    request, observation = description.request, description.observation
                    if description.failure and description.failure.get("model_unavailable"):
                        availability[request.reviewer] = False
                    trace_store.append(self._state_trace_event(
                        case_id=case_id,
                        event_id=("EVENT_OBSERVATION_" + observation.observation_id if observation else "EVENT_FAILURE_" + request.request_id),
                        round_id=state.round_id,
                        actor="EvidenceUpdater" if observation else "ReviewerRuntime",
                        input_state=previous_state, output_state=state,
                        action="reviewer_observation_to_belief_update" if observation else "reviewer_invocation_failure",
                        plan=plan, request_id=request.request_id,
                        observation_ids=(observation.observation_id,) if observation else (),
                        evidence_ids=tuple(record.evidence_id for record in update.evidence),
                        belief_update=state.belief_history[-1] if state.belief_history else None,
                    ))

        if final_plan is None:
            raise RuntimeError("Planning loop produced no PlanDecision")
        if self.stage5_mode == 'direct' and self.chief_evidence_assessor is not None and not state.termination_state.stopped:
            self.chief_evidence_assessor.output_dir = output_path or Path('/tmp/agentflow_stage5_chief')
            self.evidence_engine.chief_evidence_assessor = self.chief_evidence_assessor
            try:
                state = self.stage5.refresh(state, ledger.snapshot())
                state_store.append(state)
            finally:
                self.evidence_engine.chief_evidence_assessor = None
        prior_execution_termination = state.termination_state.to_dict()
        if self.stage5_mode == 'direct' and (not state.termination_state.stopped or self.output_policy == 'single_pass_global_argmax_v1'):
            state = replace(state, state_id='STATE_%s_%06d_DIRECT' % (case_id, state.state_version + 1),
                previous_state_id=state.state_id, state_version=state.state_version + 1,
                termination_state=TerminationState(decision=('single_pass_completed' if self.output_policy == 'single_pass_global_argmax_v1' else 'unresolved_stop'),
                    reason='single_pass_completed', round_id=state.round_id,
                    criteria={'original_termination': prior_execution_termination}))
            state_store.append(state)
        final_snapshot = ledger.snapshot()
        contribution_audit = None
        if output_path:
            from adenoma_agent.agentflow.stages.stage5_evidence.audit import build_contribution_audit, write_contribution_audit
            contribution_audit = build_contribution_audit(
                state, final_snapshot, source_run_id=case_id,
                ranking_policy_hash=self.evidence_engine.policy_fingerprint,
                review_policy=self.evidence_review_mode, initial=research_initial,
            )
            write_contribution_audit(output_path, contribution_audit)
        decision_plan = final_plan
        if self.stage5_mode == "direct":
            _, current_rankings = self.stage5.assess(state, final_snapshot)
            decision_plan = replace(final_plan, ranked_hypotheses=current_rankings)
        chief_decision = self.chief_agent.decide(
            decision_plan,
            final_snapshot,
            round_index=len(plans) - 1,
            agent_state=state,
        )
        if self.validation_mode!='research' and self.workflow_mode != 'direct_11class':
            chief_decision = enforce_mandatory_assessment(
            chief_decision, state, getattr(self.chief_agent, "dysplasia_label_projection", None), self.evidence_engine.decision_policy,
        )
        if self.stage5_mode == "direct":
            # Direct research prediction must reflect the post-Stage-5
            # EvidenceEngine ranking, not the pre-acquisition Stage 2 order.
            leading = max(
                (h for h in state.hypotheses if h.hypothesis_id in state.candidate_hypothesis_ids),
                key=lambda item: (item.ranking_score, -state.candidate_hypothesis_ids.index(item.hypothesis_id)),
                default=None,
            )
            chief_decision = replace(
                chief_decision,
                morphology_result=dict(chief_decision.morphology_result or {}, research_prediction={
                    "status": "available" if leading is not None else "unavailable",
                    "hypothesis_id": leading.hypothesis_id if leading else None,
                    "diagnosis": leading.subtype if leading else None,
                    "source": "stage5_direct_ranking",
                    "calibrated_confidence": (state.diagnostic_confidence.get("probabilities", {}).get(leading.hypothesis_id) if leading else None),
                }, validated_decision={
                    "status": chief_decision.status,
                    "reason": (None if chief_decision.status == "final" else (state.diagnostic_confidence.get("status") or "diagnostic_readiness_not_satisfied")),
                    "final_label": chief_decision.final_label if chief_decision.status == "final" else None,
                }),
                dysplasia_decision={
                    "status": (state.dysplasia_assessment.assessment_status if state.dysplasia_assessment else "indeterminate"),
                    "grade": None,
                    "grade_status": "not_assessed",
                    "extent_status": "not_quantified",
                    "scope": "reviewed_tissue",
                    "reviewed_roi_ids": list(state.dysplasia_assessment.reviewed_roi_ids) if state.dysplasia_assessment else [],
                    "dysplasia_presence": state.dysplasia_assessment.dysplasia_presence if state.dysplasia_assessment else "unassessed",
                    "workflow_status": state.dysplasia_assessment.workflow_status if state.dysplasia_assessment else "not_registered",
                    "assessment_profile": state.dysplasia_assessment.assessment_profile if state.dysplasia_assessment else None,
                    "human_reviewed": self.evidence_review_mode not in ("automated", "model_only_research"),
                },
                overall_case_status="research_completed",
            )
        if research_initial is not None:
            chief_decision = project(chief_decision, state, research_initial)
            if output_path:
                self._write_json(output_path / "chief/final_decision.json", chief_decision.to_dict())
        direct_explanation = None
        if self.stage5_mode == "direct" and self.stage5_diagnosis is not None and getattr(self.stage5_diagnosis, 'explanation_enabled', True):
            try:
                if self.output_policy == 'single_pass_global_argmax_v1':
                    self.stage5_diagnosis.agent.single_pass_global_argmax = True
                direct_explanation = self.stage5_diagnosis.diagnose(
                    case_id=case_id, plan=final_plan, state=state,
                    snapshot=final_snapshot, output_dir=output_path or Path("/tmp"),
                    code_decision=chief_decision.to_dict(),
                    mil_probabilities=dsmil_payload.get("dsmil_prediction"),
                )
            except (OSError, L1ValidationError):raise
            except Exception as exc:
                direct_explanation = {"explanation_status": "generation_failed", "validation_errors": [str(exc)]}
            chief_decision = replace(
                chief_decision,
                chief_explanation={"status": direct_explanation.get("explanation_status"), "source": "chief", "validation_errors": direct_explanation.get("validation_errors", [])},
                subtype_interpretation={
                    "schema_version": "stage5_direct_explanation_v3",
                    "explanation_status": direct_explanation.get("explanation_status"),
                    "rationale": direct_explanation.get("rationale"),
                    "claims": direct_explanation.get("claims", []),
                    "validation_failures": direct_explanation.get("validation_failures", []),
                    "validation_errors": direct_explanation.get("validation_errors", []),
                    "review_flags": direct_explanation.get("review_flags", []),
                    "consistency_review": direct_explanation.get("consistency_review"),
                },
            )
        if direct_explanation is not None and self.output_policy in ('stage5_probability_fusion_v1','stage5_score_fusion_v2','single_pass_global_argmax_v1'):
            chief_decision=replace(chief_decision,subtype_interpretation=direct_explanation)
        if self.output_policy in ("stage5_probability_fusion_v1", "stage5_score_fusion_v2"):
            from ..stages.stage5_evidence.probability_fusion import project_fusion
            chief_decision = project_fusion(chief_decision, direct_explanation or {})
        if self.output_policy == "single_pass_global_argmax_v1":
            from ..stages.stage5_evidence.global_argmax import project as project_global
            chief_decision = project_global(chief_decision, direct_explanation or {},
                dsmil_payload.get("dsmil_prediction"), source_snapshot=final_snapshot.snapshot_id,
                candidates=state.candidate_hypothesis_ids,
                execution_status=('completed_with_limitations' if prior_execution_termination['decision'] == 'failure_stop' or state.review_history else 'completed'),
                termination_status=state.termination_state.decision, execution_records=state.review_history,
                limitations=list(getattr(state, 'unresolved_questions', ())) + ['Execution termination before sealing: ' + json.dumps(prior_execution_termination, sort_keys=True)])
        if self.validation_mode=='research':
            from adenoma_agent.agentflow.contracts.validation import AUDIT_FIELDS
            from ..stages.stage5_evidence.decision import validated_decision
            upstream=[]
            if mucosa_pool is not None:upstream.extend(mucosa_pool.generation_config.get('validation_warnings',[]))
            upstream.extend(self.stage3.validation_warnings)
            if self.last_stage2_result is not None:
                upstream.extend(self.last_stage2_result.validation.get('warnings',[]))
            for history_row in state.review_history:
                upstream.extend(history_row.get('validation_warnings',[]))
                if history_row.get('patch_failures'):upstream.append(dict(code='incomplete_observations',patch_failures=history_row['patch_failures']))
            for plan_row in plans:
                upstream.extend(plan_row.priority_trace.get('validation_warnings',[]))
                if plan_row.priority_trace.get('retrieval_failures'):upstream.append(dict(code='incomplete_plan_warning',failures=plan_row.priority_trace['retrieval_failures']))
            audit=dict(audit_id='final_'+state.state_id,validation_mode=self.validation_mode,
                validation_policy='upstream_research_v3',upstream_warnings=upstream,
                **{k:(direct_explanation or {})[k] for k in AUDIT_FIELDS if k not in ('validation_mode','validation_policy') and k in (direct_explanation or {})})
            final_snapshot=self.stage5.commit_validation_audit(ledger,audit)
            state=replace(state,state_id='STATE_%s_%06d_VALIDATION' % (case_id,state.state_version+1),previous_state_id=state.state_id,state_version=state.state_version+1,ledger_snapshot_id=final_snapshot.snapshot_id)
            state_store.append(state)
            gate=validated_decision(state,direct_explanation or {},upstream_warnings=upstream)
            morphology=dict(chief_decision.morphology_result or {},validated_decision=gate,validation_audit=audit)
            research=dict(chief_decision.research_prediction or {},validation_audit=audit)
            chief_decision=replace(chief_decision,validated_decision=gate,morphology_result=morphology,research_prediction=research)
        # AgentFlow v2 is diagnostic-control-plane only; management advice is out of scope.
        chief_decision = replace(chief_decision, management_recommendation=None)
        chief_trace = self._chief_decision_trace(
            state,
            final_plan,
            chief_decision,
            dsmil_payload,
            stage5_mode=self.stage5_mode,
            chief_agent=("deepseek_direct" if self.stage5_mode == "direct" and self.stage5_diagnosis is not None else "rule_based"),
            direct_explanation=direct_explanation,
        )
        trace_store.append(
            self._state_trace_event(
                case_id=case_id,
                event_id="EVENT_CHIEF_{0}_STATE_{1}".format(final_plan.plan_id, state.state_version),
                round_id=state.round_id,
                actor="Chief",
                input_state=state,
                output_state=state,
                action="chief_final_decision",
                plan=final_plan,
            )
        )
        neutral_summary = self._neutral_summary(state,direct_explanation)
        chief_trace['neutral_workflow']=neutral_summary
        result = AgentFlowV2Result(
            case_id=case_id,
            final_snapshot_id=final_snapshot.snapshot_id,
            neutral_workflow=neutral_summary,
            plans=tuple(plans),
            chief_decision=chief_decision,
            dsmil_hypothesis_seed=dsmil_payload,
            roi_candidates=tuple(roi_candidates),
            ledger_path=(str(ledger_path) if ledger_path else None),
            final_state_id=state.state_id,
            state_path=(str(state_store.jsonl_path) if state_store.jsonl_path else None),
            trace_path=(str(trace_store.jsonl_path) if trace_store.jsonl_path else None),
        )
        if self.workflow_mode == "direct_11class":
            chief_decision = replace(chief_decision, dysplasia_decision={})
            result = replace(result, chief_decision=chief_decision)
        if output_path:
            self._write_json(
                output_path / "chief" / "final_decision.json",
                chief_decision.to_dict(),
            )
            self._write_json(output_path / "chief" / "decision_trace.json", chief_trace)
            self._write_json(
                output_path / "run_manifest.json",
                {
                    "schema_version": "agentflow_run_v2",
                    "stage_runtime_version": STAGE_RUNTIME_VERSION,
                    "neutral_workflow": neutral_summary,
                    "stage4_observation_contract": stage4_contract,
                    "stage4_policy_fingerprint": stage4_fingerprint,
                    "case_id": case_id,
                    "pipeline_mode": "dsmil_seed_reviewer_chief",
                    "dsmil_status": seed_status,
                    "dsmil_seed_count": len(seed_rows),
                    "dsmil_seed_is_evidence": False,
                    "final_snapshot_id": final_snapshot.snapshot_id,
                    "final_state_id": state.state_id,
                    "workflow_execution_status": "completed_with_limitations" if chief_decision.status != 'final' or (direct_explanation or {}).get('explanation_status') not in (None, 'validated') else "completed",
                    "research_prediction": chief_decision.research_prediction,
                    "research_prediction_status": (chief_decision.morphology_result or {}).get('research_prediction', {}).get('status'),
                    "output_policy": chief_decision.output_policy,
                    "final_label_status": chief_decision.final_label_status,
                    "validated_decision_status": (chief_decision.validated_decision or {}).get("status", chief_decision.status),
                    "explanation_status": (direct_explanation or {}).get('explanation_status', 'not_run'),
                    "termination_status": state.termination_state.decision,
                    "termination_reason": state.termination_state.reason,
                    "diagnostic_scope_status": state.diagnostic_scope_status,
                    "plan_count": len(plans),
                    "roi_candidate_count": len(roi_candidates),
                    "evidence_count": len(final_snapshot.records),
                    "final_status": chief_decision.status,
                    "final_label": chief_decision.final_label,
                    "synthetic_stub": bool(
                        getattr(self.reviewer_backend, "synthetic_stub", False)
                        or getattr(self.cropper, "synthetic_stub", False)
                        or getattr(getattr(self.stage2_planner, "backend", None), "synthetic_stub", False)
                    ),
                    "non_clinical": True,
                    "dysplasia_task_id": mandatory_task.task_id if mandatory_task is not None else None,
                    "dysplasia_workflow_status": mandatory_task.workflow_status if mandatory_task is not None else "disabled",
                    "dysplasia_assessment_status": mandatory_task.assessment_status if mandatory_task is not None else "disabled",
                    "dysplasia_screening_actions_used": screening_actions_used,
                    "morphology_max_actions": self.morphology_max_actions,
                    "dysplasia_max_actions": self.dysplasia_max_actions,
                    "max_planning_rounds": self.max_planning_rounds,
                    "planning_mode": "llm_only" if self.stage2_planner is not None else "legacy",
                    "workflow_mode": self.workflow_mode,
                    "stage5_mode": self.stage5_mode,
                    "dysplasia_assessment_profile": mandatory_task.assessment_profile if mandatory_task else None,
                    "dysplasia_execution_mode": ("unified_stage2" if self.workflow_mode == "unified_stage1_5_dysplasia" else "ordinary_morphology" if self.workflow_mode == "direct_11class" else "independent_pipeline_b"),
                    "assessment_protocol_version": "assessment_v1",
                    "review_policy": self.evidence_review_mode,
                    "primary_magnification_policy": PRIMARY_MAGNIFICATION_POLICY,
                    "stage3_free_clue_policy": "generic_observation_profile_v1",
                    "ranking_policy_hash": self.evidence_engine.policy_fingerprint,
                    "stage5_policy_hash": self.stage5_policy_fingerprint,
                    "chief_prompt_hash": (direct_explanation or {}).get("prompt_hash"),
                    "evidence_processing_version": state.evidence_processing_version,
                    "stage5_policy_sha256": self.stage5_policy_fingerprint,
                    "validation_mode": self.validation_mode,
                    "validation_contract": self.validation_contract,
                    "evidence_review_mode": self.evidence_review_mode,
                    "evidence_group_policy": EVIDENCE_GROUP_POLICY,
                    "decision_policy_version": state.decision_policy_version,
                    "decision_policy_sha256": self.evidence_engine.decision_policy.fingerprint,
                    "diagnostic_confidence_status": state.diagnostic_confidence.get("status"),
                    "diagnostic_confidence_target": state.diagnostic_confidence.get("target"),
                    "mucosa_candidate_pool_id": mucosa_pool.pool_id if mucosa_pool is not None else None,
                    "mucosa_extractor_run_id": (
                        mucosa_pool.extraction.extraction_run_id if mucosa_pool is not None else None
                    ),
                    "conch_client_enabled": self.conch_client is not None,
                    "conch_model_version": (
                        getattr(self.conch_client, "model_version", None)
                        if self.conch_client is not None else None
                    ),
                    "conch_source_magnification": self.conch_source_magnification,
                    "last_stage2_invocation_id": (
                        self.last_stage2_result.invocation_id if self.last_stage2_result else None
                    ),
                },
            )
        return result

    def _plan_with_stage2(self, state, snapshot, candidates, round_index, output_path, availability,
                          morphology_actions_used=None):
        # Existing evidence assessment is used solely for the control plane and
        # Chief report. Its templates, weights and scores never enter Stage 2.
        from adenoma_agent.agentflow.stages.stage5_evidence.evidence_queue import context_fingerprints, validate_queue
        global_single_pass = self.output_policy == 'single_pass_global_argmax_v1'
        two = state.decision_policy_version == 'two_condition_v1' and not global_single_pass
        queue_context = context_fingerprints(state, candidates, availability) if two else {}
        if two and state.evidence_queue:
            if any(state.evidence_queue.get(key) != value for key, value in queue_context.items()):
                # Retain unfinished task identities across invalidation. Clearing
                # the queue would let the next plan silently forget them.
                invalidated = dict(state.evidence_queue, complete=False)
                state = self.stage5.evaluate_decision(state, queue=invalidated)
        view, ranked = self.stage5.assess(state, snapshot)

        def stop(status, reason, trace, questions=()):
            return PlanDecision(
                plan_id="PLAN_STAGE2_{0}_{1}".format(snapshot.snapshot_id, state.state_version),
                snapshot_id=snapshot.snapshot_id, decision="stop", ranked_hypotheses=ranked,
                selected_question=None, selected_action=None, stop=True,
                stop_reason=reason, termination_status=status, input_state_id=state.state_id,
                priority_trace=dict(trace, diagnostic_readiness=state.diagnostic_readiness, evidence_queue=state.evidence_queue) if two else trace, unresolved_questions=tuple(questions),
            )

        if not global_single_pass and self.termination.evidence_ready(state, ranked, view):
            return stop("sufficient_evidence_stop", "diagnostic_ready", {"reason": "evidence_ready_before_stage2"})
        if two and state.diagnostic_readiness.get('condition2', {}).get('satisfied'):
            reason = state.diagnostic_readiness.get('next_action', {}).get('reason', 'confidence_below_threshold')
            return stop('unresolved_stop', 'no_useful_action', {'reason': reason},
                        state.diagnostic_readiness.get('unresolved_questions', ()))
        morphology_actions_used = self._morphology_action_count(state.review_history) if morphology_actions_used is None else int(morphology_actions_used)
        morphology_budget = self.max_actions if self._legacy_shared_budget else self.morphology_max_actions
        planning_limit = self.max_actions if self._legacy_shared_budget else self.max_planning_rounds
        if round_index >= planning_limit or morphology_actions_used >= morphology_budget:
            return stop("budget_stop", "budget_exhausted", {"reason": "budget_exhausted_before_stage2"})
        next_action = state.diagnostic_readiness.get('next_action', {})
        if not global_single_pass and not two and state.evidence_processing_version == 'assessment_v1' and next_action.get('type') == 'configure_classification_policy':
            return stop('unresolved_stop', 'no_useful_action',
                        {'reason': 'assessment_policy_unconfigured', 'next_action': next_action},
                        state.diagnostic_readiness.get('unresolved_questions', ()))
        result = self.stage2_planner.plan_from_state(state, snapshot, output_path)
        self.last_stage2_result = result
        trace = {
            "stage2_invocation_id": result.invocation_id, "stage2_status": result.status,
            "stage2_attempts": [dict(item) for item in result.attempts],
            "validation_warnings": result.validation.get("warnings",[]),
        }
        if result.status != "ready_for_retrieval":
            return stop("failure_stop", "no_useful_action", dict(trace, reason="stage2_generation_failed"), result.validation.get("errors", ()))
        selected = self.stage3.select_plan(
            result, state=state, snapshot=snapshot, candidates=candidates, ranked=ranked,
            round_index=morphology_actions_used, max_actions=morphology_budget, availability=availability,
            mandatory_task=state.dysplasia_assessment,
        )
        if not two:
            return selected
        evaluator = getattr(self.stage3_selector, 'evaluate_evidence_queue', None)
        queue, queue_error = {}, None
        if evaluator is not None:
            supplied = copy.deepcopy(result)
            try:
                queue = evaluator(
                    supplied, agent_state=copy.deepcopy(state), snapshot=copy.deepcopy(snapshot),
                    roi_candidates=copy.deepcopy(candidates), reviewer_availability=dict(availability),
                    queue_context=dict(queue_context),
                    value_policy_id=self.evidence_engine.decision_policy.acquisition_policy_id,
                )
                if supplied.to_dict() != result.to_dict():
                    raise ValueError('Queue evaluator modified its source plan')
                queue = validate_queue(queue, context=queue_context, planning_result=result, candidates=candidates,
                                       value_policy_id=self.evidence_engine.decision_policy.acquisition_policy_id, state=state)
            except L1ValidationError:raise
            except (ValueError, TypeError, KeyError, RuntimeError) as exc:
                queue = dict(state.evidence_queue, complete=False) if state.evidence_queue else {}
                queue_error = str(exc)
        else:
            queue = dict(state.evidence_queue, complete=False) if state.evidence_queue else {}
            queue_error = 'evidence_queue_evaluator_not_configured'
        evaluated = self.stage5.evaluate_decision(state, queue=queue)
        report = evaluated.diagnostic_readiness
        trace = dict(selected.priority_trace, evidence_queue=queue, diagnostic_readiness=report,
                     evidence_queue_error=queue_error)
        if report['diagnostic_ready']:
            return replace(stop('sufficient_evidence_stop', 'diagnostic_ready', trace), priority_trace=trace)
        if report['condition2']['satisfied']:
            trace['reason'] = report['next_action'].get('reason', 'confidence_below_threshold')
            return replace(stop('unresolved_stop', 'no_useful_action', trace, report['unresolved_questions']), priority_trace=trace)
        if queue and not selected.stop:
            action_traces = {row.get('action_id'): row
                             for row in selected.priority_trace.get('selected_action_traces', ())}
            missing = []
            for action in selected.selected_actions:
                clue_id = action_traces.get(action.action_id, {}).get('stage2_clue_id')
                matching = [task for task in queue['tasks']
                            if (task.get('action_id') == action.action_id
                                or (task.get('clue_id') == clue_id and action.roi_id in task.get('roi_ids', ())))
                            and task.get('actionable') and task.get('status') in ('pending', 'retrieved')
                            and (task.get('critical') or (task.get('expected_value') is not None
                                 and task['expected_value'] >= self.evidence_engine.decision_policy.minimum_task_value))]
                if not matching:
                    missing.append(action.action_id)
            if missing:
                trace['reason'] = 'selected_actions_have_no_high_value_queue_task'
                trace['missing_selected_action_ids'] = missing
                return replace(stop('unresolved_stop', 'no_useful_action', trace, report['unresolved_questions']), priority_trace=trace)
        if selected.stop and report['condition2']['high_value_tasks']:
            trace['reason'] = 'high_value_evidence_task_not_selected'
        return replace(selected, priority_trace=trace)





    @staticmethod
    def _reject_disabled_runtime_evidence(records):
        forbidden = {
            "architecture_patch_evidence",
            "spatial_evidence",
            "spatial_derived_evidence",
        }
        rejected = []
        unsupported = []
        for record in records:
            if isinstance(record, Mapping):
                evidence_type = record.get("evidence_type")
            else:
                evidence_type = getattr(record, "evidence_type", None)
            if evidence_type in forbidden:
                rejected.append(str(evidence_type))
            elif evidence_type != "tissue_context_evidence":
                unsupported.append(str(evidence_type))
        if rejected:
            raise ValueError(
                "AgentFlow v2 rejects disabled Architecture/Spatial evidence types: {0}".format(
                    sorted(set(rejected))
                )
            )
        if unsupported:
            raise ValueError(
                "AgentFlow v2 initial_evidence accepts only Mucosa tissue_context_evidence: {0}".format(
                    sorted(set(unsupported))
                )
            )

    @staticmethod
    def _assert_replay_compatible(
        state,
        seed_status,
        seed_rows,
        dsmil_payload,
        manifest_path,
        output_path,
    ):
        if state.hypothesis_seed_status != seed_status:
            raise ValueError(
                "Persisted AgentState DSMIL status does not match the current adapter result"
            )
        persisted_rows = json.loads(
            json.dumps(list(state.hypothesis_seeds), ensure_ascii=False, sort_keys=True)
        )
        current_rows = json.loads(
            json.dumps(list(seed_rows), ensure_ascii=False, sort_keys=True)
        )
        if persisted_rows != current_rows:
            # New initialization canonicalizes tied Top-3 scores. Older runs may
            # retain the producer's tie order; both must replay without reseeding.
            initialized = HypothesisInitializer().initialize(state.case_id, dsmil_payload)
            canonical_rows = (
                [dict(seed) for seed in initialized.state.hypothesis_seeds]
                if initialized.state is not None else None
            )
            if persisted_rows != canonical_rows:
                raise ValueError(
                    "Persisted AgentState DSMIL seed payload does not match the current adapter result"
                )
        persisted_manifest = str(state.case_context.get("five_x_manifest_ref", ""))
        current_manifest = str(Path(manifest_path).resolve())
        if persisted_manifest and persisted_manifest != current_manifest:
            raise ValueError(
                "Persisted AgentState five_x manifest provenance does not match the current run"
            )
        if not output_path:
            return
        seed_path = Path(output_path) / "dsmil" / "hypothesis_seed.json"
        if not seed_path.exists():
            raise ValueError("Persisted AgentState is missing its DSMIL hypothesis seed artifact")
        stored_payload = json.loads(seed_path.read_text(encoding="utf-8"))
        provenance_fields = (
            "manifest_sha256",
            "uni_feature_cache_sha256",
            "checkpoint_sha256",
            "checkpoint",
            "model_version",
            "source_model",
        )
        stored_provenance = dict(stored_payload.get("provenance") or {})
        current_provenance = dict(dsmil_payload.get("provenance") or {})
        for field in provenance_fields:
            if stored_provenance.get(field) != current_provenance.get(field):
                raise ValueError(
                    "Persisted DSMIL provenance field {0} does not match the current run".format(
                        field
                    )
                )
        for field in (
            "status",
            "morphology_probabilities",
            "top3_morphology_hypotheses",
            "dysplasia_candidate_scores",
        ):
            if stored_payload.get(field) != dsmil_payload.get(field):
                raise ValueError(
                    "Persisted DSMIL field {0} does not match the current run".format(
                        field
                    )
                )

    @staticmethod
    def _sanitize_case_context(case_context):
        allowed_types = {
            "case_alias": str,
            "specimen_site": str,
            "downstream_task": str,
            "observation_metadata_source": str,
            "source_code": str,
            "source_format": str,
            "slide_id": str,
            "diagnostic_scope_status": str,
            "wsi_metadata_ref": str,
            "five_x_manifest_ref": str,
            "uni_feature_cache_ref": str,
            "dsmil_prediction_ref": str,
            "dsmil_checkpoint_ref": str,
            "dsmil_model_version": str,
            "dsmil_status": str,
            "non_clinical": bool,
            "global_morphology": (list, tuple),
        }
        payload = dict(case_context or {})
        unknown = set(payload) - set(allowed_types)
        if unknown:
            raise ValueError(
                "case_context contains fields outside the v2 inference allowlist: {0}".format(
                    sorted(unknown)
                )
            )
        for key, value in payload.items():
            expected_type = allowed_types[key]
            if not isinstance(value, expected_type):
                raise ValueError(
                    "case_context.{0} must be a flat {1}".format(
                        key,
                        expected_type.__name__,
                    )
                )
            if key == "global_morphology":
                if any(not isinstance(row, Mapping) for row in value):
                    raise ValueError("case_context.global_morphology must contain objects")
        if payload.get("diagnostic_scope_status") not in (
            None,
            "adequate",
            "incomplete",
            "out_of_scope_suspected",
        ):
            raise ValueError("case_context diagnostic_scope_status is invalid")
        payload.setdefault("diagnostic_scope_status", "incomplete")
        payload.setdefault("non_clinical", True)
        return payload

    @staticmethod
    def _state_trace_event(
        case_id,
        event_id,
        round_id,
        actor,
        input_state,
        output_state,
        action,
        plan=None,
        request_id=None,
        observation_ids=(),
        evidence_ids=(),
        belief_update=None,
    ):
        return {
            "schema_version": "agent_trace_event_v2",
            "event_id": str(event_id),
            "case_id": str(case_id),
            "round_id": int(round_id),
            "actor": str(actor),
            "input_state_id": input_state.state_id,
            "output_state_id": output_state.state_id,
            "action": str(action),
            "plan_id": (plan.plan_id if plan else None),
            "reviewer_request_id": request_id,
            "observation_ids": list(observation_ids),
            "evidence_ids": list(evidence_ids),
            "belief_update_id": (belief_update.update_id if belief_update else None),
            "hypothesis_seed_status": getattr(
                output_state,
                "hypothesis_seed_status",
                "not_provided",
            ),
            "hypothesis_seed_ids": [
                row.get("seed_id")
                for row in getattr(output_state, "hypothesis_seeds", ())
            ],
            "hypothesis_scores_before": {
                item.hypothesis_id: item.evidence_score for item in input_state.hypotheses
            },
            "hypothesis_scores_after": {
                item.hypothesis_id: item.evidence_score for item in output_state.hypotheses
            },
            "ranking_before": {
                item.hypothesis_id: item.ranking_score for item in input_state.hypotheses
            },
            "ranking_after": {
                item.hypothesis_id: item.ranking_score for item in output_state.hypotheses
            },
            "termination_status": output_state.termination_state.decision,
            "termination_reason": output_state.termination_state.reason,
            "caused_by_evidence_ids": (
                list(plan.caused_by_evidence_ids) if plan else list(evidence_ids)
            ),
            "selected_discriminator_id": (
                plan.selected_discriminator_id if plan else None
            ),
            "selected_question_id": (
                plan.selected_question.question_id
                if plan and plan.selected_question
                else None
            ),
            "selected_reviewer_id": (
                plan.selected_action.reviewer_id
                if plan and plan.selected_action
                else None
            ),
            "selected_task_profile": (
                plan.selected_action.task_profile
                if plan and plan.selected_action
                else None
            ),
            "selected_roi_id": (
                plan.selected_action.roi_id
                if plan and plan.selected_action
                else None
            ),
            "selected_scale": (
                plan.selected_action.scale
                if plan and plan.selected_action
                else None
            ),
            "selected_action_ids": [
                action.action_id for action in (plan.selected_actions if plan else ())
            ],
            "selected_action_count": len(plan.selected_actions) if plan else 0,
            "priority_trace": (dict(plan.priority_trace) if plan else {}),
        }



    @staticmethod
    def _chief_decision_trace(state, plan, decision, dsmil_payload, stage5_mode="iterative", chief_agent="rule_based", direct_explanation=None):
        return {
            "schema_version": "chief_decision_trace_v2",
            "state_id": state.state_id,
            "ledger_snapshot_id": state.ledger_snapshot_id,
            "termination_status": state.termination_state.decision,
            "termination_reason": state.termination_state.reason,
            "diagnostic_scope_status": state.diagnostic_scope_status,
            "dsmil_hypothesis_seed": dict(dsmil_payload),
            "dsmil_top1_is_not_final_label": True,
            "final_hypotheses": [item.to_dict() for item in state.hypotheses],
            "belief_update_ids": [item.update_id for item in state.belief_history],
            "reviewer_ledger_record_ids": [
                row.get("reviewer_ledger_record_id")
                for row in state.review_history
                if row.get("reviewer_ledger_record_id")
            ],
            "review_request_ids": [
                row.get("request_id") for row in state.review_history if row.get("request_id")
            ],
            "contradiction_ids": [
                relation.relation_id
                for relation in state.evidence_relations
                if relation.relation_type in ("true_contradiction", "quality_disagreement")
            ],
            "heterogeneity_ids": [
                relation.relation_id
                for relation in state.evidence_relations
                if relation.relation_type == "spatial_heterogeneity"
            ],
            "unresolved_discriminator_ids": [
                item.discriminator_id
                for item in state.discriminators
                if item.status != "resolved"
            ],
            "final_plan_id": plan.plan_id,
            "chief_status": decision.status,
            "stage5_mode": stage5_mode,
            "chief_agent": chief_agent,
            "code_authorized_hypothesis": decision.morphology_hypothesis_id,
            "code_authorized_status": decision.status,
            "explanation_status": (direct_explanation or {}).get("explanation_status", "not_run"),
            "normalization_audit": {k: (direct_explanation or {}).get(k) for k in ("raw_class_scores", "raw_score_sum", "raw_score_sum_status", "normalization_method", "normalization_policy_version", "scale_max", "scaled_denominator", "proposal_contract_version", "evidence_validation_status")},
            "prompt_hash": (direct_explanation or {}).get("prompt_hash"),
            "input_evidence_ids": (direct_explanation or {}).get("input_evidence_ids", []),
            "validated_claims": (direct_explanation or {}).get("claims", []),
            "review_flags": (direct_explanation or {}).get("review_flags", []),
            "validation_failures": (direct_explanation or {}).get("validation_failures", []),
            "fallback_reason": (direct_explanation or {}).get("fallback_reason"),
            "research_prediction": decision.research_prediction,
            "output_policy": decision.output_policy,
            "chief_final_label": decision.final_label,
            "supporting_evidence_ids": list(decision.supporting_evidence_ids),
            "conflicting_evidence_ids": list(decision.conflicting_evidence_ids),
            "management_recommendation_generated": False,
            "non_clinical": True,
        }





    def _morphology_action_count(self, history):
        rows = tuple(history or ())
        if not self._legacy_shared_budget:
            return len(rows)
        if any(row.get('assessment_type') == 'COMPOSITIONAL_RATIO' for row in rows):
            return len(rows)
        identities = set()
        for row in rows:
            identities.add((
                row.get('roi_id'), row.get('reviewer'), row.get('task_profile'),
                tuple(sorted(row.get('target_features', ()))),
            ))
        return len(identities)

    @staticmethod
    def _write_json(path, payload):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _write_jsonl(path, rows):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    @staticmethod
    def _append_jsonl(path, row):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


# Both spellings are kept local to v2 so callers do not need the v1 orchestrator.
AgentFlowOrchestratorV2 = AgentFlowV2Orchestrator


__all__ = [
    "AgentFlowOrchestratorV2",
    "AgentFlowV2Orchestrator",
    "AgentFlowV2Result",
    "CropArtifact",
    "ExistingImageROICropper",
    "ROICropper",
    "ROICropperError",
    "VirtualROICropper",
    "WSIROICropperV2",
]
