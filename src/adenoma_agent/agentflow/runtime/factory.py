"""Runtime assembly shared by the AgentFlow service and small integrations.

The command line bootstrap predates the HTTP service and intentionally keeps
its argument parser.  This module provides the same assembly as a callable
factory so a resident service can create one case-scoped runtime without
starting a subprocess for every request.
"""

import json
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

import yaml

from adenoma_agent.agentflow.chief import RuleBasedChiefAgent
from adenoma_agent.agentflow.knowledge import default_knowledge_base
from adenoma_agent.agentflow.legacy.planner import LegacyPlanningAgent
from adenoma_agent.agentflow.runtime.orchestrator import (
    AgentFlowV2Orchestrator,
    ExistingImageROICropper,
    VirtualROICropper,
    WSIROICropperV2,
)
from adenoma_agent.agentflow.stages.stage1_hypothesis.dsmil import DSMILHypothesisAdapter
from adenoma_agent.agentflow.stages.stage2_planning.service import PlanningAgent
from adenoma_agent.agentflow.stages.stage2_planning.transport import (
    DeepSeekAPIPlanningBackend,
    HttpPlanningBackend,
)
from adenoma_agent.agentflow.stages.stage3_retrieval.candidates import ManifestROICandidateBuilder
from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.conch import (
    ConchZeroShotAllPatchClient,
)
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import (
    HttpReviewerBackend,
    PathoReasonerR1ReviewerBackend,
    LocalPathReasonerReviewerBackend,
    ScriptedReviewerBackend,
    UnavailableReviewerBackend,
    default_reviewer_registry,
)
from adenoma_agent.agentflow.stages.stage5_evidence.engine import EvidenceEngine
from adenoma_agent.agentflow.stages.stage5_evidence.deepseek import DeepSeekStage5Diagnosis
from adenoma_agent.agentflow.stages.stage5_evidence.configuration import stage5_configuration


REPO_ROOT = Path(__file__).resolve().parents[4]


def repository_path(value: Any, root: Path = REPO_ROOT) -> Optional[Path]:
    if value in (None, ""):
        return None
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else root / path


def read_runtime_config(config_path: Any) -> Mapping[str, Any]:
    path = repository_path(config_path) or (REPO_ROOT / "configs" / "agentflow" / "runtime_v2.yaml")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def build_runtime(
    runtime_config: Mapping[str, Any],
    *,
    case_id: str,
    validation_mode: Optional[str] = None,
    wsi_path: Any = None,
    reviewer_backend: str = "",
    reviewer_endpoint: str = "",
    reviewer_script: Any = None,
    reviewer_model_id: str = "shared_reviewer_http",
    reviewer_model_version: str = "unreported",
    reviewer_timeout_seconds: float = 120.0,
    planning_backend: str = "",
    planning_endpoint: str = "",
    planning_api_key_file: str = "",
    planning_model: str = "",
    planning_thinking_type: str = "",
    planning_reasoning_effort: str = "",
    max_actions: Optional[int] = None,
    morphology_max_actions: Optional[int] = None,
    dysplasia_max_actions: Optional[int] = None,
    max_planning_rounds: Optional[int] = None,
    stage5_mode: str = "",
    slide_dimensions: Optional[Tuple[int, int]] = None,
    base_magnification: Optional[float] = None,
    mpp: Optional[Tuple[float, float]] = None,
    allow_synthetic_stub: bool = False,
    dsmil_config_path: Any = None,
    conch_endpoint: str = "",
    conch_timeout_seconds: Optional[float] = None,
    conch_batch_size: Optional[int] = None,
    conch_source_magnification: Optional[float] = None,
):
    """Build a case-scoped orchestrator and its cropper.

    Model processes are deliberately not started here.  The configured HTTP
    and PathoReasoner backends remain the existing model boundaries, while the
    returned cropper owns any case-specific WSI reader and must be closed by
    the caller.
    """
    from adenoma_agent.agentflow.contracts.validation import validation_mode as check_mode
    validation_mode=check_mode(validation_mode or runtime_config.get('validation_mode','strict'))
    dsmil_config = runtime_config.get("dsmil", {}) or {}
    roi_config = runtime_config.get("roi_candidates", {}) or {}
    planner_config = runtime_config.get("planner", {}) or {}
    workflow_mode = str(runtime_config.get("workflow_mode", "direct_11class"))
    stage5_mode = str(stage5_mode or runtime_config.get("stage5_mode", "iterative"))
    evidence_review_mode, stage5_config = stage5_configuration(runtime_config)
    if workflow_mode not in ("direct_11class", "separate_dysplasia_pipeline", "unified_stage1_5_dysplasia"):
        raise ValueError("Unsupported AgentFlow workflow_mode")
    budget_config = runtime_config.get("runtime_budget", {}) or {}
    reviewer_config = runtime_config.get("reviewers", {}) or {}
    conch_config = (runtime_config.get("assessment_backends", {}) or {}).get(
        "conch_zero_shot_all_patches", {}
    ) or {}
    chief_config = runtime_config.get("chief", {}) or {}

    registry = default_reviewer_registry(
        repository_path(
            reviewer_config.get("registry", "configs/agentflow/reviewer_registry_v1.json")
        )
    )
    if workflow_mode == "direct_11class":
        from adenoma_agent.agentflow.knowledge import direct_diagnosis_knowledge_base
        knowledge_base = direct_diagnosis_knowledge_base()
    else:
        knowledge_base = default_knowledge_base(repository_path(
            chief_config.get("knowledge_base", "configs/agentflow/knowledge_base_v1.json")))
    legacy_planner = LegacyPlanningAgent(
        knowledge_base=knowledge_base,
        registry=registry,
        action_weights=planner_config.get("action_weights"),
        priority_weights=planner_config.get("reviewer_priority"),
        margin_threshold=float(planner_config.get("top_hypothesis_margin", 0.10)),
        evidence_margin_threshold=float(planner_config.get("evidence_score_margin", 0.50)),
        minimum_evidence_quality=float(planner_config.get("minimum_required_evidence_quality", 0.50)),
    )

    planning_mode = str(planner_config.get("mode", "llm_only"))
    if planning_mode not in ("llm_only", "legacy"):
        raise ValueError("planner.mode must be llm_only or explicit legacy")
    stage2_planner = None
    stage5_diagnosis = None
    if planning_mode == "llm_only":
        backend_name = planning_backend or str(planner_config.get("backend", "deepseek_api"))
        endpoint = planning_endpoint or str(
            planner_config.get("endpoint", "https://api.deepseek.com/chat/completions")
        )
        if backend_name == "deepseek_api":
            key_file = planning_api_key_file or str(planner_config.get("api_key_file", ""))
            key_path = repository_path(key_file)
            backend = DeepSeekAPIPlanningBackend(
                api_key_file=str(key_path.resolve()) if key_path else None,
                endpoint=endpoint,
                model=planning_model or str(planner_config.get("model", "deepseek-flash")),
                timeout_seconds=float(planner_config.get("timeout_seconds", 180)),
                temperature=float(planner_config.get("temperature", 0.0)),
                json_mode=bool(planner_config.get("json_mode", True)),
                thinking_type=planning_thinking_type or planner_config.get("thinking_type", "enabled"),
                reasoning_effort=planning_reasoning_effort or planner_config.get("reasoning_effort"),
            )
        elif backend_name == "http":
            backend = HttpPlanningBackend(
                endpoint,
                timeout_seconds=float(planner_config.get("timeout_seconds", 180)),
            )
        else:
            raise ValueError("planner.backend must be deepseek_api or http")
        stage2_planner = PlanningAgent(
            backend=backend,
            prompt_path=repository_path(
                planner_config.get("prompt", "projects/agentflow/prompts/differential_diagnosis_planner.md")
            ),
            max_attempts=int(planner_config.get("max_attempts", 2)),
            max_new_tokens=int(planner_config.get("max_new_tokens", 12000)),
            magnification_contract=planner_config.get('magnification_contract','singleton_array_v1'),
            morphology_clue_count=planner_config.get("morphology_clue_count"),
        )
        # ``stage5_chief`` is the direct-mode contract; retain the old key as
        # a read-only compatibility alias for existing runtime YAML files.
        if bool(stage5_config.get("enabled", False)) and stage5_mode == "direct":
            stage5_diagnosis = DeepSeekStage5Diagnosis(mode=stage5_config.get("mode", "explanation"), 
                backend=backend,
                prompt_path=repository_path(stage5_config.get("prompt", "projects/agentflow/prompts/stage5_direct_chief.md")),
                max_new_tokens=int(stage5_config.get("explanation_max_new_tokens", stage5_config.get("max_new_tokens", 6000))),
                evidence_max_new_tokens=int(stage5_config.get("evidence_max_new_tokens", 8000)),
                evidence_assessment_enabled=bool(stage5_config.get("evidence_assessment_enabled", True)),
                explanation_enabled=bool(stage5_config.get("explanation_enabled", True)),
            )

    chief_agent = RuleBasedChiefAgent(
        knowledge_base=knowledge_base,
        max_conflict_rounds=int(planner_config.get("max_conflict_resolution_rounds", 2)),
        enable_management_recommendation=False,
        require_reviewer_evidence=bool(chief_config.get("require_reviewer_evidence", True)),
        dysplasia_label_projection=(
            json.loads(repository_path(chief_config["dysplasia_label_projection"]).read_text(encoding="utf-8"))
            if chief_config.get("dysplasia_label_projection") else None
        ),
    )
    class_map_path = repository_path(
        dsmil_config_path or dsmil_config.get("class_map", "configs/agentflow/dsmil_pretrained_10x_fold0.json")
    )
    dsmil_adapter = DSMILHypothesisAdapter.from_json(class_map_path)
    observation_config = runtime_config.get('stage4_observation') or {}
    roi_builder = ManifestROICandidateBuilder(
        min_mucosa_coverage=float(roi_config.get("min_mucosa_coverage", 0.30)),
        source_magnification=float(roi_config.get("source_magnification", 5.0)),
        missing_uncertainty=float(roi_config.get("missing_uncertainty", 0.50)),
        physical_tolerance=float(roi_config.get("physical_tolerance", 0.10)),
        enable_serial_section_dedup=bool(roi_config.get("enable_serial_section_dedup", True)),
        serial_section_min_candidates=int(roi_config.get("serial_section_min_candidates", 10)),
    )

    backend_name = reviewer_backend or str(reviewer_config.get("backend") or "unavailable")
    # An explicit endpoint is an explicit request for the HTTP boundary,
    # matching the CLI's endpoint override semantics.
    if reviewer_endpoint and not reviewer_backend:
        backend_name = "http"
    if reviewer_script is not None and not allow_synthetic_stub:
        raise ValueError("Synthetic Reviewer inputs require allow_synthetic_stub=true")
    if mpp is not None and (len(mpp) != 2 or (float(mpp[0]) > 0) != (float(mpp[1]) > 0)):
        raise ValueError("mpp must contain both positive x and y values")
    slide_path = repository_path(wsi_path)
    if slide_path:
        cropper = WSIROICropperV2(
            slide_path=slide_path.resolve(),
            case_alias=case_id,
            base_magnification=(float(base_magnification) if base_magnification else None),
            mpp=((float(mpp[0]), float(mpp[1])) if mpp and float(mpp[0]) > 0 else None),
        )
    elif reviewer_script is not None or backend_name == "scripted":
        cropper = VirtualROICropper()
    else:
        cropper = ExistingImageROICropper()

    patho_config = reviewer_config.get("patho_r1_3b" if backend_name == "patho_r1_3b" else "pathoreasoner_r1", {}) or {}
    if observation_config.get('mode')=='independent_patch_classified_chief_v1' and observation_config.get('max_images_per_sample',1)!=(2 if observation_config.get('response_format')=='mcq_roi_context_v1' else 1):
        raise ValueError('Observation image count differs from configured response format')
    text_structurer = None
    if observation_config.get('mode') == 'narrative_then_structure_v1':
        from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.narrative import build_structurer
        text_structurer = build_structurer(observation_config, REPO_ROOT)

    if backend_name in ("pathoreasoner_r1", "patho_r1_3b"):
        if not slide_path:
            raise ValueError("pathoreasoner_r1 requires wsi_path")
        reviewer = (LocalPathReasonerReviewerBackend if backend_name == "pathoreasoner_r1" else PathoReasonerR1ReviewerBackend)(
            **(dict(adapter_path=patho_config.get("adapter_path")) if backend_name == "pathoreasoner_r1" else {}),
            python_executable=str(patho_config.get("python") or "/data1/yuexin/.conda/envs/patho-r1/bin/python"),
            runner_script=str(repository_path(patho_config.get("runner_script") or ("scripts/agentflow_pathreasoner_single_runner.py" if backend_name == "pathoreasoner_r1" else None) or (("scripts/agentflow_patho_single_runner.py" if observation_config.get("mode")=="independent_patch_classified_chief_v1" else "scripts/agentflow_patho_group_runner.py") if observation_config.get("mode") in ("neutral_patch_group_chief_v1","independent_patch_classified_chief_v1") else "/data1/yuexin/patho-r1-3b/run_patho_r1.py"))),
            model_id=str(patho_config.get("model_id") or (LocalPathReasonerReviewerBackend.model_id if backend_name == "pathoreasoner_r1" else "WenchuanZhang/Patho-R1-3B")),
            model_version=str(patho_config.get("model_version") or ("pathreasoner-r1-qwen2.5-vl-7b-lora-v1" if backend_name == "pathoreasoner_r1" else "patho-r1-3b")),
            cuda_visible_devices=patho_config.get("cuda_visible_devices"),
            timeout_seconds=float(patho_config.get("timeout_seconds", reviewer_timeout_seconds)),
            max_new_tokens=int(observation_config.get("description_max_new_tokens",3000) if observation_config.get("mode") in ("neutral_patch_group_chief_v1","independent_patch_classified_chief_v1") else patho_config.get("max_new_tokens",1200)),
            observation_mode=observation_config.get('mode', 'legacy_json_v1'),
            text_structurer=text_structurer,
            prompt_version=patho_config.get("prompt_version"),
            env_overrides=(
                {"HF_ENDPOINT": patho_config.get("hf_endpoint"),
                 "HUGGINGFACE_HUB_ENDPOINT": patho_config.get("hf_endpoint")}
                if patho_config.get("hf_endpoint") else None
            ),
        )
        if observation_config.get('mode')=='independent_patch_classified_chief_v1':
            from adenoma_agent.agentflow.contracts.observation_context import configure_backend
            configure_backend(reviewer,observation_config,REPO_ROOT)
            if patho_config.get('resident_endpoint'):
                reviewer.env_overrides['AGENTFLOW_PATHREASONER_URL']=patho_config['resident_endpoint']
        reviewer.max_group_images=int(observation_config.get('max_total_images',10))
        reviewer.group_context_capability_verified=bool(observation_config.get('context_capability_verified',False))
    elif backend_name == "scripted" or reviewer_script is not None:
        if reviewer_script is None:
            raise ValueError("scripted reviewer_backend requires reviewer_script")
        reviewer = ScriptedReviewerBackend(reviewer_script)
    elif backend_name == "http" or reviewer_endpoint:
        if not slide_path:
            raise ValueError("HTTP Reviewer requires wsi_path")
        reviewer = HttpReviewerBackend(
            endpoint=reviewer_endpoint,
            timeout_seconds=float(reviewer_timeout_seconds),
            model_id=reviewer_model_id,
            model_version=reviewer_model_version,
        )
    else:
        reviewer = UnavailableReviewerBackend()

    if observation_config.get('mode') in ('neutral_patch_group_chief_v1','independent_patch_classified_chief_v1') and getattr(reviewer,'observation_mode',None)!=observation_config.get('mode'):
        raise ValueError('Neutral group mode requires a native group-capable backend; select explicit legacy mode for old backends')

    conch_client = None
    if bool(conch_config.get("enabled", False)):
        conch_client = ConchZeroShotAllPatchClient(
            endpoint=str(conch_endpoint or conch_config.get("endpoint", "http://127.0.0.1:8200/predict")),
            timeout_seconds=float(conch_timeout_seconds if conch_timeout_seconds is not None else conch_config.get("timeout_seconds", 240)),
            batch_size=int(conch_batch_size if conch_batch_size is not None else conch_config.get("batch_size", 32)),
            model_version=str(conch_config.get("model_version", "unreported")),
            hierarchical_checkpoint=str(conch_config.get("hierarchical_checkpoint", "shared/models/CONCH/pytorch_model.bin")),
            hierarchical_device=str(conch_config.get("hierarchical_device", "cuda:0")),
            hierarchical_endpoint=conch_config.get("hierarchical_endpoint"),
        )
    decision_config = dict(runtime_config.get("diagnostic_decision", {}) or {})
    for key in ("prior_calibration_artifact", "confidence_calibration_artifact"):
        if decision_config.get(key):
            decision_config[key] = str(repository_path(decision_config[key]).resolve())
    evidence_engine = EvidenceEngine(
        knowledge_base=knowledge_base,
        policy=runtime_config.get("evidence_engine", {}) or {},
        decision_policy=decision_config,
    )
    runtime = AgentFlowV2Orchestrator(
        validation_mode=validation_mode,
        dsmil_adapter=dsmil_adapter,
        roi_builder=roi_builder,
        planner=legacy_planner,
        stage2_planner=stage2_planner,
        reviewer_backend=reviewer,
        retrieval_patch_count=int(observation_config.get('retrieval_patch_count',5)),
        registry=registry,
        chief_agent=chief_agent,
        cropper=cropper,
        max_actions=int(max_actions if max_actions is not None else planner_config.get("max_actions", 8)),
        morphology_max_actions=int(morphology_max_actions if morphology_max_actions is not None else budget_config.get("morphology_max_actions", 8)),
        dysplasia_max_actions=int(dysplasia_max_actions if dysplasia_max_actions is not None else budget_config.get("dysplasia_max_actions", 2)),
        max_planning_rounds=int(max_planning_rounds if max_planning_rounds is not None else budget_config.get("max_planning_rounds", 3)),
        max_retries_per_reviewer=int(reviewer_config.get("max_retries_per_reviewer", 1)),
        max_schema_repairs=int(reviewer_config.get("max_schema_repairs", 1)),
        require_contract_validator=bool(
            (reviewer_config.get("json_schema_validation", {}) or {}).get("required_in_production", True)
        ) and not bool(getattr(reviewer, "synthetic_stub", False)),
        task_registry=runtime_config.get("task_registry"),
        conch_client=conch_client,
        conch_source_magnification=float(conch_source_magnification if conch_source_magnification is not None else conch_config.get("source_magnification", 5.0)),
        workflow_mode=workflow_mode,
        output_policy=runtime_config.get("output_policy", "single_pass_top3_research_v1"), stage5_mode=stage5_mode,
        stage5_diagnosis=stage5_diagnosis,
        evidence_review_mode=evidence_review_mode,
        evidence_engine=evidence_engine,
    )
    if observation_config.get('mode')=='independent_patch_classified_chief_v1':
        from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.fragment_classification import build_classifier
        runtime.stage5.fragment_classifier=build_classifier(dict(observation_config,validation_mode=validation_mode),REPO_ROOT)
    return runtime, cropper


__all__ = ["REPO_ROOT", "build_runtime", "read_runtime_config", "repository_path"]
