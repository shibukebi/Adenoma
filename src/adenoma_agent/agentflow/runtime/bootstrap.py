#!/usr/bin/env python3
"""Run AgentFlow v2 from a mucosa 5x manifest and external UNI-DSMIL input."""

import argparse
import json
import sys
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[4]
from adenoma_agent.agentflow.chief import RuleBasedChiefAgent  # noqa: E402
from adenoma_agent.agentflow.stages.stage1_hypothesis.dsmil import DSMILHypothesisAdapter  # noqa: E402
from adenoma_agent.agentflow.stages.stage5_evidence.engine import EvidenceEngine  # noqa: E402
from adenoma_agent.agentflow.knowledge import default_knowledge_base  # noqa: E402
from adenoma_agent.agentflow.runtime.inputs import MucosaEvidenceBridge  # noqa: E402
from adenoma_agent.agentflow.runtime.orchestrator import (  # noqa: E402
    AgentFlowV2Orchestrator,
    ExistingImageROICropper,
    VirtualROICropper,
    WSIROICropperV2,
)
from adenoma_agent.agentflow.legacy.planner import LegacyPlanningAgent
from adenoma_agent.agentflow.stages.stage2_planning.service import PlanningAgent  # noqa: E402
from adenoma_agent.agentflow.stages.stage2_planning.transport import (  # noqa: E402
    DeepSeekAPIPlanningBackend,
    HttpPlanningBackend,
)
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import (  # noqa: E402
    HttpReviewerBackend,
    PathoReasonerR1ReviewerBackend,
    LocalPathReasonerReviewerBackend,
    ScriptedReviewerBackend,
    UnavailableReviewerBackend,
    default_reviewer_registry,
)
from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.conch import (  # noqa: E402
    ConchZeroShotAllPatchClient,
)
from adenoma_agent.agentflow.stages.stage3_retrieval.candidates import ManifestROICandidateBuilder  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run AgentFlow v2: mucosa manifest -> external UNI-DSMIL seed -> Reviewers -> Chief."
        )
    )
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "configs" / "agentflow" / "runtime_v2.yaml"),
    )
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--specimen-site")
    parser.add_argument("--downstream-task")
    parser.add_argument("--observation-metadata-source")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--five-x-manifest", default="")
    source.add_argument(
        "--mucosa-output-dir",
        default="",
        help="Compact Mucosa output containing manifest/tile_index/five_x_patch_manifest.",
    )
    parser.add_argument(
        "--dsmil-predictions-jsonl",
        default="",
        help="External DSMIL prediction JSONL. Missing input yields model_unavailable.",
    )
    parser.add_argument(
        "--uni-feature-cache",
        default="",
        help="Existing UNI feature cache used by an external checkpoint/plugin.",
    )
    parser.add_argument("--dsmil-checkpoint", default="")
    parser.add_argument("--dsmil-manifest", default="", help="MIL patch manifest (10x by default), separate from the 5x ROI manifest.")
    parser.add_argument("--dsmil-features", default="", help="Existing MIL UNI .pt bag; alternative to the MIL manifest/cache.")
    parser.add_argument("--dsmil-feature-magnification", choices=["5x", "10x"], default=None)
    parser.add_argument("--dsmil-config", default="", help="DSMIL adapter JSON; selects pretrained fold and checkpoint together.")
    parser.add_argument("--dsmil-plugin", default="")
    parser.add_argument(
        "--reviewer-script-json",
        default="",
        help="Explicit non-clinical question/reviewer -> response queue mapping.",
    )
    parser.add_argument(
        "--reviewer-endpoint",
        default="",
        help="Generic Reviewer /predict endpoint returning ReviewerObservationV1.",
    )
    parser.add_argument(
        "--reviewer-backend",
        choices=("auto", "pathoreasoner_r1", "patho_r1_3b", "http", "scripted", "unavailable"),
        default="auto",
        help="Stage 4 backend; auto reads reviewers.backend from the runtime config.",
    )
    parser.add_argument("--pathoreasoner-python", default="")
    parser.add_argument("--pathoreasoner-runner", default="")
    parser.add_argument("--pathoreasoner-model-id", default="")
    parser.add_argument("--pathoreasoner-model-version", default="")
    parser.add_argument("--pathoreasoner-cuda-visible-devices", default="")
    parser.add_argument('--stage4-observation-mode',choices=['legacy_json_v1','narrative_then_structure_v1','neutral_patch_group_chief_v1','independent_patch_classified_chief_v1'])
    parser.add_argument('--retrieval-patch-count',type=int,choices=range(1,6))
    parser.add_argument("--reviewer-timeout-seconds", type=float, default=120.0)
    parser.add_argument("--reviewer-model-id", default="shared_reviewer_http")
    parser.add_argument("--reviewer-model-version", default="unreported")
    parser.add_argument("--planning-endpoint", default="", help="Raw-only DeepSeek /planning endpoint.")
    parser.add_argument("--planning-backend", choices=("deepseek_api", "http"), default="", help="Stage 2 backend.")
    parser.add_argument("--planning-api-key-file", default="", help="File containing the DeepSeek API key.")
    parser.add_argument("--planning-model", default="", help="DeepSeek model, for example deepseek-flash.")
    parser.add_argument("--planning-thinking-type", choices=("disabled", "enabled"), default="", help="DeepSeek Thinking Mode.")
    parser.add_argument("--planning-reasoning-effort", choices=("low", "high", "max"), default="", help="DeepSeek reasoning effort.")
    parser.add_argument("--allow-synthetic-stub", action="store_true")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--wsi",
        default="",
        help="WSI/raster source used to materialize manifest-derived Reviewer ROIs.",
    )
    parser.add_argument("--base-magnification", type=float, default=0.0)
    parser.add_argument("--mpp-x", type=float, default=0.0)
    parser.add_argument("--mpp-y", type=float, default=0.0)
    parser.add_argument("--slide-width", type=int, default=0)
    parser.add_argument("--slide-height", type=int, default=0)
    parser.add_argument("--max-actions", type=int, default=None)
    parser.add_argument("--morphology-max-actions", type=int, default=None)
    parser.add_argument("--dysplasia-max-actions", type=int, default=None)
    parser.add_argument("--max-planning-rounds", type=int, default=None)
    parser.add_argument("--conch-endpoint", default="", help="CONCH all-patch /predict endpoint.")
    parser.add_argument("--conch-timeout-seconds", type=float, default=0.0)
    parser.add_argument("--conch-batch-size", type=int, default=0)
    parser.add_argument("--conch-source-magnification", type=float, default=0.0)
    return parser.parse_args()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_yaml(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def repository_path(value):
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def configured_path(config, key, override):
    if override:
        return str(Path(override).resolve())
    value = config.get(key)
    if not value:
        return None
    return str(repository_path(value).resolve())


def main():
    args = parse_args()
    runtime_config = read_yaml(args.config)
    dsmil_config = runtime_config.get("dsmil", {})
    roi_config = runtime_config.get("roi_candidates", {})
    planner_config = runtime_config.get("planner", {})
    budget_config = runtime_config.get("runtime_budget", {}) or {}
    reviewer_config = runtime_config.get("reviewers", {})
    conch_config = (
        runtime_config.get("assessment_backends", {})
        .get("conch_zero_shot_all_patches", {})
    )
    chief_config = runtime_config.get("chief", {})

    registry = default_reviewer_registry(
        repository_path(
            reviewer_config.get(
                "registry",
                "configs/agentflow/reviewer_registry_v1.json",
            )
        )
    )
    knowledge_base = default_knowledge_base(
        repository_path(
            chief_config.get(
                "knowledge_base",
                "configs/agentflow/knowledge_base_v1.json",
            )
        )
    )
    planner = LegacyPlanningAgent(
        knowledge_base=knowledge_base,
        registry=registry,
        action_weights=planner_config.get("action_weights"),
        priority_weights=planner_config.get("reviewer_priority"),
        margin_threshold=float(planner_config.get("top_hypothesis_margin", 0.10)),
        evidence_margin_threshold=float(
            planner_config.get("evidence_score_margin", 0.50)
        ),
        minimum_evidence_quality=float(
            planner_config.get("minimum_required_evidence_quality", 0.50)
        ),
    )
    planning_mode = planner_config.get("mode", "llm_only")
    if planning_mode not in ("llm_only", "legacy"):
        raise ValueError("planner.mode must be llm_only or explicit legacy")
    from adenoma_agent.agentflow.stages.stage5_evidence.configuration import stage5_configuration
    from adenoma_agent.agentflow.stages.stage5_evidence.deepseek import DeepSeekStage5Diagnosis
    evidence_review_mode, stage5_config = stage5_configuration(runtime_config)
    stage5_mode = runtime_config.get("stage5_mode", "iterative")
    stage5_diagnosis = None
    stage2_planner = None
    if planning_mode == "llm_only":
        planning_backend = args.planning_backend or planner_config.get("backend", "deepseek_api")
        planning_endpoint = args.planning_endpoint or planner_config.get(
            "endpoint", "https://api.deepseek.com/chat/completions"
        )
        if planning_backend == "deepseek_api":
            api_key_file = args.planning_api_key_file or planner_config.get("api_key_file", "")
            if api_key_file:
                api_key_file = str(repository_path(api_key_file).expanduser().resolve())
            backend = DeepSeekAPIPlanningBackend(
                api_key_file=api_key_file,
                endpoint=planning_endpoint,
                model=args.planning_model or planner_config.get("model", "deepseek-chat"),
                timeout_seconds=float(planner_config.get("timeout_seconds", 180)),
                temperature=float(planner_config.get("temperature", 0.0)),
                json_mode=bool(planner_config.get("json_mode", True)),
                thinking_type=args.planning_thinking_type or planner_config.get("thinking_type", "enabled"),
                reasoning_effort=args.planning_reasoning_effort or planner_config.get("reasoning_effort"),
            )
        elif planning_backend == "http":
            backend = HttpPlanningBackend(
                planning_endpoint,
                timeout_seconds=float(planner_config.get("timeout_seconds", 180)),
            )
        else:
            raise ValueError("planner.backend must be deepseek_api or http")
        stage2_planner = PlanningAgent(
            backend=backend,
            magnification_contract=planner_config.get('magnification_contract','singleton_array_v1'),
            morphology_clue_count=planner_config.get("morphology_clue_count"),
            prompt_path=repository_path(planner_config.get("prompt", "projects/agentflow/prompts/differential_diagnosis_planner.md")),
            max_attempts=int(planner_config.get("max_attempts", 2)),
            max_new_tokens=int(planner_config.get("max_new_tokens", 12000)),
        )
    if stage2_planner is not None and stage5_mode == "direct" and stage5_config.get("enabled", False):
        stage5_diagnosis = DeepSeekStage5Diagnosis(mode=stage5_config.get("mode", "explanation"), backend=backend,
            prompt_path=repository_path(stage5_config.get("prompt", "projects/agentflow/prompts/stage5_direct_chief.md")),
            evidence_assessment_enabled=bool(stage5_config.get("evidence_assessment_enabled", True)),
            explanation_enabled=bool(stage5_config.get("explanation_enabled", True)))
    chief_agent = RuleBasedChiefAgent(
        knowledge_base=knowledge_base,
        max_conflict_rounds=int(
            planner_config.get("max_conflict_resolution_rounds", 2)
        ),
        enable_management_recommendation=False,
        require_reviewer_evidence=bool(
            chief_config.get("require_reviewer_evidence", True)
        ),
        dysplasia_label_projection=(
            read_json(repository_path(chief_config["dysplasia_label_projection"]))
            if chief_config.get("dysplasia_label_projection") else None
        ),
    )

    class_map_path = repository_path(
        args.dsmil_config or dsmil_config.get(
            "class_map",
            "configs/agentflow/dsmil_pretrained_10x_fold0.json",
        )
    )
    dsmil_adapter = DSMILHypothesisAdapter.from_json(class_map_path)
    roi_builder = ManifestROICandidateBuilder(
        min_mucosa_coverage=float(roi_config.get("min_mucosa_coverage", 0.30)),
        source_magnification=float(roi_config.get("source_magnification", 5.0)),
        missing_uncertainty=float(roi_config.get("missing_uncertainty", 0.50)),
        physical_tolerance=float(roi_config.get("physical_tolerance", 0.10)),
        enable_serial_section_dedup=bool(roi_config.get("enable_serial_section_dedup", True)),
        serial_section_min_candidates=int(roi_config.get("serial_section_min_candidates", 10)),
    )

    reviewer_backend_name = args.reviewer_backend
    if reviewer_backend_name == "auto":
        reviewer_backend_name = str(reviewer_config.get("backend") or "unavailable")

    if args.reviewer_script_json and not args.allow_synthetic_stub:
        raise SystemExit("Synthetic Reviewer inputs require --allow-synthetic-stub")
    if bool(args.mpp_x > 0.0) != bool(args.mpp_y > 0.0):
        raise SystemExit("--mpp-x and --mpp-y must be provided together")
    if args.wsi:
        cropper = WSIROICropperV2(
            slide_path=Path(args.wsi).resolve(),
            case_alias=args.case_id,
            base_magnification=(
                args.base_magnification if args.base_magnification > 0.0 else None
            ),
            mpp=((args.mpp_x, args.mpp_y) if args.mpp_x > 0.0 else None),
        )
    elif args.reviewer_script_json or reviewer_backend_name == "scripted":
        cropper = VirtualROICropper()
    else:
        cropper = ExistingImageROICropper()

    patho_config = reviewer_config.get("patho_r1_3b" if reviewer_backend_name == "patho_r1_3b" else "pathoreasoner_r1", {})
    observation_config = dict(runtime_config.get('stage4_observation') or {})
    if args.stage4_observation_mode:observation_config['mode']=args.stage4_observation_mode
    if args.retrieval_patch_count:observation_config['retrieval_patch_count']=args.retrieval_patch_count
    if args.stage4_observation_mode and patho_config.get('runner_script') in ('scripts/agentflow_patho_group_runner.py','scripts/agentflow_patho_single_runner.py'):
        runner_by_mode={'neutral_patch_group_chief_v1':'scripts/agentflow_patho_group_runner.py',
            'independent_patch_classified_chief_v1':'scripts/agentflow_patho_single_runner.py'}
        patho_config=dict(patho_config,runner_script=runner_by_mode.get(args.stage4_observation_mode,'/data1/yuexin/patho-r1-3b/run_patho_r1.py'))
    if observation_config.get('mode')=='independent_patch_classified_chief_v1' and observation_config.get('max_images_per_sample',1)!=(2 if observation_config.get('response_format')=='mcq_roi_context_v1' else 1):
        raise ValueError('Observation image count differs from configured response format')
    text_structurer = None
    if observation_config.get('mode') == 'narrative_then_structure_v1':
        from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.narrative import build_structurer
        text_structurer = build_structurer(observation_config, REPO_ROOT)

    if reviewer_backend_name in ("pathoreasoner_r1", "patho_r1_3b"):
        if not args.wsi:
            raise SystemExit("--reviewer-backend pathoreasoner_r1 requires --wsi to materialize Stage 4 ROIs")
        reviewer_backend = (LocalPathReasonerReviewerBackend if reviewer_backend_name == "pathoreasoner_r1" else PathoReasonerR1ReviewerBackend)(
            **(dict(adapter_path=patho_config.get("adapter_path")) if reviewer_backend_name == "pathoreasoner_r1" else {}),
            python_executable=(args.pathoreasoner_python or patho_config.get("python") or "/data1/yuexin/.conda/envs/patho-r1/bin/python"),
            runner_script=str(REPO_ROOT / (args.pathoreasoner_runner or patho_config.get("runner_script") or ("scripts/agentflow_pathreasoner_single_runner.py" if reviewer_backend_name == "pathoreasoner_r1" else None) or (("scripts/agentflow_patho_single_runner.py" if observation_config.get("mode")=="independent_patch_classified_chief_v1" else "scripts/agentflow_patho_group_runner.py") if observation_config.get("mode") in ("neutral_patch_group_chief_v1","independent_patch_classified_chief_v1") else "/data1/yuexin/patho-r1-3b/run_patho_r1.py"))),
            model_id=(args.pathoreasoner_model_id or patho_config.get("model_id") or (LocalPathReasonerReviewerBackend.model_id if reviewer_backend_name == "pathoreasoner_r1" else "WenchuanZhang/Patho-R1-3B")),
            model_version=(args.pathoreasoner_model_version or patho_config.get("model_version") or ("pathreasoner-r1-qwen2.5-vl-7b-lora-v1" if reviewer_backend_name == "pathoreasoner_r1" else "patho-r1-3b")),
            cuda_visible_devices=(args.pathoreasoner_cuda_visible_devices or patho_config.get("cuda_visible_devices")),
            timeout_seconds=float(patho_config.get("timeout_seconds", args.reviewer_timeout_seconds)),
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
            configure_backend(reviewer_backend,observation_config,REPO_ROOT)
            if patho_config.get('resident_endpoint'):
                reviewer_backend.env_overrides['AGENTFLOW_PATHREASONER_URL']=patho_config['resident_endpoint']
        reviewer_backend.max_group_images=int(observation_config.get('max_total_images',10))
        reviewer_backend.group_context_capability_verified=bool(observation_config.get('context_capability_verified',False))
    elif reviewer_backend_name == "scripted" or args.reviewer_script_json:
        reviewer_backend = ScriptedReviewerBackend(read_json(args.reviewer_script_json))
    elif reviewer_backend_name == "http" or args.reviewer_endpoint:
        if not args.wsi:
            raise SystemExit("--reviewer-endpoint requires --wsi to materialize Reviewer ROIs")
        reviewer_backend = HttpReviewerBackend(
            endpoint=args.reviewer_endpoint,
            timeout_seconds=args.reviewer_timeout_seconds,
            model_id=args.reviewer_model_id,
            model_version=args.reviewer_model_version,
        )
    else:
        reviewer_backend = UnavailableReviewerBackend()

    if observation_config.get('mode') in ('neutral_patch_group_chief_v1','independent_patch_classified_chief_v1') and getattr(reviewer_backend,'observation_mode',None)!=observation_config.get('mode'):
        raise ValueError('Neutral group mode requires a native group-capable backend; select explicit legacy mode for old backends')

    if observation_config.get('mode')=='independent_patch_classified_chief_v1':
        from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.fragment_classification import build_classifier
        reviewer_backend.fragment_classifier=build_classifier(observation_config,REPO_ROOT)

    conch_client = None
    conch_enabled = bool(conch_config.get("enabled", False))
    if conch_enabled:
        conch_client = ConchZeroShotAllPatchClient(
            endpoint=(args.conch_endpoint or conch_config.get("endpoint") or "http://127.0.0.1:8200/predict"),
            timeout_seconds=(args.conch_timeout_seconds if args.conch_timeout_seconds > 0 else float(conch_config.get("timeout_seconds", 240))),
            batch_size=(args.conch_batch_size if args.conch_batch_size > 0 else int(conch_config.get("batch_size", 32))),
            model_version=str(conch_config.get("model_version", "unreported")),
            hierarchical_checkpoint=str(conch_config.get("hierarchical_checkpoint", "shared/models/CONCH/pytorch_model.bin")),
            hierarchical_device=str(conch_config.get("hierarchical_device", "cuda:0")),
            hierarchical_endpoint=conch_config.get("hierarchical_endpoint"),
        )
    conch_source_magnification = (
        args.conch_source_magnification
        if args.conch_source_magnification > 0
        else float(conch_config.get("source_magnification", 5.0))
    )

    initial_evidence = tuple()
    five_x_manifest = args.five_x_manifest
    if args.mucosa_output_dir:
        bridge_payload = MucosaEvidenceBridge().load(args.case_id, args.mucosa_output_dir)
        five_x_manifest = bridge_payload["five_x_manifest_path"]
        initial_evidence = bridge_payload["evidence_records"]

    dimensions = None
    if args.slide_width > 0 and args.slide_height > 0:
        dimensions = (args.slide_width, args.slide_height)
    elif hasattr(cropper, "slide_dimensions"):
        dimensions = cropper.slide_dimensions
    try:
        result = AgentFlowV2Orchestrator(
            dsmil_adapter=dsmil_adapter,
            roi_builder=roi_builder,
            planner=planner,
            stage2_planner=stage2_planner,
            stage1_early_exit=runtime_config.get("stage1_early_exit"),
            workflow_mode=runtime_config.get("workflow_mode", "separate_dysplasia_pipeline"),
            output_policy=runtime_config.get("output_policy", "single_pass_top3_research_v1"), stage5_mode=stage5_mode, stage5_diagnosis=stage5_diagnosis,
            evidence_review_mode=evidence_review_mode,
            reviewer_backend=reviewer_backend,
            retrieval_patch_count=int(observation_config.get('retrieval_patch_count',5)),
            registry=registry,
            chief_agent=chief_agent,
            cropper=cropper,
            max_actions=int(
                args.max_actions
                if args.max_actions is not None
                else planner_config.get("max_actions", 8)
            ),
            morphology_max_actions=int(
                args.morphology_max_actions if args.morphology_max_actions is not None
                else budget_config.get("morphology_max_actions", 8)
            ),
            dysplasia_max_actions=int(
                args.dysplasia_max_actions if args.dysplasia_max_actions is not None
                else budget_config.get("dysplasia_max_actions", 2)
            ),
            max_planning_rounds=int(
                args.max_planning_rounds if args.max_planning_rounds is not None
                else budget_config.get("max_planning_rounds", 3)
            ),
            max_retries_per_reviewer=int(
                reviewer_config.get("max_retries_per_reviewer", 1)
            ),
            max_schema_repairs=int(reviewer_config.get("max_schema_repairs", 1)),
            require_contract_validator=bool(
                reviewer_config.get("json_schema_validation", {}).get(
                    "required_in_production",
                    True,
                )
            )
            and not bool(getattr(reviewer_backend, "synthetic_stub", False)),
            task_registry=runtime_config.get("task_registry"),
            conch_client=conch_client,
            conch_source_magnification=conch_source_magnification,
            evidence_engine=EvidenceEngine(
                knowledge_base=knowledge_base,
                policy=runtime_config.get("evidence_engine", {}),
                decision_policy={key: (str((REPO_ROOT / value).resolve())
                    if key in ('prior_calibration_artifact', 'confidence_calibration_artifact') and value else value)
                    for key, value in runtime_config.get('diagnostic_decision', {}).items()},
            ),
        ).run(
            case_id=args.case_id,
            case_context={k:getattr(args,k) for k in ('specimen_site','downstream_task','observation_metadata_source') if getattr(args,k) is not None},
            five_x_manifest_path=five_x_manifest,
            dsmil_manifest_path=(Path(args.dsmil_manifest) if args.dsmil_manifest else None),
            dsmil_features_path=(Path(args.dsmil_features) if args.dsmil_features else None),
            dsmil_feature_magnification=args.dsmil_feature_magnification,
            initial_evidence=initial_evidence,
            slide_dimensions=dimensions,
            output_dir=Path(args.output_dir).resolve(),
            dsmil_prediction_jsonl_path=configured_path(
                dsmil_config,
                "prediction_jsonl",
                args.dsmil_predictions_jsonl,
            ),
            uni_cache_dir=configured_path(
                dsmil_config,
                "uni_feature_cache",
                args.uni_feature_cache,
            ),
            dsmil_checkpoint_path=configured_path(
                dsmil_config,
                "checkpoint",
                args.dsmil_checkpoint,
            ),
            dsmil_plugin_path=configured_path(
                dsmil_config,
                "plugin",
                args.dsmil_plugin,
            ),
        )
    finally:
        close = getattr(cropper, "close", None)
        if callable(close):
            close()
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
