import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Tuple

import requests
from PIL import Image
from adenoma_agent.utils import env_with_cuda_visible_devices, run_command

from adenoma_agent.agentflow.contracts.domain import DictMixin, EvidenceRecord, ReviewerAction, ReviewerFinding, ReviewerObservation, ReviewerTaskRequest


class ReviewerContractError(ValueError):
    pass


class ModelUnavailableError(RuntimeError):
    pass


def validate_image_content(roi):
    try:
        path = Path(roi.image_path or '')
        if not path.is_file() or not roi.image_sha256 or not roi.pixel_dimensions:
            raise ReviewerContractError('Actual image, content hash and dimensions are required')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with Image.open(path) as image:
            image.load()
            dimensions = image.size
        if digest != roi.image_sha256 or tuple(dimensions) != tuple(roi.pixel_dimensions):
            raise ReviewerContractError('Actual image hash or dimensions mismatch')
    except (OSError, ValueError) as exc:
        raise ReviewerContractError('Invalid actual image: ' + str(exc)) from exc


REVIEWER_SYSTEM_PROMPT = (
    "You are the Stage 4 pathology morphology observer. Return exactly one JSON object matching the "
    "user-supplied ReviewerObservationV1 template. Do not output <think>, Markdown, prose, diagnosis "
    "names, rankings, or next actions. Report only image-grounded morphology, evaluability, limitations, "
    "and the requested feature findings."
)


def _extract_json_payload(text):
    value = str(text or "").strip()
    if not value:
        raise ReviewerContractError("Reviewer backend returned an empty response")
    try:
        payload = json.loads(value)
    except (ValueError, TypeError) as exc:
        raise ReviewerContractError("Reviewer response must be one unwrapped JSON object") from exc
    if not isinstance(payload, Mapping):
        raise ReviewerContractError("Reviewer response JSON must be an object")
    return dict(payload)


def _reviewer_observation_from_payload(payload, request, model_version="", prompt_version=""):
    def findings(section):
        output = []
        for row in payload.get(section, ()):
            if not isinstance(row, Mapping):
                raise ReviewerContractError("{0} entries must be JSON objects".format(section))
            output.append(
                ReviewerFinding(
                    feature_id=row["feature_id"],
                    status=row["status"],
                    status_confidence=row["status_confidence"],
                    feature_evaluability=row["feature_evaluability"],
                    scope=row["scope"],
                    evidence_text=row["evidence_text"],
                    limitations=tuple(row.get("limitations", ())),
                    quantitation=row.get("quantitation"),
                )
            )
        return tuple(output)

    try:
        return ReviewerObservation(
            schema_version=payload["schema_version"],
            observation_id=payload["observation_id"],
            request_id=payload["request_id"],
            reviewer=payload["reviewer"],
            task_profile=payload["task_profile"],
            primary_roi_id=payload["primary_roi_id"],
            primary_magnification=payload["primary_magnification"],
            target_features=tuple(payload["target_features"]),
            quality=dict(payload["quality"]),
            findings=findings("findings"),
            incidental_findings=findings("incidental_findings"),
            overall_evidence_strength=dict(payload["overall_evidence_strength"]),
            limitations=tuple(payload.get("limitations", ())),
            does_not_decide_final_diagnosis=payload["does_not_decide_final_diagnosis"],
            model_version=str(model_version or payload.get("model_version", "")),
            prompt_version=str(prompt_version or payload.get("prompt_version", request.prompt_version)),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ReviewerContractError("Invalid ReviewerObservation payload: {0}".format(exc)) from exc


def validate_repair_preserves_semantics(original, repaired):
    """Reject schema repair that invents or changes morphology findings."""

    def finding_rows(value):
        if isinstance(value, ReviewerObservation):
            payload = value.to_dict()
        elif isinstance(value, Mapping):
            payload = value
        else:
            raise ReviewerContractError("Schema repair inputs must be observation-like")
        rows = []
        for section in ("findings", "incidental_findings"):
            for finding in payload.get(section, ()):
                if isinstance(finding, ReviewerFinding):
                    finding = finding.to_dict()
                rows.append(json.dumps(finding, ensure_ascii=False, sort_keys=True))
        return sorted(rows)

    if finding_rows(original) != finding_rows(repaired):
        raise ReviewerContractError(
            "Schema repair may not add, remove, or alter morphology findings"
        )


@dataclass(frozen=True)
class ReviewerProfile(DictMixin):
    reviewer_id: str
    task_profile: str
    allowed_scales: Tuple[float, ...]
    target_feature_allowlist: Tuple[str, ...]
    incidental_feature_allowlist: Tuple[str, ...]
    context_policies: Tuple[Mapping[str, Any], ...]
    prompt_id: str = "reviewer"
    prompt_version: str = "reviewer_v1"
    supports_dynamic_observation: bool = False
    requires_actual_image: bool = True
    observation_mode: str = "registered_feature"

    @property
    def allowed_context_roles(self):
        return tuple(policy.get("view_role", "") for policy in self.context_policies)


MORPHOLOGY_ALIASES = frozenset(("MorphologyReviewer", "SerratedArchitectureReviewer", "TSAReviewer",
    "ConventionalArchitectureReviewer", "DysplasiaReviewer", "InflammatoryReactiveReviewer"))


class ReviewerRegistry(object):
    BLOCKED_MODEL_INPUT_KEYS = {
        "hypothesis",
        "hypotheses",
        "hypothesis_ranking",
        "top_hypothesis",
        "ranked_hypotheses",
        "candidate_final_label",
        "final_diagnosis",
        "final_label",
        "final_label_mapping",
        "expected_answer",
        "expected_effect",
        "branch_context",
        "branch_preference",
        "action_score",
        "diagnostic_preference",
        "guideline_recommendation",
    }
    FORBIDDEN_DIAGNOSIS_TOKENS = (
        "SSLD",
        "TSAD",
        "TAD",
        "TVAD",
        "Sessile serrated lesion",
        "Hyperplastic polyp",
        "Traditional serrated adenoma",
        "Unclassified serrated adenoma",
        "Tubular adenoma",
        "Tubulovillous adenoma",
        "Inflammatory/reactive polyp",
    )

    def __init__(self, version, profiles, retry_policy=None):
        self.version = str(version)
        profiles = list(profiles)
        if not any(p.reviewer_id == "MorphologyReviewer" for p in profiles):
            profiles.append(ReviewerProfile(
                "MorphologyReviewer", "free_morphology_observation", (2.5, 5.0, 10.0, 20.0), (), (),
                tuple({"view_role": role, "allowed_magnifications": [2.5, 5, 10, 20], "max_count": 1}
                      for role in ("parent_architecture", "adjacent_mucosa", "quality_context", "overview", "parent", "peer")),
                prompt_id="morphology_reviewer", prompt_version="morphology_reviewer_v1",
                supports_dynamic_observation=True, observation_mode="dynamic_morphology"))
        self.profiles = tuple(profiles)
        self.retry_policy = dict(
            retry_policy
            or {
                "transport_or_model_retries": 1,
                "schema_repair_attempts": 1,
                "max_conflict_resolution_rounds": 2,
                "retry_same_roi_when_not_evaluable": False,
            }
        )
        self._by_key = {(item.reviewer_id, item.task_profile): item for item in profiles}
        if len(self._by_key) != len(self.profiles):
            raise ValueError("Reviewer registry profile keys must be unique")

    def profile(self, reviewer_id, task_profile):
        try:
            return self._by_key[(reviewer_id, task_profile)]
        except KeyError:
            if task_profile == "free_morphology_observation" and reviewer_id in MORPHOLOGY_ALIASES:
                return self._by_key[("MorphologyReviewer", task_profile)]
            raise ReviewerContractError(
                "Unknown reviewer/task profile: {0}/{1}".format(reviewer_id, task_profile)
            )

    def validate_action(self, action, roi):
        profile = self.profile(action.reviewer_id, action.task_profile)
        if not action.target_features or len(action.target_features) != len(set(action.target_features)):
            raise ReviewerContractError("Action target features must be non-empty and unique")
        if float(action.scale) not in profile.allowed_scales:
            raise ReviewerContractError("Action scale is incompatible with reviewer profile")
        if action.roi_id != roi.roi_id or float(action.scale) != float(roi.scale):
            raise ReviewerContractError("Action ROI provenance does not match selected candidate")
        if roi.allowed_reviewers and not any(item == action.reviewer_id or (action.reviewer_id == "MorphologyReviewer" and item in MORPHOLOGY_ALIASES) for item in roi.allowed_reviewers):
            raise ReviewerContractError("ROI does not allow selected reviewer")
        unknown = (set(action.target_features) - set(profile.target_feature_allowlist)
                   if action.task_profile != "free_morphology_observation" else set())
        if unknown:
            raise ReviewerContractError("Target features are not in reviewer allowlist: {0}".format(sorted(unknown)))

    def validate_request(self, request):
        profile = self.profile(request.reviewer_id, request.task_profile)
        if request.schema_version != "reviewer_task_request_v1":
            raise ReviewerContractError("Reviewer request schema_version mismatch")
        if request.registry_version != self.version:
            raise ReviewerContractError("Reviewer registry version mismatch")
        if request.prompt_id != profile.prompt_id or request.prompt_version != profile.prompt_version:
            raise ReviewerContractError("Reviewer prompt provenance does not match registry profile")
        if float(request.primary_roi.scale) not in profile.allowed_scales:
            raise ReviewerContractError("Primary ROI scale is incompatible with task profile")
        unknown = (set(request.target_features) - set(profile.target_feature_allowlist)
                   if request.task_profile != "free_morphology_observation" else set())
        if unknown:
            raise ReviewerContractError("Request contains disallowed target features")
        if not request.target_features or len(request.target_features) != len(set(request.target_features)):
            raise ReviewerContractError("Request target features must be non-empty and unique")
        blocked = self._find_blocked_keys(request.model_input)
        if blocked:
            raise ReviewerContractError("model_input leaks planner state: {0}".format(sorted(blocked)))
        allowed_model_input_keys = {
            "task_profile",
            "target_features",
            "primary_roi",
            "context_views",
            "feature_disagreements",
            "observation_mode",
            "clue_id",
            "observation_goal",
            "morphological_definition", "task_requirements",
        }
        unknown_model_input_keys = set(request.model_input) - allowed_model_input_keys
        if unknown_model_input_keys:
            raise ReviewerContractError(
                "model_input contains fields outside the public contract: {0}".format(
                    sorted(unknown_model_input_keys)
                )
            )
        if request.task_profile == "free_morphology_observation":
            if not profile.supports_dynamic_observation:
                raise ReviewerContractError("Reviewer does not support dynamic morphology observation")
            if profile.requires_actual_image:
                validate_image_content(request.primary_roi)
                for role, roi in request.context_views:
                    validate_image_content(roi)
            required = ("observation_mode", "clue_id", "observation_goal", "morphological_definition")
            if any(not str(request.model_input.get(key) or "").strip() for key in required):
                raise ReviewerContractError("Dynamic request requires observation mode, clue, goal and definition")
            if request.model_input.get("observation_mode") != "dynamic_morphology":
                raise ReviewerContractError("Dynamic request observation_mode mismatch")
            for key in ("observation_goal", "morphological_definition"):
                value = str(request.model_input[key])
                if any(token.casefold() in value.casefold() for token in self.FORBIDDEN_DIAGNOSIS_TOKENS):
                    raise ReviewerContractError("Dynamic request contains a diagnosis label")
        requirements = request.model_input.get('task_requirements')
        if request.reviewer_id == 'MorphologyReviewer':
            if not requirements or not requirements.get('requested_scales') or not requirements.get('anatomical_context'):
                raise ReviewerContractError('Unified observation requires source-bound Stage 2 requirements')
            if tuple(requirements.get('source_target_features', ())) != tuple(request.target_features):
                raise ReviewerContractError('Targets do not match source-bound Stage 2 task')
            validate_image_content(request.primary_roi)
            for role, roi in request.context_views:
                validate_image_content(roi)
            from adenoma_agent.agentflow.contracts.magnification import single_primary_magnification
            if float(request.primary_roi.scale) != single_primary_magnification(requirements['requested_scales']):
                raise ReviewerContractError('Actual scale does not satisfy Stage 2 requirements')
            for requirement in requirements.get('context_requirements', ()):
                if not any(role == requirement['view_role'] and float(roi.scale) in requirement['allowed_magnifications']
                           for role, roi in request.context_views):
                    raise ReviewerContractError('Unsatisfied context requirement')
        primary = request.model_input.get("primary_roi", {})
        required = (
            "roi_id",
            "image_id",
            "image_ref",
            "image_sha256",
            "level0_bbox",
            "magnification",
            "pixel_dimensions",
        )
        if any(key not in primary for key in required):
            raise ReviewerContractError("model_input primary_roi lacks required provenance")
        if request.task_profile == "free_morphology_observation" and profile.requires_actual_image and str(primary.get("image_ref", "")).startswith("roi://"):
            raise ReviewerContractError("Reviewer requires a materialized image path")
        if request.model_input.get("task_profile") != request.task_profile:
            raise ReviewerContractError("model_input task_profile does not match orchestration metadata")
        if tuple(request.model_input.get("target_features", [])) != tuple(request.target_features):
            raise ReviewerContractError("model_input target_features do not match orchestration metadata")
        if primary.get("roi_id") != request.primary_roi.roi_id:
            raise ReviewerContractError("model_input primary ROI id mismatch")
        if tuple(primary.get("level0_bbox", [])) != tuple(request.primary_roi.level0_bbox):
            raise ReviewerContractError("model_input primary ROI bbox mismatch")
        if float(primary.get("magnification")) != float(request.primary_roi.scale):
            raise ReviewerContractError("model_input primary ROI scale mismatch")
        digest = str(primary.get("image_sha256", ""))
        if len(digest) != 64 or any(character not in "0123456789abcdefABCDEF" for character in digest):
            raise ReviewerContractError("model_input primary ROI image_sha256 is invalid")
        if request.reviewer_id == 'MorphologyReviewer' and (
                digest != request.primary_roi.image_sha256
                or tuple(primary.get('pixel_dimensions', ())) != tuple(request.primary_roi.pixel_dimensions)):
            raise ReviewerContractError('Primary image content provenance mismatch')
        dimensions = primary.get("pixel_dimensions", [])
        if len(dimensions) != 2 or any(int(value) <= 0 for value in dimensions):
            raise ReviewerContractError("model_input primary ROI pixel_dimensions are invalid")
        contexts = request.model_input.get("context_views", [])
        if len(contexts) > 3:
            raise ReviewerContractError("At most three context views are allowed")
        policies = {policy.get("view_role"): policy for policy in profile.context_policies}
        role_counts = {}
        if len(contexts) != len(request.context_views):
            raise ReviewerContractError("Context view orchestration provenance mismatch")
        for context_index, context in enumerate(contexts):
            role = context.get("view_role")
            policy = policies.get(role)
            if policy is None:
                raise ReviewerContractError("Context role is incompatible with task profile")
            role_counts[role] = role_counts.get(role, 0) + 1
            if role_counts[role] > int(policy.get("max_count", 0)):
                raise ReviewerContractError("Context role exceeds registry max_count")
            context_roi = context.get("roi", {})
            if float(context_roi.get("magnification", -1)) not in tuple(
                float(value) for value in policy.get("allowed_magnifications", ())
            ):
                raise ReviewerContractError("Context scale is incompatible with task profile")
            for key in required:
                if key not in context_roi:
                    raise ReviewerContractError("Context ROI lacks required provenance")
            context_digest = str(context_roi.get("image_sha256", ""))
            if len(context_digest) != 64 or any(
                character not in "0123456789abcdefABCDEF" for character in context_digest
            ):
                raise ReviewerContractError("Context ROI image_sha256 is invalid")
            context_dimensions = context_roi.get("pixel_dimensions", [])
            if len(context_dimensions) != 2 or any(int(value) <= 0 for value in context_dimensions):
                raise ReviewerContractError("Context ROI pixel_dimensions are invalid")
            internal_role, internal_roi = request.context_views[context_index]
            if role != internal_role or context_roi.get("roi_id") != internal_roi.roi_id:
                raise ReviewerContractError("Context ROI identity or role provenance mismatch")
            if tuple(context_roi.get("level0_bbox", ())) != tuple(internal_roi.level0_bbox):
                raise ReviewerContractError("Context ROI bbox provenance mismatch")
            if float(context_roi.get("magnification")) != float(internal_roi.scale):
                raise ReviewerContractError("Context ROI magnification provenance mismatch")
            expected_hash = internal_roi.image_sha256
            if expected_hash and context_roi.get("image_sha256") != expected_hash:
                raise ReviewerContractError("Context ROI image hash provenance mismatch")
        disagreements = request.model_input.get("feature_disagreements")
        if disagreements is not None:
            if not isinstance(disagreements, list) or not disagreements:
                raise ReviewerContractError("feature_disagreements must be a non-empty list")
            requested = set(request.target_features)
            for disagreement in disagreements:
                if disagreement.get("feature_id") not in requested:
                    raise ReviewerContractError("Disagreement feature must be a requested target")

    def validate_observation(self, request, observation):
        self.validate_request(request)
        if observation.schema_version == "reviewer_observation_v2":
            from .narrative import validate_observation
            validate_observation(request, observation)
            return
        profile = self.profile(request.reviewer_id, request.task_profile)
        if observation.schema_version != "reviewer_observation_v1":
            raise ReviewerContractError("Reviewer observation schema_version mismatch")
        if not observation.observation_id:
            raise ReviewerContractError("Reviewer observation_id is required")
        if observation.request_id != request.request_id:
            raise ReviewerContractError("Observation request_id mismatch")
        if observation.reviewer_id != request.reviewer_id or observation.task_profile != request.task_profile:
            raise ReviewerContractError("Observation reviewer/profile mismatch")
        if observation.primary_roi_id != request.primary_roi.roi_id:
            raise ReviewerContractError("Observation primary ROI mismatch")
        if float(observation.primary_magnification) != float(request.primary_roi.scale):
            raise ReviewerContractError("Observation primary magnification mismatch")
        if tuple(observation.target_features) != tuple(request.target_features):
            raise ReviewerContractError("Observation target_features mismatch")
        observed = [finding.feature_id for finding in observation.findings]
        if sorted(observed) != sorted(request.target_features) or len(observed) != len(set(observed)):
            raise ReviewerContractError("Every requested feature must be returned exactly once")
        incidental_ids = [finding.feature_id for finding in observation.incidental_findings]
        if len(incidental_ids) != len(set(incidental_ids)):
            raise ReviewerContractError("Incidental findings must not contain duplicate features")
        incidental = set(incidental_ids)
        if request.task_profile != "free_morphology_observation" and not incidental.issubset(set(profile.incidental_feature_allowlist)):
            raise ReviewerContractError("Observation contains disallowed incidental findings")
        if incidental.intersection(set(observed)):
            raise ReviewerContractError("Target and incidental findings must not overlap")
        quality = observation.quality
        expected_quality_keys = {
            "overall_evaluability",
            "status_confidence",
            "adequate_for_requested_features",
            "limitations",
        }
        if set(quality) != expected_quality_keys:
            raise ReviewerContractError("Observation quality block has unknown or missing fields")
        for key in (
            "overall_evaluability",
            "status_confidence",
            "adequate_for_requested_features",
            "limitations",
        ):
            if key not in quality:
                raise ReviewerContractError("Observation quality block is missing {0}".format(key))
        confidence = float(quality.get("status_confidence", -1.0))
        if confidence < 0.0 or confidence > 1.0:
            raise ReviewerContractError("quality.status_confidence must be in [0, 1]")
        if quality.get("overall_evaluability") not in ("adequate", "limited", "not_evaluable"):
            raise ReviewerContractError("quality.overall_evaluability is invalid")
        if not isinstance(quality.get("adequate_for_requested_features"), bool):
            raise ReviewerContractError("quality.adequate_for_requested_features must be boolean")
        if not observation.model_version or not observation.prompt_version:
            raise ReviewerContractError("Reviewer observation requires model and prompt versions")
        if observation.prompt_version != profile.prompt_version:
            raise ReviewerContractError("Observation prompt_version does not match registry profile")
        texts = [*observation.limitations, *quality.get('limitations', ())]
        for finding in tuple(observation.findings) + tuple(observation.incidental_findings):
            texts.extend((finding.evidence_text, *finding.limitations))
        texts.extend(str(value) for value in observation.overall_evidence_strength.values())
        for finding in tuple(observation.findings) + tuple(observation.incidental_findings):
            if finding.quantitation:
                texts.append(json.dumps(finding.quantitation, ensure_ascii=False))
        if request.task_profile == 'dysplasia_presence_screening':
            if observation.incidental_findings:
                raise ReviewerContractError('Presence protocol permits only one target finding')
            if any(f.quantitation and re.search(r'grade|extent', json.dumps(f.quantitation), re.I)
                   for f in observation.findings):
                raise ReviewerContractError('Presence protocol cannot quantify grade or extent')
            if any(re.search(r'\b(?:low|high)[ -]grade\b|高级别|低级别', str(value), re.I) for value in texts):
                raise ReviewerContractError('Presence protocol does not assess grade')
        diagnosis_pattern = re.compile(
            r"\b(?:ssld|tsad|tad|tvad|ssl|hp|tsa|adenocarcinoma|carcinoma|adenoma|"
            r"hyperplastic\s+polyp|sessile\s+serrated\s+lesion|inflammatory[/ ]reactive\s+polyp|"
            r"(?:final\s+)?diagnosis\s*(?:is|:)|diagnostic\s+of|consistent\s+with\s+(?:a\s+)?(?:malignancy|cancer))\b",
            re.IGNORECASE,
        )
        if any(diagnosis_pattern.search(str(value)) or re.search(r'癌|腺瘤|增生性息肉|无蒂锯齿状病变|最终诊断', str(value))
               for value in texts):
            raise ReviewerContractError('Reviewer output contains a diagnosis conclusion or label')

    def _find_blocked_keys(self, value):
        found = set()
        if isinstance(value, Mapping):
            for key, child in value.items():
                if str(key) in self.BLOCKED_MODEL_INPUT_KEYS:
                    found.add(str(key))
                found.update(self._find_blocked_keys(child))
        elif isinstance(value, (list, tuple)):
            for child in value:
                found.update(self._find_blocked_keys(child))
        return found

    @classmethod
    def from_dict(cls, payload):
        profiles = []
        if payload.get("profiles"):
            for item in payload.get("profiles", []):
                profiles.append(
                    ReviewerProfile(
                        reviewer_id=item["reviewer_id"],
                        task_profile=item["task_profile"],
                        allowed_scales=tuple(float(value) for value in item.get("allowed_scales", [])),
                        target_feature_allowlist=tuple(item.get("target_feature_allowlist", [])),
                        incidental_feature_allowlist=tuple(item.get("incidental_feature_allowlist", [])),
                        context_policies=tuple(
                            {
                                "view_role": role,
                                "allowed_magnifications": [2.5, 5.0, 10.0, 20.0],
                                "max_count": 1,
                            }
                            for role in item.get("allowed_context_roles", [])
                        ),
                        supports_dynamic_observation=bool(item.get("supports_dynamic_observation", False)),
                        requires_actual_image=bool(item.get("requires_actual_image", True)),
                        observation_mode=str(item.get("observation_mode", "registered_feature")),
                    )
                )
            version = payload.get("version", "reviewer_registry_v1")
        else:
            for reviewer in payload.get("reviewers", []):
                reviewer_id = reviewer["reviewer"]
                for item in reviewer.get("task_profiles", []):
                    profiles.append(
                        ReviewerProfile(
                            reviewer_id=reviewer_id,
                            task_profile=item["task_profile"],
                            allowed_scales=tuple(
                                float(value) for value in item.get("allowed_primary_magnifications", [])
                            ),
                            target_feature_allowlist=tuple(item.get("target_feature_allowlist", [])),
                            incidental_feature_allowlist=tuple(item.get("incidental_feature_allowlist", [])),
                            context_policies=tuple(
                                dict(policy) for policy in item.get("allowed_context_views", [])
                            ),
                            prompt_id=reviewer.get("prompt_id", "reviewer"),
                            prompt_version=reviewer.get("prompt_version", "reviewer_v1"),
                            supports_dynamic_observation=bool(reviewer.get("supports_dynamic_observation", False)),
                            requires_actual_image=bool(reviewer.get("requires_actual_image", True)),
                            observation_mode=str(reviewer.get("observation_mode", "registered_feature")),
                        )
                    )
            version = payload.get("registry_version", "reviewer_registry_v1")
        return cls(version, profiles, retry_policy=payload.get("retry_policy"))

    @classmethod
    def from_json(cls, path):
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


def _default_registry_path():
    return Path(__file__).resolve().parents[6] / "configs" / "agentflow" / "reviewer_registry_v1.json"


def default_reviewer_registry(path=None):
    candidate = Path(path) if path else _default_registry_path()
    if candidate.exists():
        return ReviewerRegistry.from_json(candidate)
    return ReviewerRegistry.from_dict(_DEFAULT_REGISTRY)


def build_reviewer_request(
    snapshot_id,
    plan_id,
    action,
    question,
    roi,
    registry,
    context_views=(),
    feature_disagreements=(),
    *,
    task_id=None,
    pipeline_id="MORPHOLOGY",
    assessment_id=None,
    observation_mode=None,
    clue_id=None,
    observation_goal=None,
    morphological_definition=None,
    task_requirements=None,
):
    registry.validate_action(action, roi)
    profile = registry.profile(action.reviewer_id, action.task_profile)

    def roi_image(item):
        image_ref = item.image_path or "roi://{0}".format(item.roi_id)
        payload = {
            "roi_id": item.roi_id,
            "image_id": str(item.metadata.get("image_id", "IMG_{0}".format(item.roi_id))),
            "image_ref": image_ref,
            "image_sha256": item.image_sha256 or hashlib.sha256(image_ref.encode("utf-8")).hexdigest(),
            "level0_bbox": list(item.level0_bbox),
            "magnification": item.scale,
            "pixel_dimensions": list(item.pixel_dimensions or (512, 512)),
        }
        parent_roi_id = item.metadata.get("parent_roi_id") or item.metadata.get("parent_10x_roi_id")
        if parent_roi_id:
            payload["parent_roi_id"] = str(parent_roi_id)
        if item.mpp is not None:
            payload["mpp"] = float(item.mpp)
        return payload

    normalized_contexts = []
    for context in context_views:
        if not isinstance(context, (tuple, list)) or len(context) != 2:
            raise ReviewerContractError(
                "Context views must be explicit (view_role, ROICandidate) pairs"
            )
        role, item = context
        normalized_contexts.append((str(role), item))

    model_input = {
        "task_profile": action.task_profile,
        "target_features": list(action.target_features),
        "primary_roi": roi_image(roi),
        "context_views": [
            {"view_role": role, "roi": roi_image(item)}
            for role, item in normalized_contexts
        ],
    }
    if action.task_profile == "free_morphology_observation":
        model_input.update({
            "observation_mode": "dynamic_morphology",
            "clue_id": str(clue_id or action.action_id),
            "observation_goal": str(observation_goal or action.goal or "Describe the requested morphology"),
            "morphological_definition": str(morphological_definition or ""),
        })
    if task_requirements is not None:
        model_input['task_requirements'] = dict(task_requirements)
    if feature_disagreements:
        model_input["feature_disagreements"] = [
            dict(item) for item in feature_disagreements
        ]
    request = ReviewerTaskRequest(
        schema_version="reviewer_task_request_v1",
        request_id="REQ_{0}".format(action.action_id),
        action_id=action.action_id,
        plan_id=plan_id,
        question_id=action.question_id,
        snapshot_id=snapshot_id,
        reviewer=action.reviewer_id,
        model_input=model_input,
        primary_roi=roi,
        context_views=tuple(normalized_contexts),
        registry_version=registry.version,
        prompt_id=profile.prompt_id,
        prompt_version=profile.prompt_version,
        pipeline_id=pipeline_id,
        assessment_id=assessment_id,
        task_id=task_id,
    )
    registry.validate_request(request)
    return request






def _ledger_provenance(
    case_id,
    request,
    registry,
    model_id,
    model_version,
    prompt_id,
    prompt_version,
    recorded_at=None,
):
    primary = request.model_input["primary_roi"]
    provenance = {
        "case_id": case_id,
        "request_id": request.request_id,
        "action_id": request.action_id,
        "snapshot_id": request.snapshot_id,
        "planner_action_id": request.action_id,
        "reviewer": request.reviewer,
        "model_id": str(model_id or "unconfigured_reviewer_backend"),
        "model_version": str(model_version or "unavailable"),
        "prompt_id": str(prompt_id or "reviewer"),
        "prompt_version": str(prompt_version or "unavailable"),
        "registry_version": registry.version,
        "roi_id": primary["roi_id"],
        "image_ref": primary["image_ref"],
        "image_sha256": primary["image_sha256"],
        "level0_bbox": list(primary["level0_bbox"]),
        "magnification": primary["magnification"],
        "source_models": ["{0}@{1}".format(model_id or "unconfigured", model_version or "unavailable")],
        "recorded_at": recorded_at or datetime.now(timezone.utc).isoformat(),
        "pipeline_id": request.pipeline_id,
        "assessment_id": request.assessment_id,
        "task_id": request.task_id,
    }
    if primary.get("mpp") is not None:
        provenance["mpp"] = primary["mpp"]
    return provenance


def reviewer_ledger_evidence_record(
    case_id,
    request,
    observation,
    registry,
    model_id,
    model_version,
    prompt_id,
    prompt_version,
    recorded_at=None,
):
    return {
        "schema_version": ("reviewer_ledger_record_v2" if observation.schema_version == "reviewer_observation_v2" else "reviewer_ledger_record_v1"),
        "record_id": "RLR_{0}".format(observation.observation_id),
        "record_type": "evidence",
        "request_id": request.request_id,
        "action_id": request.action_id,
        "plan_id": request.plan_id,
        "question_id": request.question_id,
        "snapshot_id": request.snapshot_id,
        "reviewer": request.reviewer,
        "task_profile": request.task_profile,
        "provenance": _ledger_provenance(
            case_id,
            request,
            registry,
            model_id,
            model_version,
            prompt_id,
            prompt_version,
            recorded_at=recorded_at,
        ),
        "observation": observation.to_dict(),
        "reasoning_use": {"status": "pending"},
    }


def reviewer_ledger_failure_record(
    case_id,
    request,
    registry,
    error,
    stage,
    attempt_count,
    repair_attempted,
    model_id,
    model_version,
    prompt_id,
    prompt_version,
    recorded_at=None,
):
    return {
        "schema_version": "reviewer_ledger_record_v1",
        "record_id": "RLR_FAIL_{0}".format(request.request_id),
        "record_type": "invocation_failure",
        "request_id": request.request_id,
        "action_id": request.action_id,
        "plan_id": request.plan_id,
        "question_id": request.question_id,
        "snapshot_id": request.snapshot_id,
        "reviewer": request.reviewer,
        "task_profile": request.task_profile,
        "provenance": _ledger_provenance(
            case_id,
            request,
            registry,
            model_id,
            model_version,
            prompt_id,
            prompt_version,
            recorded_at=recorded_at,
        ),
        "failure": {
            "stage": stage,
            "error_code": error.__class__.__name__,
            "message": str(error) or error.__class__.__name__,
            "retryable": False,
            "attempt_count": int(attempt_count),
            "repair_attempted": bool(repair_attempted),
        },
    }


class HttpReviewerBackend(object):
    """Adapter for the existing generic Qwen/PathReasoner HTTP service.

    Only the formal diagnosis-free Reviewer ``model_input`` is exposed to the
    model.  Contract validation remains owned by the Registry and Orchestrator.
    """

    synthetic_stub = False

    def __init__(
        self,
        endpoint,
        timeout_seconds=120,
        max_new_tokens=1200,
        model_id="shared_reviewer_http",
        model_version="unreported",
        prompt_version=None,
        session=None,
    ):
        self.endpoint = str(endpoint).strip()
        if not self.endpoint:
            raise ValueError("Reviewer HTTP endpoint is required")
        self.timeout_seconds = float(timeout_seconds)
        self.max_new_tokens = int(max_new_tokens)
        self.model_id = str(model_id)
        self.model_version = str(model_version)
        self.prompt_version = prompt_version
        self.session = session or requests.Session()
        self.requests = []
        self._repair_used = set()

    def invoke(self, request):
        return self.invoke_recorded(request)

    def invoke_recorded(self, request, artifact_dir=None):
        self.requests.append(request)
        raw_text, response_metadata = self._call(
            request,
            self._prompt(request), artifact_dir=artifact_dir,
        )
        model_version = str(response_metadata.get("model_id") or self.model_version)
        self.model_version = model_version
        try:
            payload = _extract_json_payload(raw_text)
            return _reviewer_observation_from_payload(
                payload,
                request,
                model_version=model_version,
                prompt_version=self.prompt_version or request.prompt_version,
            )
        except ReviewerContractError as exc:
            return self._repair_text_once(request, raw_text, exc, model_version, artifact_dir / "repair" if artifact_dir else None)

    def invoke_unmodified(self, request, artifact_dir=None):
        """Mandatory assessment path: save raw text, strict parse, no repair."""
        self.requests.append(request)
        raw_text, metadata = self._call(request, self._prompt(request), artifact_dir=artifact_dir)

        def unique_object(pairs):
            value = {}
            for key, item in pairs:
                if key in value:
                    raise ValueError("Duplicate JSON key: {0}".format(key))
                value[key] = item
            return value

        def invalid_constant(value):
            raise ValueError("Invalid JSON constant: {0}".format(value))

        # ReviewerObservationV1 is deliberately strict: wrappers and prose are
        # contract failures, even when a JSON object can be extracted from them.
        strict_text = str(raw_text or "").strip()
        payload = json.loads(strict_text, object_pairs_hook=unique_object, parse_constant=invalid_constant)
        required = {
            "schema_version", "observation_id", "request_id", "reviewer", "task_profile",
            "primary_roi_id", "primary_magnification", "target_features", "quality",
            "findings", "incidental_findings", "overall_evidence_strength", "limitations",
            "does_not_decide_final_diagnosis",
        }
        if not isinstance(payload, Mapping) or set(payload) != required:
            raise ReviewerContractError("Unmodified observation has unknown or missing fields")
        return _reviewer_observation_from_payload(
            payload, request, model_version=str(metadata.get("model_id") or self.model_version),
            prompt_version=self.prompt_version or request.prompt_version,
        )

    def repair(self, request, candidate_observation, error):
        return self.repair_recorded(request, candidate_observation, error)

    def repair_recorded(self, request, candidate_observation, error, artifact_dir=None):
        if request.request_id in self._repair_used:
            raise ReviewerContractError("Reviewer JSON repair limit exhausted")
        original = candidate_observation.to_dict()
        repaired = self._repair_text_once(
            request,
            json.dumps(original, ensure_ascii=False, sort_keys=True),
            error,
            candidate_observation.model_version or self.model_version,
            artifact_dir=artifact_dir,
        )
        validate_repair_preserves_semantics(candidate_observation, repaired)
        return repaired

    def _repair_text_once(self, request, raw_text, error, model_version, artifact_dir=None):
        if request.request_id in self._repair_used:
            raise ReviewerContractError(
                "Reviewer output remained invalid after one constrained repair: {0}".format(error)
            )
        self._repair_used.add(request.request_id)
        prompt = (
            "Repair the JSON envelope below so it conforms to ReviewerObservationV1. "
            "Do not add, remove, reinterpret, or change any morphology finding, feature status, "
            "confidence, ROI identity, reviewer, task profile, or target feature. Return one JSON "
            "object only.\n\nFORMAL REQUEST:\n{0}\n\nVALIDATION ERROR:\n{1}\n\n"
            "ORIGINAL OUTPUT:\n{2}"
        ).format(
            json.dumps(request.to_dict(), ensure_ascii=False, sort_keys=True),
            str(error),
            raw_text,
        )
        if artifact_dir:
            artifact_dir.mkdir(parents=True, exist_ok=False)
        repaired_text, metadata = self._call(request, prompt, artifact_dir=artifact_dir)
        payload = _extract_json_payload(repaired_text)
        return _reviewer_observation_from_payload(
            payload,
            request,
            model_version=str(metadata.get("model_id") or model_version),
            prompt_version=self.prompt_version or request.prompt_version,
        )

    def _call(self, request, prompt, artifact_dir=None):
        image_paths = []
        primary = request.model_input.get("primary_roi", {})
        primary_ref = str(primary.get("image_ref", ""))
        if primary_ref and not primary_ref.startswith("roi://"):
            image_paths.append(primary_ref)
        for context in request.model_input.get("context_views", ()):  # formal neutral contexts
            image_ref = str(context.get("roi", {}).get("image_ref", ""))
            if image_ref and not image_ref.startswith("roi://") and image_ref not in image_paths:
                image_paths.append(image_ref)
        call_payload = {
            "image_paths": image_paths, "prompt": prompt,
            "max_new_tokens": self.max_new_tokens, "stage": "reviewer",
            "system_prompt": REVIEWER_SYSTEM_PROMPT,
        }
        if artifact_dir:
            (artifact_dir / "generation_request.json").write_text(
                json.dumps(call_payload, ensure_ascii=False, indent=2), encoding="utf-8",
            )
        try:
            response = self.session.post(
                self.endpoint,
                json=call_payload,
                timeout=self.timeout_seconds,
            )
            if artifact_dir:
                (artifact_dir / "response.body").write_bytes(response.content)
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            raise ModelUnavailableError("Reviewer HTTP request failed: {0}".format(exc)) from exc
        except (TypeError, ValueError) as exc:
            raise ReviewerContractError("Reviewer HTTP response is not JSON: {0}".format(exc)) from exc
        if not isinstance(payload, Mapping) or "text" not in payload:
            raise ReviewerContractError("Reviewer HTTP response lacks text")
        if payload.get('truncated') or payload.get('finish_reason') in ('length', 'max_tokens', 'content_filter'):
            raise ReviewerContractError('Reviewer generation was incomplete')
        self.last_response_provenance = {key: payload.get(key) for key in
            ('model_id', 'adapter_path', 'adapter_source_path', 'adapter_validation')}
        self.last_response_provenance['adapter_reported'] = 'adapter_path' in payload
        if artifact_dir:
            if not isinstance(payload["text"], str):
                raise ReviewerContractError("Reviewer text must be a string")
            (artifact_dir / "model_output.txt").write_bytes(payload["text"].encode("utf-8"))
        return str(payload["text"]), dict(payload)

    @staticmethod
    def _prompt(request):
        dynamic_instruction = (
            "You are an image-grounded pathology morphology observer. Evaluate the supplied observation_goal "
            "and morphological_definition against the actual images. Describe only visible morphology; do not "
            "infer a diagnosis, ranking, expected evidence direction, or whole-slide conclusion. Keep primary "
            "and context findings separate. Return uncertain or not_evaluable when the target cannot be assessed.\n\n"
            if request.task_profile == "free_morphology_observation" else ""
        )
        presence_instruction = (
            'Evaluate only dysplasia_presence in the actual ROI. Return exactly one finding. '
            'present requires visible image-grounded supporting morphology; absent means not identified '
            'only in this evaluable reviewed region. If atypia cannot be distinguished or evidence is '
            'insufficient, use uncertain. Use not_evaluable when the image cannot be assessed. '
            'Do not treat any atypia as dysplasia. Do not return grades, high-grade focus, extra '
            'reactive differential targets, final polyp diagnoses, or whole-slide absence. Never invent negatives.\n\n'
            if request.task_profile == 'dysplasia_presence_screening' else ''
        )
        screening_instruction = (
            "This is an independent mandatory epithelial screening observation. Assess dysplastic "
            "epithelial morphology, low-grade morphology, a high-grade focus, and reactive/regenerative "
            "changes separately. No high-grade focus does not mean no dysplastic morphology. Do not "
            "infer findings from a suspected subtype. Preserve limited evaluability and local scope.\n\n"
            if request.task_profile == "mandatory_dysplasia_screening" else ""
        )
        output_contract = {
            "schema_version": "reviewer_observation_v1",
            "observation_id": "OBS_<request_id>",
            "request_id": request.request_id,
            "reviewer": request.reviewer,
            "task_profile": request.task_profile,
            "primary_roi_id": request.primary_roi.roi_id,
            "primary_magnification": request.primary_roi.scale,
            "target_features": list(request.target_features),
            "quality": {
                "overall_evaluability": "adequate|limited|not_evaluable",
                "status_confidence": "number 0..1",
                "adequate_for_requested_features": "boolean",
                "limitations": [],
            },
            "findings": [
                {
                    "feature_id": "exact requested feature id",
                    "status": "present|absent|uncertain|not_evaluable",
                    "status_confidence": "number 0..1",
                    "feature_evaluability": "adequate|limited|not_evaluable",
                    "scope": "roi_overview|roi_local",
                    "evidence_text": "short morphology-only observation",
                    "limitations": [],
                }
            ],
            "incidental_findings": [],
            "overall_evidence_strength": {
                "level": "none|weak|moderate|strong",
                "score": "number 0..1",
            },
            "limitations": [],
            "does_not_decide_final_diagnosis": True,
        }
        return dynamic_instruction + presence_instruction + screening_instruction + (
            "Act only as the named pathology Reviewer. Describe visible morphology features; do not "
            "rank hypotheses, choose a diagnosis, select another ROI, or propose a next action. Every "
            "target feature must appear exactly once in findings. Use status=uncertain or not_evaluable "
            "when evaluability is limited; use status=absent only when feature_evaluability=adequate. "
            "Never combine absent with limited or not_evaluable. Return JSON only.\n\nMODEL INPUT:\n{0}\n\n"
            "OUTPUT CONTRACT TEMPLATE:\n{1}"
        ).format(
            json.dumps(request.model_input, ensure_ascii=False, sort_keys=True),
            json.dumps(output_contract, ensure_ascii=False, sort_keys=True),
        )


class PathoReasonerR1ReviewerBackend(HttpReviewerBackend):
    """Stage 4 backend using the repository's local PathoReasoner-R1 runner.

    The runner returns raw model text.  Parsing and ReviewerObservationV1
    validation remain owned by this module, exactly as for the HTTP backend.
    """

    model_id = "WenchuanZhang/Patho-R1-3B"

    def __init__(self, python_executable, runner_script, model_id=None,
                 timeout_seconds=1800, max_new_tokens=512,
                 cuda_visible_devices=None, model_version="pathoreasoner-r1",
                 prompt_version=None, env_overrides=None, system_prompt=None, observation_mode="legacy_json_v1", text_structurer=None):
        super(PathoReasonerR1ReviewerBackend, self).__init__(
            endpoint="pathoreasoner-r1-local",
            timeout_seconds=timeout_seconds,
            max_new_tokens=max_new_tokens,
            model_id=model_id or self.model_id,
            model_version=model_version,
            prompt_version=prompt_version,
        )
        self.python_executable = str(python_executable)
        self.runner_script = str(runner_script)
        self.cuda_visible_devices = cuda_visible_devices
        self.env_overrides = dict(env_overrides or {})
        self.observation_mode = observation_mode
        if observation_mode not in ('legacy_json_v1', 'narrative_then_structure_v1', 'neutral_patch_group_chief_v1', 'independent_patch_classified_chief_v1'):
            raise ValueError('Unsupported Stage 4 observation mode')
        self.text_structurer = text_structurer
        self.observation_context=None
        self.independent_prompt_version='independent_patch_observer_v1.md'
        if observation_mode == 'independent_patch_classified_chief_v1':
            from .narrative import PROMPT_DIR
            self.system_prompt=(PROMPT_DIR/'independent_patch_observer_v1.md').read_text(encoding='utf-8')
        elif observation_mode == 'neutral_patch_group_chief_v1':
            from .narrative import PROMPT_DIR
            self.system_prompt = (PROMPT_DIR / 'neutral_patch_group_observer_v1.md').read_text(encoding='utf-8')
        elif observation_mode == 'narrative_then_structure_v1':
            from .narrative import PROMPT_DIR
            self.system_prompt = (PROMPT_DIR / 'morphology_narrative_observer_v1.md').read_text(encoding='utf-8')
        else:
            self.system_prompt = system_prompt or REVIEWER_SYSTEM_PROMPT

    @property
    def observation_policy_fingerprint(self):
        from . import narrative
        if self.observation_mode == 'independent_patch_classified_chief_v1':
            return self.independent_policy_fingerprint
        if self.observation_mode == 'neutral_patch_group_chief_v1':
            from . import neutral
            from adenoma_agent.agentflow.contracts.neutral import POLICY,GROUP_POLICY
            from ...stage5_evidence import target_assessment
            paths=[Path(__file__),Path(neutral.__file__),Path(target_assessment.__file__),Path(self.runner_script),
                Path(__file__).resolve().parents[2]/'stage3_retrieval/service.py',
                Path(__file__).resolve().parents[2]/'stage5_evidence/probability_fusion.py',
                Path(__file__).resolve().parents[3]/'contracts/neutral.py',
                Path(__file__).resolve().parents[3]/'contracts/magnification.py',
                narrative.PROMPT_DIR/'neutral_patch_group_observer_v1.md',narrative.PROMPT_DIR/'chief_target_assessment_v1.md']
            paths+=list((narrative.PROMPT_DIR.parents[2]/'docs/model/contracts/schemas').glob('*patch_group*.json'))
            paths+=list((narrative.PROMPT_DIR.parents[2]/'docs/model/contracts/schemas').glob('*neutral_description*.json'))
            paths+=list((narrative.PROMPT_DIR.parents[2]/'docs/model/contracts/schemas').glob('*chief_target_assessment*.json'))
            return neutral.fingerprint(dict(mode=self.observation_mode,policy=POLICY,group_policy=GROUP_POLICY,
                max_group_images=getattr(self,'max_group_images',10),context_verified=getattr(self,'group_context_capability_verified',False),
                model_id=self.model_id,model_version=self.model_version,max_new_tokens=self.max_new_tokens,
                assets={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}))
        client = getattr(self.text_structurer, 'backend', None)
        basis = dict(mode=self.observation_mode, validation_policy=narrative.VALIDATION_POLICY, system_prompt=self.system_prompt,
            extraction_prompt=(narrative.PROMPT_DIR/'morphology_text_structurer_v1.md').read_text(encoding='utf-8'),
            extraction_implementation_sha256=hashlib.sha256(Path(narrative.__file__).read_bytes()).hexdigest(),
            text_generation_policy=getattr(client,'generation_policy',None),model_version=self.model_version, text_model=getattr(client,'model',None), text_endpoint=getattr(client,'endpoint',None))
        return hashlib.sha256(json.dumps(basis,sort_keys=True).encode()).hexdigest()

    @property
    def independent_generation_fingerprint(self):
        from .neutral import fingerprint
        import importlib.metadata
        files=[Path(self.runner_script),Path(__file__).resolve().parents[3]/'contracts/observation_context.py']
        if Path(self.model_id).is_dir():
            files += [Path(self.model_id)/n for n in ('config.json','preprocessor_config.json','chat_template.json','tokenizer_config.json','model.safetensors.index.json')]
        return fingerprint(dict(model=self.model_id,version=self.model_version,prompt=self.system_prompt,observation_context=self.observation_context,prompt_version=self.independent_prompt_version,max_tokens=self.max_new_tokens,
            transformers=importlib.metadata.version('transformers'),assets={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}))

    @property
    def independent_policy_fingerprint(self):
        from .neutral import fingerprint
        from .narrative import PROMPT_DIR
        import importlib.metadata
        root=PROMPT_DIR.parents[2]
        paths=[Path(__file__),Path(self.runner_script),Path(__file__).with_name('independent.py'),Path(__file__).with_name('fragment_classification.py'),
            root/'src/adenoma_agent/agentflow/contracts/independent.py',root/'src/adenoma_agent/agentflow/contracts/observation_context.py',root/'src/adenoma_agent/agentflow/stages/stage5_evidence/independent_assessment.py',
            root/'src/adenoma_agent/agentflow/stages/stage3_retrieval/service.py',root/'src/adenoma_agent/agentflow/stages/stage5_evidence/probability_fusion.py']
        paths+=list((root/'docs/model/contracts/schemas').glob('*independent*.json'))+list((root/'docs/model/contracts/schemas').glob('patch_text*.json'))+[root/'docs/model/contracts/schemas/stage2_observation_requirements_v2.schema.json',root/'docs/model/contracts/schemas/observation_background_v1.schema.json']
        paths+=[PROMPT_DIR/'independent_target_relations_v2.md',PROMPT_DIR/'neutral_target_fusion_relations_v2.md']+list(PROMPT_DIR.glob('*independent*v1.md'))+[PROMPT_DIR/'patch_fragment_classifier_v1.md',PROMPT_DIR/'independent_patch_observer_v2.md',PROMPT_DIR/'independent_patch_observer_site_v2.md',PROMPT_DIR/'patch_fragment_classifier_context_v2.md']
        model_files=[]
        if Path(self.model_id).is_dir():
            model_files=[Path(self.model_id)/n for n in ('config.json','preprocessor_config.json','chat_template.json','tokenizer_config.json','model.safetensors.index.json')]
        paths += [root/'src/adenoma_agent/agentflow/contracts/json_io.py',Path(__file__).with_name('mcq.py'),root/'src/adenoma_agent/agentflow/stages/stage3_retrieval/cropper.py',root/'projects/agentflow/prompts/roi_context_mcq_v1.md']
        return fingerprint(dict(mcq_settings=getattr(self,'mcq_settings',None),mode=self.observation_mode,model=self.model_id,version=self.model_version,max_tokens=self.max_new_tokens,
            system_prompt=self.system_prompt,observation_context=self.observation_context,prompt_version=self.independent_prompt_version,transformers=importlib.metadata.version('transformers'),
            assets={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+model_files if p.is_file()}))

    def resolve_observation_context(self,task):
        from adenoma_agent.agentflow.contracts.observation_context import resolve_context
        return resolve_context(self.observation_context,[('case_metadata',task.provenance.get('observation_metadata',{})),
            ('dataset_metadata',task.provenance.get('dataset_observation_metadata',{})),('case_metadata',task.primary_roi.metadata)])

    def invoke_mcq(self, samples, artifact_dir, seed=42):
        return self.invoke_independent([s['image'] for s in samples], artifact_dir, mcq_samples=samples)

    def invoke_independent(self, images, artifact_dir, observation_context=None, mcq_samples=None):
        from .neutral import write,fingerprint
        directory=Path(artifact_dir);directory.mkdir(parents=True,exist_ok=True)
        from adenoma_agent.agentflow.contracts.observation_context import validate_context,user_text
        context=observation_context if observation_context is not None else self.observation_context
        if context is not None:context=validate_context(context)
        payload=dict(samples=[{k:r[k] for k in ('image_path','image_sha256','magnification')} for r in images],
            system_prompt=self.system_prompt,model_id=self.model_id,max_new_tokens=self.max_new_tokens,observation_context=context,
            prompt_version=self.independent_prompt_version)
        if mcq_samples is not None:
            payload['samples']=[{k:row[k] for k in ('job_id','images','system_prompt','user_text')} for row in mcq_samples]
            payload['seed']=(getattr(self,'mcq_settings',None) or {}).get('seed',42)
        if hasattr(self,'model_identity'):payload.update(backend='pathoreasoner_r1',adapter_path=self.adapter_path,model_identity=self.model_identity,model_version=self.model_version)
        if getattr(self,'experiment_seed',None) is not None:payload['seed']=self.experiment_seed
        if getattr(self,'allow_shared_gpu',False):payload.update(allow_shared_gpu=True,min_free_gib=getattr(self,'shared_min_free_gib',17))
        write(directory/'generation_request.json',payload)
        env=dict(self.env_overrides)
        if self.cuda_visible_devices is not None:env.update(env_with_cuda_visible_devices(self.cuda_visible_devices))
        result=run_command([self.python_executable,self.runner_script,'--input',str(directory/'generation_request.json'),'--output',str(directory)],
            timeout=self.timeout_seconds,env_overrides=env)
        (directory/'stderr.txt').write_text(result.get('stderr') or '',encoding='utf-8')
        returned=json.loads((directory/'independent_results.json').read_text()) if (directory/'independent_results.json').exists() else []
        outputs=[]
        for i,image in enumerate(images):
            try:
                paths=returned[i];audit=json.loads(Path(paths['audit_path']).read_text())
                sample=mcq_samples[i] if mcq_samples is not None else None
                image_count=len(sample['images']) if sample is not None else 1
                expected_hash=[im['image_sha256'] for im in sample['images']] if sample is not None else image['image_sha256']
                expected_system=sample['system_prompt'] if sample is not None else self.system_prompt
                expected_user=sample['user_text'] if sample is not None else user_text(image['magnification'],context)
                if hasattr(self,'model_identity') and (audit.get('model_identity')!=self.model_identity or audit.get('adapter_validation',{}).get('status')!='verified'):
                    raise ValueError('PathReasoner identity or LoRA validation missing')
                if (audit.get('status')!='verified' or audit.get('sample_image_count')!=image_count or audit.get('vision_image_count')!=image_count
                        or audit.get('placeholder_count')!=image_count or len(audit.get('image_grid_thw',[]))!=image_count
                        or audit.get('image_sha256')!=expected_hash or audit.get('context_reuse') is not False):
                    raise ValueError(audit.get('error','Single-image input audit failed'))
                if context is not None and (audit.get('observation_context')!=context or audit.get('user_text')!=expected_user or audit.get('system_prompt')!=expected_system):
                    raise ValueError('Actual rendered context/system/user provenance mismatch')
                outputs.append(dict(raw_path=paths['raw_path'],audit_path=paths['audit_path'],image_sha256=image['image_sha256'],sample_image_count=image_count,generate_calls=audit['generate_calls'],
                    provenance=dict(**({'model_identity':self.model_identity,'adapter_preparation':audit['adapter_preparation'],'adapter_validation':audit['adapter_validation']} if hasattr(self,'model_identity') else {}),model_id=self.model_id,model_version=self.model_version,runner_sha256=audit['runner_sha256'],
                        preprocessing_hash=fingerprint(audit['processor']),prompt_hash=(fingerprint([expected_system,image['magnification']]) if context is None else fingerprint(dict(system=expected_system,user=expected_user,context=context))),
                        **(dict(observation_context=context,prompt_version=self.independent_prompt_version,effective_prompt=dict(system=expected_system,user=expected_user,system_sha256=hashlib.sha256(expected_system.encode()).hexdigest(),rendered_prompt_sha256=hashlib.sha256(audit['rendered_prompt'].encode()).hexdigest())) if context is not None else {}),
                        policy_fingerprint=self.independent_policy_fingerprint,actual_audit_sha256=fingerprint(audit),context_reuse=False)))
            except Exception as exc:
                paths=returned[i] if i<len(returned) else {}
                audit=json.loads(Path(paths['audit_path']).read_text()) if paths.get('audit_path') else {}
                outputs.append(dict(image_sha256=image['image_sha256'],sample_image_count=1,generate_calls=audit.get('generate_calls',0),
                    raw_path=paths.get('raw_path'),error=str(exc)+(' '+str(result.get('stderr',''))[-1500:] if not returned else '')))
        return outputs

    def invoke_group(self, group, artifact_dir):
        from .neutral import validate_group,neutral_prompt,write,fingerprint
        validate_group(group)
        images=group['images']
        if len(images)>getattr(self,'max_group_images',10):
            raise ReviewerContractError('Joint group exceeds configured native image budget')
        if group['context_links'] and not getattr(self,'group_context_capability_verified',False):
            raise ReviewerContractError('Required parent/overview group capability has not been verified')
        payload=dict(images=[{k:r[k] for k in ('label','image_path','image_sha256')} for r in images],
            prompt=neutral_prompt(group),system_prompt=self.system_prompt,model_id=self.model_id,max_new_tokens=self.max_new_tokens)
        write(Path(artifact_dir)/'generation_request.json',payload)
        env=dict(self.env_overrides)
        if self.cuda_visible_devices is not None:env.update(env_with_cuda_visible_devices(self.cuda_visible_devices))
        result=run_command([self.python_executable,self.runner_script,'--input',str(Path(artifact_dir)/'generation_request.json'),
            '--output',str(artifact_dir)],timeout=self.timeout_seconds,env_overrides=env)
        (Path(artifact_dir)/'stderr.txt').write_text(result.get('stderr') or '',encoding='utf-8')
        (Path(artifact_dir)/'response.body').write_text(result.get('stdout') or '',encoding='utf-8')
        if result.get('returncode')!=0:raise ModelUnavailableError(result.get('stderr') or 'Joint runner failed')
        audit=json.loads((Path(artifact_dir)/'multimodal_audit.json').read_text())
        if (audit.get('status')!='verified' or audit.get('generate_calls')!=1 or audit.get('vision_image_count')!=len(images)
                or audit.get('placeholder_count')!=len(images) or len(audit.get('image_grid_thw',[]))!=len(images)
                or audit.get('labels')!=[r['label'] for r in images] or audit.get('image_sha256')!=[r['image_sha256'] for r in images]):
            raise ReviewerContractError('Actual joint multimodal inputs were not verified')
        raw=(Path(artifact_dir)/'model_output.txt').read_text(encoding='utf-8')
        return raw,dict(model_id=self.model_id,model_version=self.model_version,prompt_hash=fingerprint([self.system_prompt,payload['prompt']]),
            runner_sha256=hashlib.sha256(Path(self.runner_script).read_bytes()).hexdigest(),
            preprocessing_hash=fingerprint(audit['processor']),multimodal_audit_sha256=fingerprint(audit),
            ordered_group_input_key=fingerprint(dict(images=images,model=self.model_id,model_version=self.model_version,
                prompt=self.system_prompt,preprocessor=audit['processor'],runner=audit['runner_sha256'],policy='neutral_group_source_identity_v1')))

    def invoke_unmodified(self, request, artifact_dir=None):
        if self.observation_mode == 'legacy_json_v1':
            return super().invoke_unmodified(request, artifact_dir)
        from .narrative import observer_prompt, NarrativeFailure
        if artifact_dir is None:
            raise NarrativeFailure('image_observation', 'Narrative execution requires an artifact directory')
        try:
            raw, metadata = self._call(request, observer_prompt(request), artifact_dir)
        except OSError:
            raise
        except Exception as exc:
            raise NarrativeFailure('image_observation', str(exc)) from exc
        if self.text_structurer is None:
            raise NarrativeFailure('structuring', 'Stage 4 text structurer is unavailable')
        observation = self.text_structurer.structure(raw, request, Path(artifact_dir) / 'text_structuring')
        from dataclasses import replace
        return replace(observation, model_version=self.model_version)

    def _call(self, request, prompt, artifact_dir=None):
        image_paths = []
        primary = request.model_input.get("primary_roi", {})
        primary_ref = str(primary.get("image_ref", ""))
        if primary_ref and not primary_ref.startswith("roi://"):
            image_paths.append(primary_ref)
        for context in request.model_input.get("context_views", ()):
            image_ref = str(context.get("roi", {}).get("image_ref", ""))
            if image_ref and not image_ref.startswith("roi://") and image_ref not in image_paths:
                image_paths.append(image_ref)
        if not image_paths:
            raise ModelUnavailableError("PathoReasoner-R1 requires a materialized image path")
        if request.model_input.get('context_views'):
            raise ReviewerContractError('Local Patho-R1 backend does not support required context images')
        call_payload = {
            "image": image_paths[0], "prompt": prompt,
            "python_executable": self.python_executable,
            "runner_script": self.runner_script, "model_id": self.model_id,
            "max_new_tokens": self.max_new_tokens,
            "system_prompt": self.system_prompt, "observation_mode": self.observation_mode,
            "runner_sha256": hashlib.sha256(Path(self.runner_script).read_bytes()).hexdigest() if Path(self.runner_script).is_file() else "unavailable",
            "model_version": self.model_version,
            "finish_reason": "unavailable", "completion_tokens": "unavailable", "prompt_tokens": "unavailable",
        }
        if artifact_dir:
            Path(artifact_dir).mkdir(parents=True, exist_ok=True)
            (Path(artifact_dir) / "generation_request.json").write_text(
                json.dumps(call_payload, ensure_ascii=False, indent=2), encoding="utf-8",
            )
        env = dict(self.env_overrides)
        if self.cuda_visible_devices is not None:
            env.update(env_with_cuda_visible_devices(self.cuda_visible_devices))
        command = [
            self.python_executable, self.runner_script,
            "--image", image_paths[0], "--prompt", prompt,
            "--model-id", self.model_id,
            "--max-new-tokens", str(self.max_new_tokens),
            "--system-prompt", self.system_prompt,
        ]
        result = run_command(command, timeout=self.timeout_seconds, env_overrides=env)
        raw_text = (result.get("stdout") or "").strip()
        if artifact_dir:
            (Path(artifact_dir) / "stderr.txt").write_text(result.get('stderr') or '', encoding='utf-8')
            (Path(artifact_dir) / "generation.json").write_text(json.dumps(dict(
                finish_reason='unavailable', completion_tokens='unavailable', prompt_tokens='unavailable',
                returncode=result.get('returncode'), runner_sha256=call_payload['runner_sha256'],
                model_version=self.model_version, prompt_sha256=hashlib.sha256((self.system_prompt+prompt).encode()).hexdigest())), encoding='utf-8')
        if artifact_dir:
            (Path(artifact_dir) / "response.body").write_bytes((result.get("stdout") or "").encode("utf-8"))
            (Path(artifact_dir) / "model_output.txt").write_bytes(raw_text.encode("utf-8"))
        if result.get("returncode") != 0:
            raise ModelUnavailableError(result.get("stderr") or raw_text or "PathoReasoner-R1 runner failed")
        if not raw_text:
            raise ModelUnavailableError("PathoReasoner-R1 returned empty output")
        return raw_text, {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "backend": "patho_r1_3b_local",
            "runner_script": self.runner_script,
            "python_executable": self.python_executable,
            "latency_ms": result.get("latency_ms", 0),
        }


class LocalPathReasonerReviewerBackend(PathoReasonerR1ReviewerBackend):
    """Local Qwen2.5-VL + mandatory verified PathReasoner LoRA."""
    model_id = str(Path(__file__).resolve().parents[6] / 'models/Qwen2.5-VL-7B-Instruct')

    def __init__(self, *args, adapter_path=None, **kwargs):
        from .pathreasoner import validate_assets
        base = kwargs.get('model_id') or self.model_id
        self.adapter_path = str(Path(adapter_path or Path(base).parent / 'PathReasoner-R1').resolve())
        self.model_identity = validate_assets(base, self.adapter_path)
        if kwargs.get('observation_mode') != 'independent_patch_classified_chief_v1':
            raise ValueError('PathReasoner currently requires independent_patch_classified_chief_v1')
        if Path(kwargs['runner_script']).name != 'agentflow_pathreasoner_single_runner.py':
            raise ValueError('PathReasoner requires its verified LoRA runner')
        super().__init__(*args, **kwargs)

    @property
    def independent_policy_fingerprint(self):
        from .neutral import fingerprint
        return fingerprint(dict(parent=super().independent_policy_fingerprint, identity=self.model_identity))


class ScriptedReviewerBackend(object):
    """Explicitly non-clinical backend for contract and orchestration tests."""

    synthetic_stub = True

    def __init__(
        self,
        scripts,
        model_id="scripted-reviewer",
        model_version="scripted-reviewer-v1",
        prompt_version=None,
    ):
        self.scripts = {key: list(value) for key, value in scripts.items()}
        self.model_id = model_id
        self.model_version = model_version
        self.prompt_version = prompt_version
        self.requests = []

    def invoke(self, request):
        self.requests.append(request)
        queue = self.scripts.get(request.question_id) or self.scripts.get(request.reviewer)
        if not queue:
            raise ModelUnavailableError("No scripted response for {0}".format(request.question_id))
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, ReviewerObservation):
            return item
        if not isinstance(item, Mapping):
            raise TypeError("Scripted response must be ReviewerObservation, mapping, or Exception")
        findings = []
        for feature in request.target_features:
            value = item.get(feature, item.get("default", "uncertain"))
            if isinstance(value, str):
                value = {"status": value}
            status = value.get("status", "uncertain")
            evaluability = value.get(
                "feature_evaluability",
                "not_evaluable" if status == "not_evaluable" else "adequate",
            )
            findings.append(
                ReviewerFinding(
                    feature_id=feature,
                    status=status,
                    status_confidence=float(value.get("confidence", 0.9)),
                    feature_evaluability=evaluability,
                    scope=value.get("scope", "roi_local"),
                    evidence_text=value.get("evidence_text", "Scripted non-clinical observation for {0}.".format(feature)),
                    limitations=tuple(value.get("limitations", [])),
                    quantitation=(
                        value.get(
                            "quantitation",
                            {
                                "metric": "villous_component_extent",
                                "category": "indeterminate",
                            },
                        )
                        if feature == "villous_component_extent_estimate"
                        else None
                    ),
                )
            )
        reviewability = item.get("overall_evaluability", item.get("reviewability", "adequate"))
        strength = item.get("overall_evidence_strength", 0.9)
        if isinstance(strength, Mapping):
            strength_payload = dict(strength)
        else:
            strength_score = float(strength)
            strength_payload = {
                "level": (
                    "strong"
                    if strength_score >= 0.75
                    else "moderate"
                    if strength_score >= 0.5
                    else "weak"
                    if strength_score > 0.0
                    else "none"
                ),
                "score": strength_score,
            }
        return ReviewerObservation(
            schema_version="reviewer_observation_v1",
            observation_id="OBS_{0}".format(request.request_id),
            request_id=request.request_id,
            reviewer=request.reviewer,
            task_profile=request.task_profile,
            primary_roi_id=request.primary_roi.roi_id,
            primary_magnification=request.primary_roi.scale,
            target_features=tuple(request.target_features),
            quality={
                "overall_evaluability": reviewability,
                "status_confidence": float(item.get("quality_confidence", 0.95)),
                "adequate_for_requested_features": bool(
                    item.get("adequate_for_requested_features", reviewability != "not_evaluable")
                ),
                "limitations": list(item.get("quality_limitations", [])),
            },
            findings=tuple(findings),
            incidental_findings=tuple(),
            overall_evidence_strength=strength_payload,
            limitations=tuple(item.get("limitations", [])),
            does_not_decide_final_diagnosis=True,
            model_version=self.model_version,
            prompt_version=self.prompt_version or request.prompt_version,
        )


class UnavailableReviewerBackend(object):
    synthetic_stub = False

    def __init__(self, reason="Reviewer model/backend is not configured"):
        self.reason = reason
        self.model_id = "unconfigured_reviewer_backend"
        self.model_version = "unavailable"
        self.prompt_version = None

    def invoke(self, request):
        raise ModelUnavailableError(self.reason)


_DEFAULT_REGISTRY = {
    "version": "reviewer_registry_v1",
    "profiles": [
        {
            "reviewer_id": "QualityMucosaReviewer",
            "task_profile": "overview_evaluability",
            "allowed_scales": [2.5, 5.0],
            "target_feature_allowlist": ["reviewable_mucosa"],
            "incidental_feature_allowlist": [],
            "allowed_context_roles": ["overview", "parent"],
        },
        {
            "reviewer_id": "SerratedArchitectureReviewer",
            "task_profile": "ssl_hp_discrimination",
            "allowed_scales": [5.0, 10.0],
            "target_feature_allowlist": [
                "serration_to_crypt_base",
                "basal_crypt_dilation",
                "surface_limited_serration",
                "straight_crypt_bases",
                "crypt_branching",
                "horizontal_or_boot_shaped_crypt",
            ],
            "incidental_feature_allowlist": ["serration_present"],
            "allowed_context_roles": ["overview", "parent"],
            "supports_dynamic_observation": True,
        },
        {
            "reviewer_id": "TSAReviewer",
            "task_profile": "tsa_architecture",
            "allowed_scales": [5.0, 10.0],
            "target_feature_allowlist": [
                "ectopic_crypt_formation",
                "slit_like_serration",
                "villiform_or_filiform_serrated_architecture",
                "cytoplasmic_eosinophilia",
                "pencillate_nuclei",
            ],
            "incidental_feature_allowlist": [],
            "allowed_context_roles": ["overview", "parent"],
            "supports_dynamic_observation": True,
        },
        {
            "reviewer_id": "ConventionalArchitectureReviewer",
            "task_profile": "tubular_villous_resolution",
            "allowed_scales": [5.0, 10.0],
            "target_feature_allowlist": [
                "villous_component_present",
                "tubular_villous_mixing",
                "crowded_adenomatous_glands",
            ],
            "incidental_feature_allowlist": [],
            "allowed_context_roles": ["overview", "parent", "peer"],
            "supports_dynamic_observation": True,
        },
        {
            "reviewer_id": "DysplasiaReviewer",
            "task_profile": "high_grade_dysplasia_assessment",
            "allowed_scales": [20.0],
            "target_feature_allowlist": ["high_grade_or_definite_dysplasia"],
            "incidental_feature_allowlist": [
                "nuclear_stratification",
                "hyperchromasia",
                "loss_of_polarity",
                "mitotic_activity",
            ],
            "allowed_context_roles": ["parent", "peer"],
            "supports_dynamic_observation": True,
        },
        {
            "reviewer_id": "InflammatoryReactiveReviewer",
            "task_profile": "reactive_mimic_resolution",
            "allowed_scales": [5.0, 10.0],
            "target_feature_allowlist": [
                "reactive_regenerative_change",
                "adenomatous_architecture_absent",
                "serrated_architecture_absent",
                "dysplasia_not_evaluable_due_to_reactive_change",
                "erosion",
                "mixed_inflammation",
            ],
            "incidental_feature_allowlist": ["granulation_tissue"],
            "allowed_context_roles": ["overview", "parent"],
            "supports_dynamic_observation": True,
        },
    ],
}
