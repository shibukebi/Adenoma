"""Stage 1 prediction validation and one-time hypothesis initialization."""
import math
from pathlib import Path
from typing import Mapping
from dataclasses import replace

from .dsmil import DSMILHypothesisAdapter, DSMIL_CLASS_LABELS, MORPHOLOGY_HYPOTHESES, direct_11class_probabilities, normalized_entropy
from .initializer import HypothesisInitializer, StateInitializer
from .base import HypothesisGenerator
from adenoma_agent.agentflow.contracts.domain import SpecimenInput


def _as_payload(value):
    return value.to_dict() if hasattr(value, 'to_dict') else dict(value)


class HypothesisGenerationStage(HypothesisGenerator):
    def __init__(self, adapter=None, state_initializer=None):
        self.adapter = adapter or DSMILHypothesisAdapter()
        self.state_initializer = state_initializer or StateInitializer()

    def predict(self, case_id, manifest_path, *, dsmil_result=None, dsmil_features_path=None,
                dsmil_feature_magnification=None, uni_cache_dir=None, dsmil_manifest_path=None,
                dsmil_prediction_jsonl_path=None, dsmil_checkpoint_path=None,
                dsmil_plugin_path=None, dsmil_predictor=None):
        if dsmil_result is None:
            if dsmil_features_path is not None:
                if any(value is not None for value in (uni_cache_dir, dsmil_manifest_path, dsmil_prediction_jsonl_path,
                                                       dsmil_checkpoint_path, dsmil_plugin_path, dsmil_predictor)):
                    raise ValueError('DSMIL PT input cannot be combined with cache/plugin overrides; select a complete DSMIL config')
                dsmil_result = self.adapter.run_pt(case_id, dsmil_features_path, feature_magnification=dsmil_feature_magnification)
            else:
                dsmil_result = self.adapter.run(
                    case_id, Path(dsmil_manifest_path) if dsmil_manifest_path else manifest_path,
                    prediction_jsonl_path=dsmil_prediction_jsonl_path, uni_cache_dir=uni_cache_dir,
                    checkpoint_path=dsmil_checkpoint_path, plugin_path=dsmil_plugin_path, predictor=dsmil_predictor,
                )
        return self._validate_dsmil_result(dsmil_result, case_id)

    def generate(self, specimen):
        """Run the configured generator using only immutable specimen refs."""
        if not isinstance(specimen, SpecimenInput):
            specimen = SpecimenInput.from_dict(specimen) if isinstance(specimen, Mapping) else specimen
        if not isinstance(specimen, SpecimenInput):
            raise TypeError("HypothesisGenerationStage.generate expects SpecimenInput")
        config = dict(specimen.model_config)
        result = config.pop("dsmil_result", None)
        manifest_path = specimen.manifest_path or config.pop("manifest_path", None)
        features_path = specimen.feature_ref or config.pop("dsmil_features_path", None)
        return self.run(
            specimen.case_id,
            manifest_path,
            dsmil_result=result,
            dsmil_features_path=features_path,
            **config
        )

    def initialize(self, case_id, payload, legacy_discriminators=False):
        result = HypothesisInitializer(self.state_initializer, legacy_discriminators).initialize(case_id, payload)
        return replace(result, mil_result=_as_payload(payload))

    def run(self, case_id, manifest_path, *, legacy_discriminators=False, **inputs):
        return self.initialize(case_id, self.predict(case_id, manifest_path, **inputs), legacy_discriminators)

    def failure_state(self, case_id, legacy_discriminators=False):
        return self.state_initializer.initialize_state(
            case_id, hypothesis_seed_status='model_unavailable',
            schema_version='agent_state_v3', include_legacy_discriminators=legacy_discriminators,
        )

    @staticmethod
    def _dsmil_attr(result, name, default=None):
        if isinstance(result, Mapping):
            return result.get(name, default)
        return getattr(result, name, default)

    def _validate_dsmil_result(self, result, case_id):
        payload = _as_payload(result)
        if not isinstance(payload, Mapping):
            raise TypeError("DSMIL adapter must return a mapping-like result")
        payload = dict(payload)
        result_case_id = str(
            payload.get("case_id", self._dsmil_attr(result, "case_id", "")) or ""
        )
        if result_case_id != str(case_id):
            raise ValueError("DSMIL result case_id does not match the AgentFlow case")
        payload["case_id"] = result_case_id
        status = str(payload.get("status", self._dsmil_attr(result, "status", "")))
        if status not in ("available", "model_unavailable"):
            raise ValueError("DSMIL result status must be available or model_unavailable")
        payload["status"] = status
        probabilities = dict(
            payload.get("morphology_probabilities")
            or self._dsmil_attr(result, "morphology_probabilities", {})
            or {}
        )
        if status == "available":
            expected_ids = set(MORPHOLOGY_HYPOTHESES)
            if set(probabilities) != expected_ids:
                raise ValueError(
                    "DSMIL morphology score keys must exactly match the eleven diagnostic hypotheses"
                )
            probabilities = {
                str(key): float(value) for key, value in probabilities.items()
            }
            if any(
                not math.isfinite(value) or value < 0.0
                for value in probabilities.values()
            ):
                raise ValueError("DSMIL morphology scores must be finite and non-negative")
            if abs(sum(probabilities.values()) - 1.0) > 1e-6:
                raise ValueError("DSMIL morphology scores must sum to 1")
            class_probabilities = dict(payload.get("dsmil_prediction") or {})
            if set(class_probabilities) != set(DSMIL_CLASS_LABELS):
                raise ValueError("Available DSMIL result must provide all 11 class probabilities")
            collapsed = direct_11class_probabilities(
                class_probabilities
            )
            if any(
                abs(float(probabilities[key]) - float(collapsed[key])) > 1e-6
                for key in MORPHOLOGY_HYPOTHESES
            ):
                raise ValueError("DSMIL 11-class and hypothesis probabilities disagree")
            seed_rows = list(payload.get("top3_morphology_hypotheses") or ())
            if len(seed_rows) != 3:
                raise ValueError("Available DSMIL result must provide exactly three hypothesis seeds")
            seed_ids = []
            for expected_rank, row in enumerate(seed_rows, 1):
                if not isinstance(row, Mapping):
                    raise ValueError("DSMIL hypothesis seeds must be objects")
                hypothesis_id = str(row.get("hypothesis_id", ""))
                seed_ids.append(hypothesis_id)
                if hypothesis_id not in expected_ids or int(row.get("rank", 0)) != expected_rank:
                    raise ValueError("DSMIL hypothesis seed identity/rank is invalid")
                if abs(float(row.get("score", -1.0)) - probabilities[hypothesis_id]) > 1e-6:
                    raise ValueError("DSMIL hypothesis seed score is inconsistent")
            if len(set(seed_ids)) != 3:
                raise ValueError("DSMIL hypothesis seeds must reference distinct hypotheses")
            expected_top_scores = sorted(probabilities.values(), reverse=True)[:3]
            actual_top_scores = [probabilities[hypothesis_id] for hypothesis_id in seed_ids]
            if any(
                abs(actual - expected) > 1e-6
                for actual, expected in zip(actual_top_scores, expected_top_scores)
            ):
                raise ValueError("DSMIL hypothesis seeds must represent the morphology top-3")
            if not isinstance(payload.get("checkpoint"), Mapping) or not payload.get("checkpoint"):
                raise ValueError("Available DSMIL result requires checkpoint provenance")
            if not isinstance(payload.get("provenance"), Mapping) or not payload.get("provenance"):
                raise ValueError("Available DSMIL result requires provenance")
            entropy = payload.get("normalized_entropy")
            if entropy is None or not math.isfinite(float(entropy)) or not 0.0 <= float(entropy) <= 1.0:
                raise ValueError("Available DSMIL result requires bounded normalized_entropy")
            if abs(float(entropy) - normalized_entropy(probabilities)) > 1e-6:
                raise ValueError(
                    "DSMIL normalized_entropy does not match morphology probabilities"
                )
            if not str(payload.get("calibration_status", "")):
                raise ValueError("Available DSMIL result requires calibration_status")
        else:
            if probabilities or payload.get("dsmil_prediction") or payload.get(
                "top3_morphology_hypotheses"
            ) or payload.get("dysplasia_candidate_scores"):
                raise ValueError(
                    "model_unavailable DSMIL result must not provide predictions or seeds"
                )
            if not str(payload.get("unavailable_reason", "")):
                raise ValueError("model_unavailable DSMIL result requires unavailable_reason")
        payload["morphology_probabilities"] = probabilities
        payload.setdefault("top3_morphology_hypotheses", [])
        payload.setdefault("provenance", {})
        payload.setdefault("calibration_status", "unavailable")
        return payload
