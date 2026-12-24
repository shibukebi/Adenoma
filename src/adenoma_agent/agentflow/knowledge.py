import json
import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from adenoma_agent.agentflow.contracts.domain import DictMixin, DiscriminativeQuestion


@dataclass(frozen=True)
class HypothesisTemplate(DictMixin):
    hypothesis_id: str
    pathway: str
    subtype: str
    dysplasia_applicability: str
    supporting_evidence: Tuple[str, ...]
    contradictory_evidence: Tuple[str, ...]
    required_evidence: Tuple[str, ...]
    discriminative_features: Tuple[str, ...]
    final_label_mapping: Mapping[str, str]
    diagnostic_weights: Mapping[str, float] = field(default_factory=dict)
    absence_semantics: Mapping[str, str] = field(default_factory=dict)
    required_assessments: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self):
        supporting = tuple(self.supporting_evidence)
        contradictory = tuple(self.contradictory_evidence)
        required = tuple(self.required_evidence)
        if set(supporting).intersection(contradictory):
            raise ValueError("A feature cannot be both supportive and contradictory for one hypothesis")
        weights = {str(key): float(value) for key, value in dict(self.diagnostic_weights or {}).items()}
        if any(value < 0.0 for value in weights.values()):
            raise ValueError("diagnostic_weights must be non-negative")
        object.__setattr__(self, "supporting_evidence", supporting)
        object.__setattr__(self, "contradictory_evidence", contradictory)
        object.__setattr__(self, "required_evidence", required)
        object.__setattr__(self, "discriminative_features", tuple(self.discriminative_features))
        object.__setattr__(self, "final_label_mapping", dict(self.final_label_mapping or {}))
        object.__setattr__(self, "diagnostic_weights", weights)
        object.__setattr__(self, "absence_semantics", dict(self.absence_semantics or {}))
        object.__setattr__(self, "required_assessments", tuple(self.required_assessments))


@dataclass(frozen=True)
class FeatureProfile(DictMixin):
    """Literature-informed metadata for one morphology feature.

    ``strength`` is an ordinal, pre-calibration weight used to compare
    candidate observations.  It is deliberately not a probability or a
    diagnostic likelihood ratio.  ``source_refs`` contains short, stable
    references (usually DOI URLs) so that a reviewer can audit why a feature
    was assigned its initial strength.
    """

    feature_id: str
    strength: float
    strength_label: str = "medium"
    preferred_scales: Tuple[float, ...] = field(default_factory=tuple)
    observability_weight: float = 1.0
    source_refs: Tuple[str, ...] = field(default_factory=tuple)
    notes: str = ""

    def __post_init__(self):
        if not str(self.feature_id).strip():
            raise ValueError("FeatureProfile.feature_id is required")
        strength = float(self.strength)
        if strength < 0.0:
            raise ValueError("FeatureProfile.strength must be non-negative")
        observability = float(self.observability_weight)
        if observability < 0.0 or observability > 1.0:
            raise ValueError("FeatureProfile.observability_weight must be in [0, 1]")
        scales = tuple(float(value) for value in self.preferred_scales)
        if any(value <= 0.0 for value in scales):
            raise ValueError("FeatureProfile.preferred_scales must be positive")
        object.__setattr__(self, "feature_id", str(self.feature_id))
        object.__setattr__(self, "strength", strength)
        object.__setattr__(self, "strength_label", str(self.strength_label))
        object.__setattr__(self, "preferred_scales", scales)
        object.__setattr__(self, "observability_weight", observability)
        object.__setattr__(self, "source_refs", tuple(str(item) for item in self.source_refs))
        object.__setattr__(self, "notes", str(self.notes or ""))


@dataclass(frozen=True)
class FeatureRule(DictMixin):
    feature_id: str
    roles: Tuple[str, ...]
    diagnostic_weight: float
    present_effect: str
    adequate_absent_effect: str
    uncertain_effect: str = "uncertain"
    not_evaluable_effect: str = "unresolved"
    feature_strength: float = 0.5

    def __post_init__(self):
        allowed_roles = {"supportive", "required", "contradictory"}
        allowed_effects = {"support", "oppose", "neutral", "uncertain", "unresolved"}
        roles = tuple(self.roles)
        if not roles or not set(roles).issubset(allowed_roles):
            raise ValueError("FeatureRule roles are invalid")
        if self.present_effect not in allowed_effects or self.adequate_absent_effect not in allowed_effects:
            raise ValueError("FeatureRule effect is invalid")
        if self.uncertain_effect not in allowed_effects or self.not_evaluable_effect not in allowed_effects:
            raise ValueError("FeatureRule uncertainty/evaluability effect is invalid")
        if float(self.diagnostic_weight) < 0.0:
            raise ValueError("FeatureRule diagnostic_weight must be non-negative")
        if float(self.feature_strength) < 0.0:
            raise ValueError("FeatureRule feature_strength must be non-negative")
        object.__setattr__(self, "roles", roles)
        object.__setattr__(self, "diagnostic_weight", float(self.diagnostic_weight))
        object.__setattr__(self, "feature_strength", float(self.feature_strength))


class KnowledgeBase(object):
    def __init__(
        self,
        version,
        hypotheses,
        questions,
        guidelines,
        label_names,
        evidence_scoring=None,
        feature_profiles=None,
        pairwise_effects=None,
        assessment_rules=None,
    ):
        self.version = str(version)
        self.hypotheses = tuple(hypotheses)
        self.questions = tuple(questions)
        self.guidelines = dict(guidelines)
        self.label_names = dict(label_names)
        self.evidence_scoring = dict(evidence_scoring or {})
        self.feature_profiles = self._parse_feature_profiles(feature_profiles or {})
        self.pairwise_effects = self._parse_pairwise_effects(pairwise_effects or {})
        self.assessment_rules = self._parse_assessment_rules(assessment_rules or {})
        self._hypothesis_by_id = {item.hypothesis_id: item for item in self.hypotheses}
        self._hypothesis_by_subtype = {item.subtype: item for item in self.hypotheses}
        if len(self.hypotheses) not in (7, 11):
            raise ValueError("Agent_workflow v1 requires exactly seven morphology hypotheses")
        if len(self._hypothesis_by_id) != len(self.hypotheses):
            raise ValueError("hypothesis_id values must be unique")

    def hypothesis(self, hypothesis_id):
        return self._hypothesis_by_id[hypothesis_id]

    @staticmethod
    def _parse_assessment_rules(payload):
        if not isinstance(payload, Mapping):
            raise ValueError('assessment_rules must be an object')
        for name, rule in payload.items():
            if not isinstance(rule, Mapping) or rule.get('assessment_type') != 'COMPOSITIONAL_RATIO':
                raise ValueError('Unsupported assessment rule: ' + str(name))
            components = rule.get('components')
            if not isinstance(components, (tuple, list)) or any(not isinstance(item, str) or not item.strip() for item in components) or len(components) < 2 or len(set(components)) != len(components):
                raise ValueError('Composition rule requires distinct named components')
            minimum = rule.get('minimum_validity', {})
            if not isinstance(minimum, Mapping):
                raise ValueError('Composition minimum_validity must be an object')
            for flag in ('lesion_scope', 'representative_sampling', 'validated_measurement'):
                if minimum.get(flag, True) is not True:
                    raise ValueError('Composition minimum validity cannot disable ' + flag)
            for section in ('hypothesis_effects', 'screening_effects'):
                if not isinstance(rule.get(section, {}), Mapping):
                    raise ValueError('Assessment effects must be objects')
                for effect in rule.get(section, {}).values():
                    if not isinstance(effect, Mapping) or effect.get('effect') not in ('supports', 'opposes', 'support', 'oppose', 'neutral'):
                        raise ValueError('Invalid hypothesis assessment effect')
                    weight = float(effect.get('weight', 1.0))
                    if not math.isfinite(weight) or weight < 0:
                        raise ValueError('Assessment effect weight must be finite and non-negative')
            policy = rule.get('classification_policy') or {}
            if not isinstance(policy, Mapping) or not isinstance(policy.get('specimen_types', []), (list, tuple)):
                raise ValueError('Invalid scoped classification policy')
        return copy.deepcopy(dict(payload))

    def hypothesis_for_subtype(self, subtype):
        return self._hypothesis_by_subtype[subtype]

    def guideline_for_label(self, final_label):
        entry = self.guidelines.get(final_label)
        return dict(entry) if entry else None

    def diagnosis_name(self, final_label):
        return self.label_names.get(final_label, final_label)

    @staticmethod
    def _parse_feature_profiles(payload):
        """Normalize feature metadata while accepting the compact JSON form."""

        output = {}
        for feature_id, item in dict(payload or {}).items():
            if isinstance(item, FeatureProfile):
                profile = item
            elif isinstance(item, Mapping):
                profile = FeatureProfile(
                    feature_id=item.get("feature_id", feature_id),
                    strength=item.get("strength", item.get("weight", 0.5)),
                    strength_label=item.get("strength_label", item.get("label", "medium")),
                    preferred_scales=tuple(item.get("preferred_scales", item.get("scales", ()))),
                    observability_weight=item.get("observability_weight", 1.0),
                    source_refs=tuple(item.get("source_refs", ())),
                    notes=item.get("notes", ""),
                )
            else:
                profile = FeatureProfile(feature_id=feature_id, strength=float(item))
            output[profile.feature_id] = profile
        return output

    @staticmethod
    def _parse_pairwise_effects(payload):
        """Copy pairwise effect tables without imposing a single serialization shape.

        The canonical configuration uses ``feature -> hypothesis_a|hypothesis_b
        -> outcome -> {hypothesis_id: signed_effect}``.  Two-element arrays are
        also accepted for convenient authoring; they are interpreted in the
        order encoded by the pair key.
        """

        output = {}
        for feature_id, pairs in dict(payload or {}).items():
            if not isinstance(pairs, Mapping):
                continue
            output[str(feature_id)] = {
                str(pair_key): {
                    str(outcome): value
                    for outcome, value in dict(outcome_table or {}).items()
                }
                for pair_key, outcome_table in pairs.items()
                if isinstance(outcome_table, Mapping)
            }
        return output

    def feature_profile(self, feature_id):
        """Return the normalized profile or ``None`` for an unprofiled feature."""

        return self.feature_profiles.get(str(feature_id))

    def feature_strength(self, feature_id, default=None):
        profile = self.feature_profile(feature_id)
        if profile is None:
            return default
        return profile.strength

    def preferred_scales(self, feature_id):
        profile = self.feature_profile(feature_id)
        return profile.preferred_scales if profile is not None else tuple()

    def _resolve_hypothesis_id(self, value):
        value = str(value)
        if value in self._hypothesis_by_id:
            return value
        template = self._hypothesis_by_subtype.get(value)
        return template.hypothesis_id if template is not None else value

    @staticmethod
    def _pair_key(first, second):
        return "|".join(sorted((str(first), str(second))))

    def pairwise_effect(self, feature_id, hypothesis_a, hypothesis_b, outcome="present"):
        """Return the signed effect for one hypothesis in a pair.

        A missing effect intentionally returns ``None``.  Callers can then
        fall back to the regular feature rule instead of treating absent
        literature metadata as evidence for or against a diagnosis.
        """

        first = self._resolve_hypothesis_id(hypothesis_a)
        second = self._resolve_hypothesis_id(hypothesis_b)
        table = self.pairwise_effects.get(str(feature_id), {})
        key = self._pair_key(first, second)
        entry = table.get(key)
        if entry is None:
            # Be tolerant of hand-authored unsorted keys in older snapshots.
            entry = table.get("|".join((first, second))) or table.get("|".join((second, first)))
        if not isinstance(entry, Mapping):
            return None
        value = entry.get(str(outcome))
        if value is None and outcome == "absent":
            value = entry.get("absent_adequate")
        if value is None and outcome == "absent_in_adequate_roi":
            value = entry.get("absent_adequate")
        if isinstance(value, Mapping):
            selected = value.get(first)
            if selected is None:
                selected = value.get(second) if first == second else None
            return None if selected is None else float(selected)
        if isinstance(value, (tuple, list)) and len(value) == 2:
            pair_members = tuple(key.split("|"))
            try:
                index = pair_members.index(first)
            except ValueError:
                return None
            return float(value[index])
        return None

    def pairwise_effects_for_feature(self, feature_id, outcome="present"):
        """Return all explicitly configured pairwise effects for an outcome."""

        output = {}
        for pair_key in self.pairwise_effects.get(str(feature_id), {}):
            first, separator, second = pair_key.partition("|")
            if not separator:
                continue
            first_id = self._resolve_hypothesis_id(first)
            second_id = self._resolve_hypothesis_id(second)
            first_value = self.pairwise_effect(str(feature_id), first_id, second_id, outcome)
            second_value = self.pairwise_effect(str(feature_id), second_id, first_id, outcome)
            output[pair_key] = {first_id: first_value, second_id: second_value}
        return output

    def feature_rules(self, hypothesis_id):
        """Compile explicit, hypothesis-relative rules without changing Reviewer contracts."""

        template = self.hypothesis(hypothesis_id)
        defaults = dict(self.evidence_scoring.get("absence_semantics", {}))
        defaults.update(template.absence_semantics)
        default_weight = float(self.evidence_scoring.get("default_diagnostic_weight", 1.0))
        role_weights = dict(
            self.evidence_scoring.get(
                "diagnostic_weights_by_role",
                {"required": 1.0, "contradictory": 0.75, "supportive": 0.50},
            )
        )
        features = sorted(
            set(template.supporting_evidence)
            | set(template.required_evidence)
            | set(template.contradictory_evidence)
        )
        output = []
        for feature_id in features:
            roles = []
            if feature_id in template.supporting_evidence:
                roles.append("supportive")
            if feature_id in template.required_evidence:
                roles.append("required")
            if feature_id in template.contradictory_evidence:
                roles.append("contradictory")
            if "contradictory" in roles:
                present_effect = "oppose"
                absent_effect = defaults.get("contradictory_adequate_absent", "neutral")
            elif "required" in roles:
                present_effect = "support"
                absent_effect = defaults.get("required_adequate_absent", "oppose")
            else:
                present_effect = "support"
                absent_effect = defaults.get("supportive_adequate_absent", "neutral")
            if "required" in roles:
                role_weight = float(role_weights.get("required", default_weight))
            elif "contradictory" in roles:
                role_weight = float(role_weights.get("contradictory", default_weight))
            else:
                role_weight = float(role_weights.get("supportive", default_weight))
            output.append(
                FeatureRule(
                    feature_id=feature_id,
                    roles=tuple(roles),
                    diagnostic_weight=float(template.diagnostic_weights.get(feature_id, role_weight)),
                    present_effect=present_effect,
                    adequate_absent_effect=absent_effect,
                    uncertain_effect=defaults.get("uncertain", "uncertain"),
                    not_evaluable_effect=defaults.get("not_evaluable", "unresolved"),
                    feature_strength=float(self.feature_strength(feature_id, default=role_weight)),
                )
            )
        return tuple(output)

    @classmethod
    def from_dict(cls, payload):
        hypotheses = []
        for item in payload.get("hypotheses", []):
            hypotheses.append(
                HypothesisTemplate(
                    hypothesis_id=item["hypothesis_id"],
                    pathway=item["pathway"],
                    subtype=item["subtype"],
                    dysplasia_applicability=item["dysplasia_applicability"],
                    supporting_evidence=tuple(item.get("supporting_evidence", [])),
                    contradictory_evidence=tuple(item.get("contradictory_evidence", [])),
                    required_evidence=tuple(item.get("required_evidence", [])),
                    discriminative_features=tuple(item.get("discriminative_features", [])),
                    final_label_mapping=dict(item.get("final_label_mapping", {})),
                    diagnostic_weights=dict(item.get("diagnostic_weights", {})),
                    absence_semantics=dict(item.get("absence_semantics", {})),
                    required_assessments=tuple(item.get("required_assessments", (
                        ["conventional_architecture_composition"] if item["hypothesis_id"] in ("H_TA", "H_TVA")
                        else ["focal:" + feature for feature in item.get("required_evidence", ())]
                    ))),
                )
            )
        questions = []
        for item in payload.get("questions", []):
            questions.append(
                DiscriminativeQuestion(
                    question_id=item["question_id"],
                    target_feature=item["target_feature"],
                    question=item["question"],
                    discriminates=tuple(item.get("discriminates", [])),
                    expected_effect=dict(item.get("expected_effect", {})),
                    reviewer_id=item["reviewer_id"],
                    task_profile=item["task_profile"],
                    allowed_scales=tuple(float(value) for value in item.get("allowed_scales", [])),
                    priority=float(item.get("priority", 0.5)),
                )
            )
        return cls(
            version=payload.get("version", "agentflow_kb_v1"),
            hypotheses=hypotheses,
            questions=questions,
            guidelines=payload.get("guidelines", {}),
            label_names=payload.get("label_names", {}),
            evidence_scoring=payload.get("evidence_scoring", {}),
            feature_profiles=payload.get("feature_profiles", {}),
            pairwise_effects=payload.get("pairwise_effects", {}),
            assessment_rules=payload.get("assessment_rules", _DEFAULT_ASSESSMENT_RULES),
        )

    @classmethod
    def from_json(cls, path):
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


def _repository_default_path():
    return Path(__file__).resolve().parents[3] / "configs" / "agentflow" / "knowledge_base_v1.json"


def default_knowledge_base(path=None):
    candidate = Path(path) if path else _repository_default_path()
    if candidate.exists():
        return KnowledgeBase.from_json(candidate)
    return KnowledgeBase.from_dict(_DEFAULT_KNOWLEDGE_BASE)


# These defaults mirror the checked-in JSON configuration.  Keeping a small
# in-code fallback matters for callers that package the Python module without
# the repository config directory.
_FEATURE_PROFILE_DATA = {
    # Serrated lesion versus hyperplastic polyp: basal crypt architecture is
    # the highest-value morphology evidence in the cited literature.
    "serration_to_crypt_base": {
        "strength": 1.0,
        "strength_label": "strong",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.95,
        "source_refs": ["https://doi.org/10.1186/s13000-020-01057-0"],
        "notes": "Crypt-base serration is a strong SSL/HP discriminator; adequate orientation is required.",
    },
    "basal_crypt_dilation": {
        "strength": 1.0,
        "strength_label": "strong",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.9,
        "source_refs": ["https://doi.org/10.1186/s13000-020-01057-0"],
        "notes": "Basal dilation/distortion supports SSL over HP.",
    },
    "crypt_architectural_distortion": {
        "strength": 1.0,
        "strength_label": "strong",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.85,
        "source_refs": ["https://doi.org/10.1186/s13000-020-01057-0"],
    },
    "horizontal_crypt_growth": {
        "strength": 1.0,
        "strength_label": "strong",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.85,
        "source_refs": ["https://doi.org/10.1186/s13000-020-01057-0"],
    },
    "surface_limited_serration": {
        "strength": 0.8,
        "strength_label": "medium_strong",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.9,
        "source_refs": ["https://doi.org/10.1186/s13000-020-01057-0"],
        "notes": "Surface-limited serration supports HP when crypt bases are adequately visible.",
    },
    "straight_crypt_bases": {
        "strength": 0.8,
        "strength_label": "medium_strong",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.85,
        "source_refs": ["https://doi.org/10.1186/s13000-020-01057-0"],
    },
    "crypt_branching": {
        "strength": 0.55,
        "strength_label": "medium",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.75,
        "source_refs": ["https://doi.org/10.1186/s13000-020-01057-0"],
    },
    "serrated_architecture": {
        "strength": 0.55,
        "strength_label": "medium",
        "preferred_scales": [2.5, 5.0, 10.0],
        "observability_weight": 0.9,
        "notes": "Branch-level context feature; insufficient alone for subtype assignment.",
    },
    # Traditional serrated adenoma: slit-like serration is more specific than
    # ectopic crypt formation alone because ECF can occur in conventional
    # villous/tubulovillous adenomas.
    "slit_like_serration": {
        "strength": 1.0,
        "strength_label": "strong",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.9,
        "source_refs": ["https://doi.org/10.4251/wjgo.v8.i12.805", "https://doi.org/10.1111/his.12555"],
    },
    "ectopic_crypt_formation": {
        "strength": 0.55,
        "strength_label": "medium",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.8,
        "source_refs": ["https://doi.org/10.4251/wjgo.v8.i12.805", "https://doi.org/10.1111/his.12555"],
        "notes": "Supports TSA in combination; ECF alone is not sufficiently specific.",
    },
    "cytoplasmic_eosinophilia": {
        "strength": 0.55,
        "strength_label": "medium",
        "preferred_scales": [10.0, 20.0],
        "observability_weight": 0.75,
        "source_refs": ["https://doi.org/10.4251/wjgo.v8.i12.805"],
    },
    "pencillate_nuclei": {
        "strength": 0.55,
        "strength_label": "medium",
        "preferred_scales": [10.0, 20.0],
        "observability_weight": 0.7,
        "source_refs": ["https://doi.org/10.4251/wjgo.v8.i12.805"],
    },
    "villiform_or_filiform_serrated_architecture": {
        "strength": 0.55,
        "strength_label": "medium",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.8,
        "source_refs": ["https://doi.org/10.4251/wjgo.v8.i12.805"],
    },
    "pure_tubular_architecture": {
        "strength": 0.55,
        "strength_label": "medium",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.8,
        "source_refs": ["https://doi.org/10.1111/his.12555"],
    },
    # Conventional adenoma subclassification is driven by representative
    # extent of villous architecture, not an isolated gland.
    "tubular_architecture": {
        "strength": 0.55,
        "strength_label": "medium",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.85,
    },
    "crowded_adenomatous_glands": {
        "strength": 0.55,
        "strength_label": "medium",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.8,
    },
    "villous_architecture": {
        "strength": 0.8,
        "strength_label": "medium_strong",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.85,
        "source_refs": ["https://doi.org/10.1111/his.12555"],
    },
    "villous_component_present": {
        "strength": 1.0,
        "strength_label": "strong",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.9,
        "source_refs": ["https://doi.org/10.1111/his.12555"],
        "notes": "Requires a representative architecture ROI; local absence is not global absence.",
    },
    "tubular_villous_mixing": {
        "strength": 1.0,
        "strength_label": "strong",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.85,
        "source_refs": ["https://doi.org/10.1111/his.12555"],
    },
    "substantial_villous_component": {
        "strength": 1.0,
        "strength_label": "strong",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.85,
        "source_refs": ["https://doi.org/10.1111/his.12555"],
    },
    "mixed_serrated_villous_architecture": {
        "strength": 0.8,
        "strength_label": "medium_strong",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.8,
        "source_refs": ["https://doi.org/10.1111/his.12555"],
    },
    "serrated_villous_colocalization": {
        "strength": 0.55,
        "strength_label": "medium",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.75,
        "source_refs": ["https://doi.org/10.1111/his.12555"],
    },
    # Reactive/inflammatory mimics are best handled as a combination of
    # positive context and absence of neoplastic architecture.
    "reactive_regenerative_change": {
        "strength": 0.55,
        "strength_label": "medium",
        "preferred_scales": [5.0, 10.0, 20.0],
        "observability_weight": 0.8,
    },
    "reactive_inflammatory_context": {
        "strength": 0.55,
        "strength_label": "medium",
        "preferred_scales": [2.5, 5.0, 10.0],
        "observability_weight": 0.85,
    },
    "erosion": {
        "strength": 0.25,
        "strength_label": "weak",
        "preferred_scales": [2.5, 5.0],
        "observability_weight": 0.8,
    },
    "mixed_inflammation": {
        "strength": 0.55,
        "strength_label": "medium",
        "preferred_scales": [2.5, 5.0, 10.0],
        "observability_weight": 0.8,
    },
    "adenomatous_architecture_absent": {
        "strength": 0.55,
        "strength_label": "medium",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.75,
    },
    "serrated_architecture_absent": {
        "strength": 0.55,
        "strength_label": "medium",
        "preferred_scales": [5.0, 10.0],
        "observability_weight": 0.75,
    },
}


_PAIRWISE_EFFECT_DATA = {
    "serration_to_crypt_base": {
        "H_HP|H_SSL": {
            "present": {"H_HP": -1.0, "H_SSL": 1.0},
            "absent_adequate": {"H_HP": 0.7, "H_SSL": -0.8},
        },
        "H_HP|H_TSA": {
            "present": {"H_HP": -0.6, "H_TSA": 0.2},
            "absent_adequate": {"H_HP": 0.3, "H_TSA": -0.3},
        },
        "H_SSL|H_TSA": {
            "present": {"H_SSL": 0.5, "H_TSA": 0.2},
            "absent_adequate": {"H_SSL": -0.5, "H_TSA": -0.3},
        },
    },
    "basal_crypt_dilation": {
        "H_HP|H_SSL": {
            "present": {"H_HP": -0.6, "H_SSL": 1.0},
            "absent_adequate": {"H_HP": 0.2, "H_SSL": -0.8},
        },
    },
    "surface_limited_serration": {
        "H_HP|H_SSL": {
            "present": {"H_HP": 0.8, "H_SSL": -0.6},
            "absent_adequate": {"H_HP": -0.3, "H_SSL": 0.2},
        },
    },
    "straight_crypt_bases": {
        "H_HP|H_SSL": {
            "present": {"H_HP": 0.8, "H_SSL": -0.5},
            "absent_adequate": {"H_HP": -0.3, "H_SSL": 0.1},
        },
    },
    "crypt_architectural_distortion": {
        "H_HP|H_SSL": {
            "present": {"H_HP": -0.6, "H_SSL": 0.9},
            "absent_adequate": {"H_HP": 0.1, "H_SSL": -0.2},
        },
    },
    "horizontal_crypt_growth": {
        "H_HP|H_SSL": {
            "present": {"H_HP": -0.4, "H_SSL": 0.8},
            "absent_adequate": {"H_HP": 0.1, "H_SSL": -0.2},
        },
    },
    "slit_like_serration": {
        "H_HP|H_SSL": {
            "present": {"H_HP": -0.3, "H_SSL": -0.2},
            "absent_adequate": {"H_HP": 0.1, "H_SSL": 0.1},
        },
        "H_HP|H_TSA": {
            "present": {"H_HP": -0.3, "H_TSA": 1.0},
            "absent_adequate": {"H_HP": 0.1, "H_TSA": -0.8},
        },
        "H_SSL|H_TSA": {
            "present": {"H_SSL": -0.2, "H_TSA": 1.0},
            "absent_adequate": {"H_SSL": 0.1, "H_TSA": -0.8},
        },
    },
    "ectopic_crypt_formation": {
        "H_HP|H_SSL": {
            "present": {"H_HP": -0.6, "H_SSL": -0.35},
            "absent_adequate": {"H_HP": 0.1, "H_SSL": 0.1},
        },
        "H_HP|H_TSA": {
            "present": {"H_HP": -0.6, "H_TSA": 0.7},
            "absent_adequate": {"H_HP": 0.1, "H_TSA": -0.5},
        },
        "H_SSL|H_TSA": {
            "present": {"H_SSL": -0.35, "H_TSA": 0.7},
            "absent_adequate": {"H_SSL": 0.1, "H_TSA": -0.5},
        },
    },
    "cytoplasmic_eosinophilia": {
        "H_SSL|H_TSA": {
            "present": {"H_SSL": 0.0, "H_TSA": 0.55},
            "absent_adequate": {"H_SSL": 0.0, "H_TSA": -0.25},
        },
    },
    "pencillate_nuclei": {
        "H_SSL|H_TSA": {
            "present": {"H_SSL": 0.0, "H_TSA": 0.55},
            "absent_adequate": {"H_SSL": 0.0, "H_TSA": -0.25},
        },
    },
    "villous_component_present": {
        "H_TA|H_TVA": {
            "present": {"H_TA": -0.9, "H_TVA": 1.0},
            "absent_adequate": {"H_TA": 0.7, "H_TVA": -0.8},
        },
    },
    "tubular_villous_mixing": {
        "H_TA|H_TVA": {
            "present": {"H_TA": -0.7, "H_TVA": 0.8},
            "absent_adequate": {"H_TA": 0.3, "H_TVA": -0.5},
        },
    },
    "substantial_villous_component": {
        "H_TA|H_TVA": {
            "present": {"H_TA": -0.8, "H_TVA": 0.9},
            "absent_adequate": {"H_TA": 0.6, "H_TVA": -0.7},
        },
    },
    "villous_architecture": {
        "H_TA|H_TVA": {
            "present": {"H_TA": -0.6, "H_TVA": 0.7},
            "absent_adequate": {"H_TA": 0.2, "H_TVA": -0.4},
        },
    },
    "reactive_regenerative_change": {
        "H_INFLAMMATORY|H_SSL": {
            "present": {"H_INFLAMMATORY": 0.9, "H_SSL": -0.2},
            "absent_adequate": {"H_INFLAMMATORY": -0.6, "H_SSL": 0.1},
        },
        "H_INFLAMMATORY|H_TA": {
            "present": {"H_INFLAMMATORY": 0.9, "H_TA": -0.2},
            "absent_adequate": {"H_INFLAMMATORY": -0.6, "H_TA": 0.1},
        },
    },
    "adenomatous_architecture_absent": {
        "H_INFLAMMATORY|H_TA": {
            "present": {"H_INFLAMMATORY": 0.7, "H_TA": -0.8},
            "absent_adequate": {"H_INFLAMMATORY": -0.5, "H_TA": 0.4},
        },
    },
    "serrated_architecture_absent": {
        "H_INFLAMMATORY|H_SSL": {
            "present": {"H_INFLAMMATORY": 0.6, "H_SSL": -0.8},
            "absent_adequate": {"H_INFLAMMATORY": -0.4, "H_SSL": 0.2},
        },
    },
}


_DEFAULT_KNOWLEDGE_BASE = {
    "version": "agentflow_kb_v1",
    "evidence_scoring": {
        "initial_evidence_score": 0.0,
        "ranking_transform": "softmax_uncalibrated",
        "default_diagnostic_weight": 0.5,
        "diagnostic_weights_by_role": {
            "required": 1.0,
            "contradictory": 0.75,
            "supportive": 0.5,
        },
        "absence_semantics": {
            "supportive_adequate_absent": "neutral",
            "required_adequate_absent": "oppose",
            "contradictory_adequate_absent": "neutral",
            "uncertain": "uncertain",
            "not_evaluable": "unresolved",
        },
    },
    "feature_profiles": _FEATURE_PROFILE_DATA,
    "pairwise_effects": _PAIRWISE_EFFECT_DATA,
    "hypotheses": [
        {
            "hypothesis_id": "H_SSL",
            "pathway": "serrated",
            "subtype": "ssl",
            "dysplasia_applicability": "class_defining",
            "supporting_evidence": [
                "serrated_architecture",
                "basal_crypt_dilation",
                "serration_to_crypt_base",
                "crypt_branching",
            ],
            "contradictory_evidence": [
                "surface_limited_serration",
                "straight_crypt_bases",
                "ectopic_crypt_formation",
            ],
            "required_evidence": ["basal_crypt_dilation", "serration_to_crypt_base"],
            "discriminative_features": ["serration_to_crypt_base", "basal_crypt_dilation"],
            "final_label_mapping": {"not_supported": "SSL", "supported": "SSLD"},
        },
        {
            "hypothesis_id": "H_HP",
            "pathway": "serrated",
            "subtype": "hp",
            "dysplasia_applicability": "not_class_defining",
            "supporting_evidence": [
                "serrated_architecture",
                "surface_limited_serration",
                "straight_crypt_bases",
            ],
            "contradictory_evidence": ["basal_crypt_dilation", "serration_to_crypt_base"],
            "required_evidence": ["surface_limited_serration", "straight_crypt_bases"],
            "discriminative_features": ["serration_to_crypt_base", "straight_crypt_bases"],
            "final_label_mapping": {"not_supported": "HP", "supported": "HP"},
        },
        {
            "hypothesis_id": "H_TSA",
            "pathway": "serrated",
            "subtype": "tsa",
            "dysplasia_applicability": "class_defining",
            "supporting_evidence": [
                "serrated_architecture",
                "ectopic_crypt_formation",
                "slit_like_serration",
                "villiform_or_filiform_serrated_architecture",
                "cytoplasmic_eosinophilia",
                "pencillate_nuclei",
            ],
            "contradictory_evidence": ["straight_crypt_bases", "pure_tubular_architecture"],
            "required_evidence": ["ectopic_crypt_formation", "slit_like_serration"],
            "discriminative_features": ["ectopic_crypt_formation", "cytoplasmic_eosinophilia"],
            "final_label_mapping": {"not_supported": "TSA", "supported": "TSAD"},
        },
        {
            "hypothesis_id": "H_USA",
            "pathway": "serrated",
            "subtype": "unclassified_serrated_adenoma",
            "dysplasia_applicability": "not_class_defining",
            "supporting_evidence": [
                "serrated_architecture",
                "mixed_serrated_villous_architecture",
                "serrated_villous_colocalization",
            ],
            "contradictory_evidence": ["straight_crypt_bases", "pure_tubular_architecture"],
            "required_evidence": ["mixed_serrated_villous_architecture"],
            "discriminative_features": ["mixed_serrated_villous_architecture"],
            "final_label_mapping": {
                "not_supported": "Unclassified serrated adenoma",
                "supported": "Unclassified serrated adenoma",
            },
        },
        {
            "hypothesis_id": "H_TA",
            "pathway": "conventional_adenoma",
            "subtype": "tubular_adenoma",
            "dysplasia_applicability": "class_defining",
            "supporting_evidence": ["tubular_architecture", "crowded_adenomatous_glands"],
            "contradictory_evidence": ["serration_to_crypt_base", "villous_component_present"],
            "required_evidence": ["tubular_architecture", "crowded_adenomatous_glands"],
            "discriminative_features": ["substantial_villous_component"],
            "final_label_mapping": {"not_supported": "Tubular adenoma", "supported": "TAD"},
        },
        {
            "hypothesis_id": "H_TVA",
            "pathway": "conventional_adenoma",
            "subtype": "tubulovillous_adenoma",
            "dysplasia_applicability": "class_defining",
            "supporting_evidence": [
                "tubular_architecture",
                "villous_architecture",
                "villous_component_present",
                "tubular_villous_mixing",
            ],
            "contradictory_evidence": ["surface_limited_serration"],
            "required_evidence": ["villous_component_present", "tubular_villous_mixing"],
            "discriminative_features": ["villous_component_present", "tubular_villous_mixing"],
            "final_label_mapping": {"not_supported": "Tubulovillous adenoma", "supported": "TVAD"},
        },
        {
            "hypothesis_id": "H_INFLAMMATORY",
            "pathway": "inflammatory",
            "subtype": "inflammatory_reactive",
            "dysplasia_applicability": "not_class_defining",
            "supporting_evidence": [
                "reactive_inflammatory_context",
                "erosion",
                "mixed_inflammation",
                "reactive_regenerative_change",
                "adenomatous_architecture_absent",
                "serrated_architecture_absent",
            ],
            "contradictory_evidence": [
                "serration_to_crypt_base",
                "ectopic_crypt_formation",
                "crowded_adenomatous_glands",
            ],
            "required_evidence": ["reactive_regenerative_change", "adenomatous_architecture_absent"],
            "discriminative_features": [
                "reactive_regenerative_change",
                "adenomatous_architecture_absent",
                "serrated_architecture_absent"
            ],
            "final_label_mapping": {"not_supported": "Inflammatory", "supported": "Inflammatory"},
        },
    ],
    "questions": [
        {
            "question_id": "Q_SSL_HP_CRYPT_BASE",
            "target_feature": "serration_to_crypt_base",
            "question": "Does serration extend to the crypt base, with basal crypt distortion or dilation?",
            "discriminates": ["ssl", "hp"],
            "expected_effect": {"present": "supports_ssl", "absent_in_adequate_roi": "supports_hp"},
            "reviewer_id": "SerratedArchitectureReviewer",
            "task_profile": "ssl_hp_discrimination",
            "allowed_scales": [5.0, 10.0],
            "priority": 1.0,
        },
        {
            "question_id": "Q_TSA_SIGNATURE",
            "target_feature": "ectopic_crypt_formation",
            "question": "Is ectopic crypt formation or another TSA-specific architecture present?",
            "discriminates": ["tsa", "ssl", "hp", "unclassified_serrated_adenoma"],
            "expected_effect": {"present": "supports_tsa", "absent_in_adequate_roi": "opposes_tsa"},
            "reviewer_id": "TSAReviewer",
            "task_profile": "tsa_architecture",
            "allowed_scales": [5.0, 10.0],
            "priority": 0.9,
        },
        {
            "question_id": "Q_CONVENTIONAL_VILLOUS",
            "target_feature": "villous_component_present",
            "question": "Is a substantial villous component present in this representative architecture ROI?",
            "discriminates": ["tubular_adenoma", "tubulovillous_adenoma"],
            "expected_effect": {"present": "supports_tubulovillous", "absent_in_adequate_roi": "supports_tubular"},
            "reviewer_id": "ConventionalArchitectureReviewer",
            "task_profile": "tubular_villous_resolution",
            "allowed_scales": [5.0, 10.0],
            "priority": 0.9,
        },
        {
            "question_id": "Q_INFLAMMATORY_MIMIC",
            "target_feature": "reactive_regenerative_change",
            "question": "Are the epithelial changes reactive/regenerative in an inflammatory context without neoplastic architecture?",
            "discriminates": ["inflammatory_reactive", "ssl", "tubular_adenoma"],
            "expected_effect": {"present": "supports_inflammatory", "absent_in_adequate_roi": "opposes_inflammatory"},
            "reviewer_id": "InflammatoryReactiveReviewer",
            "task_profile": "reactive_mimic_resolution",
            "allowed_scales": [5.0, 10.0],
            "priority": 0.7,
        },
        {
            "question_id": "Q_DYSPLASIA",
            "target_feature": "high_grade_or_definite_dysplasia",
            "question": "Is high-grade or definite dysplasia present in this hotspot?",
            "discriminates": ["dysplasia_supported", "dysplasia_not_supported"],
            "expected_effect": {"present": "supports_dysplasia", "absent_in_adequate_roi": "does_not_support_dysplasia"},
            "reviewer_id": "DysplasiaReviewer",
            "task_profile": "high_grade_dysplasia_assessment",
            "allowed_scales": [20.0],
            "priority": 1.0,
        },
        {
            "question_id": "Q_QUALITY",
            "target_feature": "reviewable_mucosa",
            "question": "Is this ROI sufficiently reviewable for the requested morphology assessment?",
            "discriminates": ["evaluable", "not_evaluable"],
            "expected_effect": {"present": "permits_specialist_review", "absent_in_adequate_roi": "requires_new_roi"},
            "reviewer_id": "QualityMucosaReviewer",
            "task_profile": "overview_evaluability",
            "allowed_scales": [2.5, 5.0],
            "priority": 0.6,
        },
    ],
    "label_names": {
        "SSL": "Sessile serrated lesion",
        "SSLD": "Sessile serrated lesion with high-grade/definite dysplasia",
        "HP": "Hyperplastic polyp",
        "TSA": "Traditional serrated adenoma",
        "TSAD": "Traditional serrated adenoma with high-grade/definite dysplasia",
        "Unclassified serrated adenoma": "Unclassified serrated adenoma",
        "Tubular adenoma": "Tubular adenoma",
        "TAD": "Tubular adenoma with high-grade/definite dysplasia",
        "Tubulovillous adenoma": "Tubulovillous adenoma",
        "TVAD": "Tubulovillous adenoma with high-grade/definite dysplasia",
        "Inflammatory": "Inflammatory/reactive polyp-like lesion",
    },
    "guidelines": {},
}


_DEFAULT_ASSESSMENT_RULES = {
    "conventional_architecture_composition": {
        "assessment_type": "COMPOSITIONAL_RATIO",
        "components": ["tubular_architecture", "villous_architecture"],
        "hypothesis_effects": {
            "H_TA": {"measurement": "villous_fraction", "interpretation": "below_tva_threshold", "effect": "supports", "weight": 1.0},
            "H_TVA": {"measurement": "villous_fraction", "interpretation": "within_tva_range", "effect": "supports", "weight": 1.0}
        },
        "minimum_validity": {"lesion_scope": True, "representative_sampling": True, "validated_measurement": True},
        "classification_policy": {"standard": None, "specimen_types": [], "interpretations": {}},
        "screening_effects": {
            "H_TA": {"effect": "supports", "weight": 0.15, "requires_components": ["tubular_architecture"]},
            "H_TVA": {"effect": "supports", "weight": 0.15, "requires_components": ["tubular_architecture", "villous_architecture"]}
        }
    }
}


def direct_diagnosis_knowledge_base():
    """Eleven independent diagnostic identities; no static diagnostic checklist."""
    from .stages.stage1_hypothesis.dsmil import CLASS_TO_HYPOTHESIS
    from .stages.stage2_planning.context import PLANNING_DIAGNOSES
    return KnowledgeBase("direct_11class", tuple(
        HypothesisTemplate(h, "direct_11class", PLANNING_DIAGNOSES[h], "not_applicable",
                           (), (), (), (), {"label": label})
        for label, h in CLASS_TO_HYPOTHESIS.items()), (), {},
        {h: label for label, h in CLASS_TO_HYPOTHESIS.items()})
