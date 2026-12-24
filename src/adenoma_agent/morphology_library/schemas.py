"""Stable data contracts for the morphology prototype and retrieval layers.

The library is a reference source.  These records deliberately contain source
metadata and morphology wording, but never a case-level evidence effect or a
diagnostic decision.  The small dataclasses in this module are intentionally
serialisable so a JSONL pilot can later be indexed by SQLite, FAISS or another
backend without changing the contract.
"""

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


PRIMARY_ORGAN_SCOPES = ("colorectal", "anal_canal")
SECONDARY_ORGAN_SCOPES = ("stomach", "small_intestine", "appendix", "esophagus", "multi-organ", "unknown")
MORPHOLOGY_FEATURES = {
    "H_SSL": ("basal_crypt_dilation", "horizontal_crypt_growth", "serration_to_crypt_base", "crypt_architectural_distortion"),
    "H_HP": ("surface_limited_serration", "straight_crypt_bases"),
    "H_TSA": ("slit_like_serration", "ectopic_crypt_formation", "eosinophilic_cytoplasm", "pencillate_nuclei"),
    "H_USA": ("mixed_serrated_villous_architecture", "serrated_villous_colocalization"),
    "H_TA": ("tubular_architecture", "crowded_adenomatous_glands"),
    "H_TVA": ("villous_component_present", "tubular_villous_mixing", "villous_component_extent"),
    "H_INFLAMMATORY": ("reactive_regenerative_change", "adenomatous_architecture_absent", "serrated_architecture_absent"),
}
DYSPLASIA_FEATURES = (
    "high_grade_focus", "high_grade_or_definite_dysplasia", "cribriform_or_back_to_back_glands",
    "glandular_budding", "luminal_papillary_tufting", "loss_of_polarity",
    "marked_nuclear_atypia", "brisk_mitotic_activity",
)
DYSPLASIA_HARD_NEGATIVE_STATES = ("low_grade", "indefinite", "reactive", "reactive_or_artifact", "crush", "cautery", "poor_orientation", "not_evaluable")
D_SUFFIX_MAP = {"H_SSL": "SSLD", "H_TSA": "TSAD", "H_TA": "TAD", "H_TVA": "TVAD"}
MORPHOLOGY_HYPOTHESES = tuple(MORPHOLOGY_FEATURES)
FEATURE_REGISTRY = MORPHOLOGY_FEATURES
DYSPLASIA_REGISTRY = DYSPLASIA_FEATURES

# Backwards-compatible names emitted by the first extraction pilot.  They are
# accepted on input but canonical records always use the names in the plan.
FEATURE_ALIASES = {
    "cytoplasmic_eosinophilia": "eosinophilic_cytoplasm",
    "villous_architecture": "villous_component_present",
    "villous_component": "villous_component_present",
    "reactive_inflammatory_context": "reactive_regenerative_change",
    "villous_component_extent_estimate": "villous_component_extent",
}


def canonical_feature_id(value: Any) -> str:
    value = str(value or "").strip()
    return FEATURE_ALIASES.get(value, value)


def canonical_feature_ids(values: Iterable[Any]) -> Tuple[str, ...]:
    return tuple(dict.fromkeys(canonical_feature_id(value) for value in _tuple_values(values) if str(value or "").strip()))


def _tuple_values(value: Any) -> Tuple[Any, ...]:
    if value is None:
        return tuple()
    if isinstance(value, str):
        return (value,)
    return tuple(value)


def is_primary_scope(organ_scope: str, secondary_reference: bool = False) -> bool:
    return str(organ_scope or "") in PRIMARY_ORGAN_SCOPES and not bool(secondary_reference)


@dataclass(frozen=True)
class PrototypeCard:
    prototype_id: str
    feature_id: str
    axis: str
    polarity: str
    organ_scope: str
    site_scope: str = ""
    scale: Any = "unknown"
    stain: Tuple[str, ...] = field(default_factory=tuple)
    image_path: str = ""
    image_sha256: str = ""
    caption_text: str = ""
    source_book: str = ""
    edition: str = ""
    pdf_page: Optional[int] = None
    printed_page: Optional[int] = None
    figure_id: str = ""
    quality_score: float = 0.0
    expert_verified: bool = False
    embedding_ref: Optional[str] = None
    hard_negative_for: Tuple[str, ...] = field(default_factory=tuple)
    source_terms: Tuple[str, ...] = field(default_factory=tuple)
    hypothesis_pair: Tuple[str, ...] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    reference_index: str = "primary"

    def __post_init__(self):
        if not self.prototype_id or not self.feature_id:
            raise ValueError("prototype_id and feature_id are required")
        object.__setattr__(self, "feature_id", canonical_feature_id(self.feature_id))
        if self.axis not in ("morphology", "dysplasia"):
            raise ValueError("axis must be morphology or dysplasia")
        allowed_polarities = ("canonical", "positive", "hard-negative", "hard_negative", "negative")
        if self.polarity not in allowed_polarities:
            raise ValueError("invalid prototype polarity")
        reference_index = self.reference_index
        if reference_index == "primary" and self.organ_scope not in ("colorectal", "anal_canal"):
            reference_index = "secondary"
        if reference_index not in ("primary", "secondary"):
            raise ValueError("invalid reference_index")
        object.__setattr__(self, "reference_index", reference_index)
        if self.axis == "morphology" and self.feature_id not in set(sum((list(v) for v in MORPHOLOGY_FEATURES.values()), [])):
            raise ValueError("unknown morphology feature: {}".format(self.feature_id))
        if self.axis == "dysplasia" and self.feature_id not in DYSPLASIA_FEATURES:
            raise ValueError("unknown dysplasia feature: {}".format(self.feature_id))
        quality_score = float(self.quality_score or 0.0)
        if not math.isfinite(quality_score) or quality_score < 0 or quality_score > 1:
            raise ValueError("quality_score must be between 0 and 1")
        object.__setattr__(self, "quality_score", quality_score)
        object.__setattr__(self, "stain", tuple(str(x) for x in _tuple_values(self.stain)))
        object.__setattr__(self, "source_terms", tuple(str(x) for x in _tuple_values(self.source_terms)))
        object.__setattr__(self, "hard_negative_for", tuple(str(x) for x in _tuple_values(self.hard_negative_for)))
        object.__setattr__(self, "hypothesis_pair", tuple(str(x) for x in _tuple_values(self.hypothesis_pair)))
        if self.polarity in ("hard-negative", "hard_negative", "negative") and not self.hard_negative_for:
            raise ValueError("hard-negative prototypes require hard_negative_for")
        object.__setattr__(self, "metadata", dict(self.metadata or {}))

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        for key in ("stain", "source_terms", "hard_negative_for", "hypothesis_pair"):
            payload[key] = list(payload[key])
        payload["metadata"] = dict(self.metadata)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PrototypeCard":
        payload = dict(data)
        if "prototype_id" not in payload:
            payload["prototype_id"] = payload.get("asset_id") or payload.get("card_id") or ""
        if "feature_id" not in payload:
            values = payload.get("feature_ids") or payload.get("normalized_entities") or ()
            if isinstance(values, str):
                values = (values,)
            payload["feature_id"] = next((value for value in values if not str(value).startswith("H_")), next(iter(values), ""))
        payload.setdefault("axis", "dysplasia" if payload.get("task_axis") == "dysplasia" else "morphology")
        payload.setdefault("polarity", "positive")
        payload.setdefault("organ_scope", "unknown")
        payload.setdefault("reference_index", "secondary" if payload.get("secondary_reference") or payload.get("organ_scope") not in ("colorectal", "anal_canal") else "primary")
        if "source_book" not in payload:
            payload["source_book"] = payload.pop("document_id", "")
        if "figure_id" not in payload:
            payload["figure_id"] = payload.pop("figure_label", "")
        if "scale" not in payload:
            payload["scale"] = payload.pop("magnification", "unknown")
        payload["stain"] = _tuple_values(payload.get("stain"))
        payload["source_terms"] = _tuple_values(payload.get("source_terms"))
        payload["hard_negative_for"] = _tuple_values(payload.get("hard_negative_for"))
        payload["hypothesis_pair"] = _tuple_values(payload.get("hypothesis_pair"))
        allowed = {"prototype_id", "feature_id", "axis", "polarity", "organ_scope", "site_scope", "scale", "stain", "image_path", "image_sha256", "caption_text", "source_book", "edition", "pdf_page", "printed_page", "figure_id", "quality_score", "expert_verified", "embedding_ref", "hard_negative_for", "source_terms", "hypothesis_pair", "metadata", "reference_index"}
        extra = {key: value for key, value in payload.items() if key not in allowed}
        if extra:
            metadata = dict(payload.get("metadata") or {}); metadata.update(extra); payload["metadata"] = metadata
        return cls(**{key: value for key, value in payload.items() if key in allowed})


@dataclass(frozen=True)
class MorphologyQuery:
    organ_scope: str = "colorectal"
    task_axis: str = "morphology"
    hypothesis_pair: Tuple[str, ...] = field(default_factory=tuple)
    feature_ids: Tuple[str, ...] = field(default_factory=tuple)
    allowed_scales: Tuple[Any, ...] = field(default_factory=tuple)
    target_roi: Mapping[str, Any] = field(default_factory=dict)
    text: str = ""
    query_image: Optional[str] = None
    dysplasia_axis: Optional[str] = None
    include_secondary: bool = False

    def __post_init__(self):
        if self.task_axis not in ("morphology", "dysplasia", "quality", "artifact"):
            raise ValueError("invalid task_axis")
        object.__setattr__(self, "hypothesis_pair", tuple(str(x) for x in _tuple_values(self.hypothesis_pair)))
        object.__setattr__(self, "feature_ids", canonical_feature_ids(self.feature_ids))
        object.__setattr__(self, "allowed_scales", _tuple_values(self.allowed_scales))
        object.__setattr__(self, "target_roi", dict(self.target_roi or {}))

    @classmethod
    def from_value(cls, value: Any = None, **kwargs) -> "MorphologyQuery":
        if isinstance(value, cls):
            if kwargs:
                payload = value.to_dict(); payload.update(kwargs); return cls.from_value(payload)
            return value
        if isinstance(value, Mapping):
            payload = dict(value); payload.update(kwargs)
            return cls(**payload)
        if value is None:
            return cls(**kwargs)
        return cls(text=str(value), **kwargs)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        for key in ("hypothesis_pair", "feature_ids", "allowed_scales"):
            payload[key] = list(payload[key])
        payload["target_roi"] = dict(self.target_roi)
        return payload


@dataclass(frozen=True)
class ReferenceItem:
    prototype_id: str
    image_path: str = ""
    caption_text: str = ""
    matched_features: Tuple[str, ...] = field(default_factory=tuple)
    score: float = 0.0
    scale: Any = "unknown"
    stain: Tuple[str, ...] = field(default_factory=tuple)
    source_book: str = ""
    edition: str = ""
    pdf_page: Optional[int] = None
    printed_page: Optional[int] = None
    figure_id: str = ""
    observation_target: str = ""
    index_version: str = "morphology_index_v1"
    embedding_version: str = "baseline_v1"
    public_context: Mapping[str, Any] = field(default_factory=dict)
    audit_provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "matched_features", canonical_feature_ids(self.matched_features))
        object.__setattr__(self, "stain", tuple(str(x) for x in _tuple_values(self.stain)))
        object.__setattr__(self, "public_context", dict(self.public_context or {}))
        object.__setattr__(self, "audit_provenance", dict(self.audit_provenance or {}))
        score = float(self.score)
        if not math.isfinite(score):
            raise ValueError("score must be finite")
        object.__setattr__(self, "score", score)

    def to_dict(self, include_audit: bool = False) -> Dict[str, Any]:
        payload = asdict(self)
        payload["matched_features"] = list(self.matched_features)
        payload["stain"] = list(self.stain)
        payload["public_context"] = dict(self.public_context)
        if not include_audit:
            payload.pop("audit_provenance", None)
        return payload


@dataclass(frozen=True)
class ReferenceBundle:
    query: MorphologyQuery
    items: Tuple[ReferenceItem, ...] = field(default_factory=tuple)
    index_version: str = "morphology_index_v1"
    embedding_version: str = "baseline_v1"
    provenance: Mapping[str, Any] = field(default_factory=dict)
    limitations: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self):
        object.__setattr__(self, "query", MorphologyQuery.from_value(self.query))
        object.__setattr__(self, "items", tuple(item if isinstance(item, ReferenceItem) else ReferenceItem(**dict(item)) for item in self.items))
        object.__setattr__(self, "provenance", dict(self.provenance or {}))
        object.__setattr__(self, "limitations", tuple(str(x) for x in self.limitations))

    @property
    def references(self):
        return self.items

    @property
    def empty(self):
        return not self.items

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        return iter(self.items)

    def to_dict(self, include_audit: bool = False) -> Dict[str, Any]:
        return {"schema_version": "morphology_reference_bundle_v1", "query": self.query.to_dict(), "items": [item.to_dict(include_audit=include_audit) for item in self.items], "index_version": self.index_version, "embedding_version": self.embedding_version, "provenance": dict(self.provenance), "limitations": list(self.limitations)}

    def to_reviewer_context(self) -> Dict[str, Any]:
        # Candidate labels and pairwise ranking inputs stay in private
        # provenance.  The reviewer sees only the neutral observation target.
        return {"schema_version": "morphology_reference_bundle_v1", "items": [item.to_dict(include_audit=False) for item in self.items], "query": {"organ_scope": self.query.organ_scope, "task_axis": self.query.task_axis, "feature_ids": list(self.query.feature_ids), "allowed_scales": list(self.query.allowed_scales), "target_roi": dict(self.query.target_roi)}, "index_version": self.index_version, "embedding_version": self.embedding_version, "limitations": list(self.limitations)}


def dumps(value: Any, **kwargs) -> str:
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    return json.dumps(value, ensure_ascii=False, sort_keys=True, **kwargs)


SearchQuery = MorphologyQuery
Reference = ReferenceItem
