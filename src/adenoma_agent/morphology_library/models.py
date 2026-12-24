"""Core, serialisable data models for the morphology library.

The models intentionally use stdlib dataclasses so the extraction pipeline can run in
minimal environments.  They are records, rather than diagnostic conclusions.
"""
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


ORGAN_SCOPES = {"colorectal", "stomach", "small_intestine", "appendix", "anal_canal", "esophagus", "multi-organ", "unknown"}
TASK_AXES = {"morphology", "dysplasia", "quality", "artifact"}
DYSPLASIA_AXES = {"none", "indefinite", "low_grade", "high_grade_or_definite", "conflicting"}
QUALITY_STATUSES = {"pending", "verified", "rejected"}
RIGHTS_STATUSES = {"internal_research", "licensed", "unknown"}
REFERENCE_INDEXES = {"primary", "secondary"}
OBSERVATION_TYPES = {"supportive", "contradictory", "differential", "normal", "artifact"}
ANNOTATION_STATUSES = {"machine_draft", "expert_verified"}
DYSPLASIA_CAPABLE_HYPOTHESES = {"H_SSL", "H_TSA", "H_TA", "H_TVA"}
D_SUFFIX_MAP = {"H_SSL": "SSLD", "H_TSA": "TSAD", "H_TA": "TAD", "H_TVA": "TVAD"}
MORPHOLOGY_FEATURE_REGISTRY = {
    "H_SSL": ("basal_crypt_dilation", "horizontal_crypt_growth", "serration_to_crypt_base", "crypt_architectural_distortion"),
    "H_HP": ("surface_limited_serration", "straight_crypt_bases"),
    "H_TSA": ("slit_like_serration", "ectopic_crypt_formation", "eosinophilic_cytoplasm", "pencillate_nuclei"),
    "H_USA": ("mixed_serrated_villous_architecture", "serrated_villous_colocalization"),
    "H_TA": ("tubular_architecture", "crowded_adenomatous_glands"),
    "H_TVA": ("villous_component_present", "tubular_villous_mixing", "villous_component_extent"),
    "H_INFLAMMATORY": ("reactive_regenerative_change", "adenomatous_architecture_absent", "serrated_architecture_absent"),
}
DYSPLASIA_FEATURE_REGISTRY = (
    "high_grade_focus", "high_grade_or_definite_dysplasia", "cribriform_or_back_to_back_glands",
    "glandular_budding", "luminal_papillary_tufting", "loss_of_polarity",
    "marked_nuclear_atypia", "brisk_mitotic_activity",
)


def _as_dict(value: Any) -> Dict[str, Any]:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return asdict(value)


@dataclass
class SourceDocument:
    document_id: str
    title: str
    edition: str
    year: int
    publisher: str
    source_path: str
    sha256: str
    page_count: int
    text_extraction_status: str = "native_text"
    image_extraction_status: str = "embedded"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.document_id or not self.title:
            raise ValueError("document_id and title are required")
        if self.year < 0 or self.page_count < 0:
            raise ValueError("year and page_count must be non-negative")
        if self.text_extraction_status not in {"native_text", "ocr", "mixed"}:
            raise ValueError("invalid text_extraction_status")
        if self.image_extraction_status not in {"embedded", "rendered", "mixed"}:
            raise ValueError("invalid image_extraction_status")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SourceDocument":
        known = {"document_id", "title", "edition", "year", "publisher", "source_path", "sha256", "page_count", "text_extraction_status", "image_extraction_status", "metadata"}
        payload = {key: value for key, value in data.items() if key in known}
        extra = {key: value for key, value in data.items() if key not in known}
        if extra:
            payload["metadata"] = dict(payload.get("metadata") or {})
            payload["metadata"].update(extra)
        return cls(**payload)


@dataclass
class FigureAsset:
    asset_id: str
    document_id: str
    pdf_page: int
    printed_page: Optional[int]
    chapter: str
    figure_label: str
    panel_label: Optional[str]
    image_path: str
    image_sha256: str
    source_bbox: Optional[Sequence[Optional[float]]]
    # Bounding box of the text block used as the figure caption.  Keeping this
    # separate from ``source_bbox`` makes image-to-caption binding auditable and
    # allows a reviewer to inspect false spatial matches without re-running PDF
    # extraction.
    caption_bbox: Optional[Sequence[Optional[float]]] = None
    caption_binding_score: float = 0.0
    caption_binding_method: str = "unresolved"
    magnification: str = "unknown"
    stain: List[str] = field(default_factory=list)
    caption_text: str = ""
    nearby_text: str = ""
    source_terms: List[str] = field(default_factory=list)
    normalized_entities: List[str] = field(default_factory=list)
    differential_entities: List[str] = field(default_factory=list)
    organ_scope: str = "colorectal"
    site_scope: str = ""
    task_axis: str = "morphology"
    dysplasia_axis: str = "none"
    dysplasia_feature_ids: List[str] = field(default_factory=list)
    parent_context_asset_ids: List[str] = field(default_factory=list)
    quality_status: str = "pending"
    rights_status: str = "unknown"
    duplicate_of: Optional[str] = None
    preferred_asset_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    reference_index: str = "primary"

    def __post_init__(self) -> None:
        if self.pdf_page < 1:
            raise ValueError("pdf_page must be >= 1")
        if self.printed_page is not None and self.printed_page < 0:
            raise ValueError("printed_page must be non-negative")
        if self.source_bbox is not None and len(self.source_bbox) != 4:
            raise ValueError("source_bbox must contain four coordinates")
        if self.caption_bbox is not None and len(self.caption_bbox) != 4:
            raise ValueError("caption_bbox must contain four coordinates")
        if not 0.0 <= float(self.caption_binding_score) <= 1.0:
            raise ValueError("caption_binding_score must be between 0 and 1")
        if self.organ_scope not in ORGAN_SCOPES:
            raise ValueError("invalid organ_scope")
        if self.task_axis not in TASK_AXES:
            raise ValueError("invalid task_axis")
        if self.dysplasia_axis not in DYSPLASIA_AXES:
            raise ValueError("invalid dysplasia_axis")
        if self.quality_status not in QUALITY_STATUSES or self.rights_status not in RIGHTS_STATUSES:
            raise ValueError("invalid quality_status or rights_status")
        reference_index = self.reference_index
        if reference_index == "primary" and self.organ_scope not in {"colorectal", "anal_canal"}:
            reference_index = "secondary"
        if reference_index not in REFERENCE_INDEXES:
            raise ValueError("invalid reference_index")
        self.reference_index = reference_index
        if self.dysplasia_axis == "none" and self.dysplasia_feature_ids:
            raise ValueError("dysplasia features require a non-none dysplasia_axis")

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result["source_bbox"] = list(self.source_bbox) if self.source_bbox is not None else None
        result["caption_bbox"] = list(self.caption_bbox) if self.caption_bbox is not None else None
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FigureAsset":
        payload = dict(data)
        bbox = payload.get("source_bbox")
        payload["source_bbox"] = tuple(bbox) if bbox is not None else None
        caption_bbox = payload.get("caption_bbox")
        payload["caption_bbox"] = tuple(caption_bbox) if caption_bbox is not None else None
        return cls(**payload)


@dataclass
class MorphologyEvidenceCard:
    card_id: str
    asset_ids: List[str]
    hypothesis_ids: List[str]
    feature_ids: List[str]
    organ_scope: str
    task_axis: str
    dysplasia_axis: str = "none"
    dysplasia_feature_ids: List[str] = field(default_factory=list)
    observation_type: str = "supportive"
    morphology_summary: str = ""
    discriminator_question: str = ""
    adequacy_requirements: List[str] = field(default_factory=list)
    scale_requirements: List[float] = field(default_factory=list)
    source_refs: List[str] = field(default_factory=list)
    annotation_status: str = "machine_draft"
    metadata: Dict[str, Any] = field(default_factory=dict)
    dysplasia_primary_scale: Optional[float] = None
    parent_context_scale: Optional[float] = None
    d_suffix_supported: bool = False

    def __post_init__(self) -> None:
        if not self.card_id or not self.asset_ids:
            raise ValueError("card_id and at least one asset_id are required")
        if self.organ_scope not in ORGAN_SCOPES:
            raise ValueError("invalid organ_scope")
        if self.task_axis not in TASK_AXES or self.dysplasia_axis not in DYSPLASIA_AXES:
            raise ValueError("invalid task_axis or dysplasia_axis")
        if self.observation_type not in OBSERVATION_TYPES:
            raise ValueError("invalid observation_type")
        if self.annotation_status not in ANNOTATION_STATUSES:
            raise ValueError("invalid annotation_status")
        if any(scale <= 0 for scale in self.scale_requirements):
            raise ValueError("scale requirements must be positive")
        if self.dysplasia_axis == "none" and self.dysplasia_feature_ids:
            raise ValueError("dysplasia features require a non-none dysplasia_axis")
        unknown_dysplasia = set(self.dysplasia_feature_ids).difference(DYSPLASIA_FEATURE_REGISTRY)
        if unknown_dysplasia:
            raise ValueError("unknown dysplasia feature(s): {}".format(", ".join(sorted(unknown_dysplasia))))
        if self.dysplasia_axis == "high_grade_or_definite" and (
            not self.hypothesis_ids
            or any(hypothesis not in DYSPLASIA_CAPABLE_HYPOTHESES for hypothesis in self.hypothesis_ids)
        ):
            raise ValueError("HP/USA/inflammatory hypotheses cannot support a D-suffix; use conflicting")
        if self.d_suffix_supported and self.dysplasia_axis != "high_grade_or_definite":
            raise ValueError("only high-grade/definite dysplasia can support a D-suffix")
        if self.dysplasia_primary_scale is not None and float(self.dysplasia_primary_scale) != 20.0:
            raise ValueError("dysplasia primary scale must be 20x")
        if self.parent_context_scale is not None and float(self.parent_context_scale) != 10.0:
            raise ValueError("dysplasia parent context scale must be 10x")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MorphologyEvidenceCard":
        return cls(**data)
