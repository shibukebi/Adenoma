"""Data and retrieval layer for the digestive pathology morphology library."""

from .models import FigureAsset, MorphologyEvidenceCard, SourceDocument
from .terminology import DEFAULT_TERMINOLOGY, TerminologyMap
from .dedup import annotate_page_version_duplicates, deduplicate_assets
from .agentflow_adapter import MorphologyLibraryAdapter, MorphologyRetrievalUnavailable
from .context import MorphologyContextBundle, MorphologyContextItem
from .provenance import MorphologyRetrievalProvenance, MorphologySourceProvenance
from .image_retrieval import image_descriptor, search_hybrid, search_image
from .review_queue import build_review_queue
from .text_embedding import search_text_embedding, text_descriptor
from .audit import audit_asset, audit_assets
from .dysplasia import d_suffix_for, morphology_dysplasia_conflict
from .schemas import (
    DYSPLASIA_FEATURES, D_SUFFIX_MAP, MORPHOLOGY_FEATURES, FEATURE_REGISTRY, DYSPLASIA_REGISTRY, MorphologyQuery,
    PrototypeCard, ReferenceBundle, ReferenceItem,
)
from .cards import build_prototype_bank, load_prototype_cards, write_prototype_cards
from .retriever import MorphologyLibraryRetriever

__all__ = [
    "SourceDocument", "FigureAsset", "MorphologyEvidenceCard",
    "TerminologyMap", "DEFAULT_TERMINOLOGY", "deduplicate_assets", "annotate_page_version_duplicates",
    "MorphologyLibraryAdapter", "MorphologyRetrievalUnavailable",
    "MorphologyContextBundle", "MorphologyContextItem",
    "MorphologyRetrievalProvenance", "MorphologySourceProvenance",
    "image_descriptor", "search_image", "search_hybrid",
    "build_review_queue",
    "text_descriptor", "search_text_embedding",
    "audit_asset", "audit_assets",
    "PrototypeCard", "ReferenceItem", "ReferenceBundle", "MorphologyQuery",
    "MORPHOLOGY_FEATURES", "DYSPLASIA_FEATURES", "FEATURE_REGISTRY", "DYSPLASIA_REGISTRY", "D_SUFFIX_MAP",
    "MorphologyLibraryRetriever", "build_prototype_bank", "load_prototype_cards", "write_prototype_cards",
    "d_suffix_for", "morphology_dysplasia_conflict",
]
