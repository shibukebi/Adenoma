"""Terminology preservation and expansion for morphology retrieval."""
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple


def _key(term: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", term.casefold()).strip()


@dataclass
class TerminologyMap:
    """Map source wording to stable internal entities while retaining provenance.

    ``source_terms`` should always be stored on a FigureAsset.  This map only provides
    canonical entities and query expansion; it never rewrites the source wording.
    """
    aliases: Dict[str, Tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized: Dict[str, Tuple[str, ...]] = {}
        for canonical, values in self.aliases.items():
            terms = tuple(dict.fromkeys((canonical, *values)))
            normalized[canonical] = terms
        self.aliases = normalized
        self._lookup: Dict[str, str] = {
            _key(term): canonical for canonical, values in self.aliases.items() for term in values
        }

    def normalize(self, term: str) -> str:
        """Return canonical entity/hypothesis ID, or the cleaned original term."""
        if not isinstance(term, str) or not term.strip():
            return ""
        return self._lookup.get(_key(term), term.strip())

    def map_terms(self, terms: Iterable[str]) -> List[str]:
        """Map and deduplicate terms while preserving first-seen order."""
        result: List[str] = []
        seen: Set[str] = set()
        for term in terms:
            canonical = self.normalize(term)
            if canonical and canonical not in seen:
                result.append(canonical)
                seen.add(canonical)
        return result

    def expand(self, query: str) -> List[str]:
        """Return query plus known aliases for canonical terms mentioned in it."""
        result = [query]
        q = _key(query)
        for canonical, aliases in self.aliases.items():
            if _key(canonical) in q or any(_key(alias) in q for alias in aliases):
                result.extend(alias for alias in aliases if alias not in result)
        return result

    def aliases_for(self, canonical: str) -> Tuple[str, ...]:
        return self.aliases.get(canonical, (canonical,))


DEFAULT_TERMINOLOGY = TerminologyMap({
    "H_SSL": ("SSL", "SSLD", "SSA/P", "sessile serrated lesion", "sessile serrated adenoma", "sessile serrated polyp"),
    "H_HP": ("HP", "hyperplastic polyp", "hyperplastic polyps"),
    "H_TSA": ("TSA", "TSAD", "traditional serrated adenoma"),
    "H_TA": ("TA", "TAD", "tubular adenoma"),
    "H_TVA": ("TVA", "TVAD", "tubulovillous adenoma", "villous adenoma"),
    "H_USA": ("USA", "unclassified serrated adenoma", "mixed serrated-villous lesion", "mixed adenoma-serrated polyp", "mixed adenoma serrated polyp"),
    "H_INFLAMMATORY": ("inflammatory polyp", "inflammatory cloacogenic polyp", "reactive polyp"),
    "basal_crypt_dilation": ("crypt-base dilation", "crypt base dilation", "basal crypt dilation"),
    "horizontal_crypt_growth": ("horizontal crypt growth", "horizontally oriented crypts", "transverse crypts", "duck feet crypts"),
    "serration_to_crypt_base": ("basal serration", "serration to crypt base"),
    "crypt_architectural_distortion": ("crypt architectural distortion", "architectural distortion"),
    "surface_limited_serration": ("superficial serration", "surface-limited serration"),
    "straight_crypt_bases": ("straight crypt bases", "straight crypt base"),
    "slit_like_serration": ("slit-like serration", "slit like serration"),
    "ectopic_crypt_formation": ("ectopic crypts", "ectopic crypt formation"),
    "eosinophilic_cytoplasm": ("eosinophilic cytoplasm", "eosinophilic cells", "cytoplasmic eosinophilia"),
    "pencillate_nuclei": ("pencillate nuclei", "pencil-shaped nuclei"),
    "mixed_serrated_villous_architecture": ("mixed serrated villous architecture", "serrated villous architecture"),
    "serrated_villous_colocalization": ("serrated villous colocalization", "serrated and villous components"),
    "tubular_architecture": ("tubular architecture", "tubular glands"),
    "crowded_adenomatous_glands": ("crowded adenomatous glands", "crowded glands"),
    "villous_component_present": ("villous architecture", "villous component", "villous component present"),
    "tubular_villous_mixing": ("tubular-villous mixing", "tubulovillous mixing"),
    "villous_component_extent": ("villous component extent", "extent of villous component"),
    "high_grade_or_definite_dysplasia": ("high-grade dysplasia", "high grade dysplasia", "definite dysplasia"),
    "reactive_regenerative_change": ("reactive change", "regenerative change", "reactive atypia"),
    "adenomatous_architecture_absent": ("absence of adenomatous architecture", "adenomatous architecture absent"),
    "serrated_architecture_absent": ("absence of serrated architecture", "serrated architecture absent"),
    "misplacement": ("epithelial misplacement", "adenoma epithelial misplacement"),
    "high_grade_focus": ("high grade focus", "high-grade focus", "dysplasia hotspot"),
    "cribriform_or_back_to_back_glands": ("cribriform glands", "back-to-back glands", "back to back glands"),
    "glandular_budding": ("glandular budding", "budding glands"),
    "luminal_papillary_tufting": ("luminal papillary tufting", "papillary tufting"),
    "loss_of_polarity": ("loss of polarity", "polarization loss"),
    "marked_nuclear_atypia": ("marked nuclear atypia", "severe nuclear atypia"),
    "brisk_mitotic_activity": ("brisk mitotic activity", "increased mitotic activity"),
})
