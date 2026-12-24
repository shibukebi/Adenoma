"""Reproducible PDF inventory, page text extraction, and pilot asset building.

The library deliberately uses the Poppler command line tools already used by the
repository instead of making a PDF Python dependency mandatory.  PDF files remain
read-only source artifacts; every emitted record contains a source path, PDF page,
and source hash.
"""

import hashlib
import html
import json
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from .models import FigureAsset, MorphologyEvidenceCard
from .manifest import reference_index_kind
from .terminology import DEFAULT_TERMINOLOGY
from .visual_filter import screen_image


ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class PilotRule:
    document_id: str
    required_terms: Tuple[str, ...]
    printed_page_ranges: Tuple[Tuple[int, int], ...] = ()
    organ_scope: str = "colorectal"
    site_scope: str = "colon/rectum"
    priority: str = "P0"


PILOT_RULES: Mapping[str, PilotRule] = {
    "INTESTINAL_PATHOLOGY_ATLAS_2019": PilotRule(
        "INTESTINAL_PATHOLOGY_ATLAS_2019",
        ("epithelial polyp", "hyperplastic polyp", "sessile serrated", "traditional serrated", "tubular adenoma", "tubulovillous", "villous adenoma", "misplacement", "dysplasia"),
        ((1, 14),),
        "colorectal",
        "colon/rectum",
    ),
    "WHO_DIGESTIVE_2019": PilotRule(
        "WHO_DIGESTIVE_2019",
        ("serrated", "hyperplastic polyp", "sessile serrated", "traditional serrated", "conventional adenoma", "tubular adenoma", "tubulovillous", "inflammatory cloacogenic", "dysplasia"),
        ((157, 174), (198, 198)),
        "colorectal",
        "colon/rectum/anal canal",
    ),
    "DIAGNOSTIC_PATHOLOGY_GI_3E": PilotRule(
        "DIAGNOSTIC_PATHOLOGY_GI_3E",
        ("polyp", "hyperplastic polyp", "sessile serrated", "serrated", "adenoma", "pseudoinvasion", "dysplasia", "reactive"),
        ((378, 378), (488, 516), (536, 536)),
        "colorectal",
        "colon/rectum",
    ),
    "DIFFERENTIAL_DIAGNOSES_2015": PilotRule(
        "DIFFERENTIAL_DIAGNOSES_2015",
        ("polyp", "adenoma", "serrated", "reactive", "misplacement", "dysplasia"),
        ((279, 432), (471, 506)),
        "colorectal",
        "colon/anal canal",
    ),
    "DIAGNOSTIC_PATHOLOGY_GI_2E": PilotRule(
        "DIAGNOSTIC_PATHOLOGY_GI_2E",
        ("polyp", "hyperplastic polyp", "sessile serrated", "serrated", "adenoma", "pseudoinvasion", "dysplasia", "reactive"),
        ((378, 378), (462, 511), (536, 536)),
        "colorectal",
        "colon/rectum",
        "P1",
    ),
    "MORSON_DAWSON_2013": PilotRule(
        "MORSON_DAWSON_2013",
        ("polyps and tumour-like lesions", "polyp", "adenoma", "serrated", "dysplasia", "inflammatory"),
        ((647, 720),),
        "colorectal",
        "large intestine",
        "P1",
    ),
    "WHO_DIGESTIVE_2000": PilotRule(
        "WHO_DIGESTIVE_2000",
        ("polyp", "adenoma", "serrated", "dysplasia", "hyperplastic"),
        (),
        "unknown",
        "digestive system",
        "P2",
    ),
}

P0_DOCUMENT_IDS = (
    "INTESTINAL_PATHOLOGY_ATLAS_2019",
    "WHO_DIGESTIVE_2019",
    "DIAGNOSTIC_PATHOLOGY_GI_3E",
    "DIFFERENTIAL_DIAGNOSES_2015",
)


PILOT_CARD_FEATURES: Mapping[str, Tuple[str, ...]] = {
    "H_SSL": ("serration_to_crypt_base", "basal_crypt_dilation", "horizontal_crypt_growth", "crypt_architectural_distortion"),
    "H_HP": ("surface_limited_serration", "straight_crypt_bases"),
    "H_TSA": ("slit_like_serration", "ectopic_crypt_formation", "eosinophilic_cytoplasm", "pencillate_nuclei"),
    "H_TA": ("tubular_architecture", "crowded_adenomatous_glands"),
    "H_TVA": ("villous_component_present", "tubular_villous_mixing", "villous_component_extent"),
    "H_USA": ("mixed_serrated_villous_architecture", "serrated_villous_colocalization"),
    "H_INFLAMMATORY": ("reactive_regenerative_change", "adenomatous_architecture_absent", "serrated_architecture_absent"),
}


def _run(args: Sequence[str], *, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, check=check)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _parse_info(output: str) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for line in output.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        result[key.strip()] = value.strip()
    return result


def pdf_info(path: Path) -> Dict[str, Any]:
    proc = _run(("pdfinfo", str(path)), check=False)
    parsed = _parse_info(proc.stdout)
    pages = int(parsed.get("Pages", "0") or 0)
    encrypted = parsed.get("Encrypted", "no").lower().startswith("yes")
    return {
        "pages": pages,
        "pdf_version": parsed.get("PDF version", "unknown"),
        "encrypted": encrypted,
        "page_size": parsed.get("Page size", "unknown"),
        "title": parsed.get("Title", ""),
        "author": parsed.get("Author", ""),
        "creation_date": parsed.get("CreationDate", ""),
        "pdfinfo_returncode": proc.returncode,
        "pdfinfo_stderr": proc.stderr[-1000:],
    }


def pdf_image_stats(path: Path) -> Dict[str, Any]:
    proc = _run(("pdfimages", "-list", str(path)), check=False)
    rows: List[Dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line or line.startswith("page") or line.startswith("---") or line.startswith("Syntax"):
            continue
        fields = line.split()
        if len(fields) < 5 or not fields[0].isdigit() or not fields[1].isdigit():
            continue
        try:
            rows.append({"page": int(fields[0]), "image": int(fields[1]), "width": int(fields[3]), "height": int(fields[4])})
        except (TypeError, ValueError):
            continue
    return {
        "image_object_count": len(rows),
        "pages_with_images": sorted({row["page"] for row in rows}),
        "image_stats_returncode": proc.returncode,
        "image_stats_stderr": proc.stderr[-1000:],
    }


def split_pages(text: str) -> List[str]:
    # pdftotext emits form-feed page boundaries. Keep an empty page so page numbers
    # remain stable for books with image-only pages, but do not treat the common
    # trailing form-feed as an extra PDF page.
    pages = text.replace("\r\n", "\n").replace("\r", "\n").split("\f")
    if len(pages) > 1 and not pages[-1].strip():
        pages.pop()
    return pages


def extract_pages(
    path: Path, *, layout: bool = True, expected_pages: Optional[int] = None
) -> Tuple[List[str], str, str]:
    with tempfile.NamedTemporaryFile(prefix="morphology_pdf_", suffix=".txt") as handle:
        args = ["pdftotext"]
        if layout:
            args.append("-layout")
        args.extend(["-enc", "UTF-8", str(path), handle.name])
        proc = _run(args, check=False)
        if proc.returncode != 0:
            return [], "unavailable", proc.stderr[-1000:]
        text = Path(handle.name).read_text(encoding="utf-8", errors="replace")
    pages = split_pages(text)
    if expected_pages is not None and expected_pages > 0:
        # pdfinfo is authoritative. pdftotext can emit a synthetic trailing
        # form-feed or omit image-only pages, so normalize before page indexing.
        if len(pages) > expected_pages:
            pages = pages[:expected_pages]
        elif len(pages) < expected_pages:
            pages.extend([""] * (expected_pages - len(pages)))
    nonempty = sum(bool(page.strip()) for page in pages)
    status = "native_text" if nonempty == len(pages) else ("mixed" if nonempty else "ocr")
    return pages, status, ""


def _printed_page(text: str) -> Tuple[Optional[int], float, str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    candidates: List[Tuple[int, float]] = []
    for offset, line in enumerate(lines[-15:]):
        match = re.fullmatch(r"(?:page\s*)?(\d{1,4})", line, flags=re.I)
        if match:
            candidates.append((int(match.group(1)), 0.95 - offset * 0.02))
    if candidates:
        return candidates[-1][0], candidates[-1][1], "footer_standalone"
    for line in reversed(lines[-25:]):
        match = re.search(r"\b(?:page|p\.)\s*(\d{1,4})\b\s*$", line, flags=re.I)
        if match:
            return int(match.group(1)), 0.85, "footer_page_label"
        match = re.search(r"\b(?:indd|chap(?:ter)?[^\s]*)\s+(\d{1,4})[a-z]?\s*$", line, flags=re.I)
        if match:
            return int(match.group(1)), 0.82, "footer_source_marker"
        if re.search(r"colon|rectum|chapter|section|polyps|adenoma", line, flags=re.I):
            match = re.search(r"(?:^|\s)(\d{1,4})\s*$", line)
            if match:
                return int(match.group(1)), 0.75, "footer_chapter_label"
    for line in lines[:12]:
        match = re.match(r"^\s*(\d{1,4})\s+\d+(?:\.\d+)?\s+.*(?:polyps|adenoma)", line, flags=re.I)
        if match:
            return int(match.group(1)), 0.65, "atlas_header"
        match = re.match(r"^\s*(\d{1,4})\s+\d+\s+(?:colon|rectum|rectal|chapter|section)\b", line, flags=re.I)
        if match:
            return int(match.group(1)), 0.78, "chapter_header"
    return None, 0.0, "unresolved"


def _chapter_hint(text: str, previous: str = "") -> str:
    lines = [re.sub(r"\s+", " ", line.strip()) for line in text.splitlines() if line.strip()]
    for line in lines[:12]:
        low = line.casefold()
        if any(token in low for token in ("chapter ", "tumours of", "tumors of", "polyps", "adenoma", "epithelial polyps", "differential diagnosis")):
            if len(line) <= 160:
                return line
    return previous


def _term_hits(text: str) -> Tuple[List[str], List[str], int]:
    low = text.casefold()
    source_terms: List[str] = []
    entities: List[str] = []
    score = 0
    for canonical, aliases in DEFAULT_TERMINOLOGY.aliases.items():
        for alias in aliases:
            if _term_boundary(alias.casefold(), low):
                source_terms.append(alias)
                entities.append(canonical)
                score += 2 if " " in alias or "/" in alias else 1
                break
    # Additional chapter terms are useful for candidate page filtering but are not
    # silently promoted to a diagnosis entity.
    for alias, weight in (("polyp", 2), ("adenoma", 2), ("serrated", 2), ("dysplasia", 2), ("reactive", 1), ("pseudoinvasion", 2), ("misplacement", 2)):
        if _term_boundary(alias, low):
            score += weight
    return list(dict.fromkeys(source_terms)), list(dict.fromkeys(entities)), score


def _scope_from_text(text: str, default_scope: str, default_site: str) -> Tuple[str, str, bool]:
    low = text.casefold()
    scopes = []
    # Keep explicit colorectal evidence alongside any secondary digestive site.
    # A differential paragraph can mention stomach or small intestine while the
    # page itself remains a colorectal reference; preserving both signals avoids
    # silently relabelling the page as an upper-GI primary asset.
    if re.search(r"\b(?:colon|colonic|colorectal|rectum|rectal)\b", low):
        scopes.append(("colorectal", "colon/rectum"))
    if re.search(r"\banal(?: canal)?\b|cloacogenic", low):
        scopes.append(("anal_canal", "anal canal"))
    if re.search(r"\b(?:esophag\w*|oesophag\w*)\b", low):
        scopes.append(("esophagus", "esophagus"))
    if re.search(r"\b(?:duoden|small intestine|jejun|ileum|ileal|peutz[- ]jeghers)\w*", low):
        scopes.append(("small_intestine", "small intestine"))
    if re.search(r"\b(?:stomach|gastric)\w*", low):
        scopes.append(("stomach", "stomach"))
    if re.search(r"\bappend(?:ix|iceal)\w*", low):
        scopes.append(("appendix", "appendix"))
    if not scopes:
        return default_scope, default_site, False
    # Chapter headings and the opening text are stronger site evidence than a
    # single differential mention later on the page.  This prevents colon pages
    # that mention gastric or small-intestinal mimics from being relabelled as
    # upper-GI primary assets.
    header = " ".join(str(text).splitlines()[:6]).casefold()
    title_header = re.split(r"\b(?:top\s+)?differential(?:\s+diagnosis)?\b", header, maxsplit=1, flags=re.I)[0]
    header_patterns = {
        "colorectal": r"\b(?:colon|colonic|colorectal|rectum|rectal)\b",
        "anal_canal": r"\banal(?: canal)?\b|cloacogenic",
        "esophagus": r"\b(?:esophag\w*|oesophag\w*)\b",
        "small_intestine": r"\b(?:duoden\w*|small intestine|jejun\w*|ile\w*|peutz[- ]jeghers)\b",
        "stomach": r"\b(?:stomach|gastric)\w*\b",
        "appendix": r"\bappend(?:ix|iceal)\w*\b",
    }
    default_pattern = header_patterns.get(default_scope)
    if default_pattern and re.search(default_pattern, title_header, flags=re.I):
        # A colon/rectum chapter can list gastric or small-intestinal mimics in
        # its differential text.  Preserve the declared primary scope when the
        # chapter header explicitly supports it; only a header that names a
        # different organ should move the asset to secondary/multi-organ.
        return default_scope, default_site, False
    header_hits = [
        item for item in scopes
        if re.search(header_patterns.get(item[0], re.escape(item[1])), title_header, flags=re.I)
    ]
    if len(header_hits) == 1:
        scope, site = header_hits[0]
        return scope, (default_site if scope == "colorectal" and default_site else site), scope not in {"colorectal", "anal_canal", "unknown"}
    unique = list(dict.fromkeys(scopes))
    if len(unique) > 1:
        return "multi-organ", "/".join(item[1] for item in unique), True
    scope, site = unique[0]
    return scope, (default_site if scope == "colorectal" and default_site else site), scope not in {"colorectal", "anal_canal", "unknown"}


def _term_boundary(term: str, text: str) -> bool:
    escaped = re.escape(term).replace(r"\ ", r"\s+")
    return re.search(r"(?<![a-z0-9])" + escaped + r"(?![a-z0-9])", text, flags=re.I) is not None


def _entities_in_text_order(text: str) -> List[str]:
    hits: List[Tuple[int, str]] = []
    low = text.casefold()
    for canonical, aliases in DEFAULT_TERMINOLOGY.aliases.items():
        for alias in aliases:
            match = re.search(r"(?<![a-z0-9])" + re.escape(alias.casefold()).replace(r"\ ", r"\s+") + r"(?![a-z0-9])", low)
            if match:
                hits.append((match.start(), canonical))
                break
    return list(dict.fromkeys(canonical for _, canonical in sorted(hits)))


def _in_ranges(value: Optional[int], ranges: Sequence[Tuple[int, int]]) -> bool:
    return value is not None and any(start <= value <= end for start, end in ranges)


def page_candidates(document_id: str, pages: Sequence[str], *, all_pages: bool = True) -> List[Dict[str, Any]]:
    rule = PILOT_RULES.get(document_id)
    rows: List[Dict[str, Any]] = []
    chapter = ""
    for pdf_page, text in enumerate(pages, 1):
        chapter = _chapter_hint(text, chapter)
        printed, printed_confidence, printed_page_source = _printed_page(text)
        source_terms, entities, score = _term_hits(text)
        range_hit = bool(rule and _in_ranges(printed, rule.printed_page_ranges))
        required_hit = bool(rule and any(_term_boundary(term, text.casefold()) for term in rule.required_terms))
        candidate = bool(rule and (required_hit or range_hit) and score > 0)
        if document_id == "DIFFERENTIAL_DIAGNOSES_2015":
            colorectal_pair_context = bool(re.search(r"\b(?:colon|colorectal|rectum|rectal|anal canal|mucosal prolapse|sessile serrated|hyperplastic polyp)\b", text, flags=re.I))
            candidate = candidate and colorectal_pair_context
        scope, site, secondary = _scope_from_text(text, rule.organ_scope if rule else "unknown", rule.site_scope if rule else "")
        if all_pages or candidate:
            rows.append({
                "document_id": document_id,
                "pdf_page": pdf_page,
                "printed_page": printed,
                "printed_page_confidence": round(printed_confidence, 3),
                "printed_page_source": printed_page_source,
                "chapter": chapter,
                "text_chars": len(text),
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "text_excerpt": re.sub(r"\s+", " ", text).strip()[:1200],
                "source_terms": source_terms,
                "normalized_entities": entities,
                "candidate_score": score + (3 if range_hit else 0),
                "candidate": candidate,
                "organ_scope": scope,
                "site_scope": site,
                "secondary_reference": secondary,
                "pilot_priority": rule.priority if rule else "P2",
                "extraction_method": "native_text" if text.strip() else "ocr_pending",
                "source_unit": "differential_pair" if document_id == "DIFFERENTIAL_DIAGNOSES_2015" else "figure_or_page",
            })
    return rows


def _figure_labels(text: str) -> List[Tuple[str, Optional[str], str]]:
    """Return figure label/panel/caption candidates from a page.

    Captions vary widely between publishers, so this is intentionally conservative.
    It emits one page-level figure when no explicit label is found and keeps the raw
    nearby text for human correction.
    """
    compact = re.sub(r"\s+", " ", text).strip()
    # Figure numbers in atlases are often hierarchical (for example
    # ``Figure 4.39.1``).  The previous one-level suffix accepted only
    # ``4.39`` and silently collapsed every numeric subfigure to its parent
    # figure.  Keep all numeric components in the source label; a trailing
    # letter remains the independent A-H panel marker.
    pattern = re.compile(r"\b((?:Fig(?:ure)?\.?|Plate)\s*[A-Z]?[0-9]+(?:\.[0-9]+)*)\s*([A-H])?\b", re.I)
    matches = list(pattern.finditer(compact))
    if not matches:
        return [("page", None, compact[:4000])] if compact else []
    result: List[Tuple[str, Optional[str], str]] = []
    for index, match in enumerate(matches):
        label = re.sub(r"\s+", " ", match.group(1)).strip()
        panel = match.group(2).upper() if match.group(2) else None
        end = matches[index + 1].start() if index + 1 < len(matches) else len(compact)
        result.append((label, panel, compact[match.start():end].strip()[:4000]))
    return result


def build_page_assets(page_row: Mapping[str, Any], *, document_id: str, image_root: Path, rights_status: str = "unknown") -> List[Dict[str, Any]]:
    """Build auditable page/figure records from a candidate page row.

    A page render is optional.  The record is still useful when rendering is deferred;
    ``image_path`` is then empty and ``metadata.render_status`` explains why.
    """
    text = str(page_row.get("text_excerpt", ""))
    labels = _figure_labels(text)
    normalized_rights_status = rights_status if rights_status in {"internal_research", "licensed", "unknown"} else "unknown"
    declared_scope = str(page_row.get("organ_scope") or "unknown")
    secondary_reference = page_row.get("secondary_reference")
    if secondary_reference is None:
        secondary_reference = declared_scope not in {"colorectal", "anal_canal", "unknown"}
    assets: List[Dict[str, Any]] = []
    for ordinal, (label, panel, caption) in enumerate(labels, 1):
        suffix = "_" + panel.lower() if panel else ""
        asset_id = f"{document_id}_p{int(page_row['pdf_page']):04d}_{re.sub(r'[^A-Za-z0-9]+', '_', label).strip('_').lower()}{suffix}_{ordinal:02d}"
        page_entities = list(page_row.get("normalized_entities") or [])
        caption_entities = _entities_in_text_order(caption)
        normalized = caption_entities or page_entities
        # A page of differential prose may mention every lesion in the index. Keep
        # the first two caption entities as the page's primary morphology and retain
        # the complete page-level set in metadata for audit/reranking.
        if len(normalized) > 3:
            normalized = normalized[:2]
        assets.append(FigureAsset(
            asset_id=asset_id,
            document_id=document_id,
            pdf_page=int(page_row["pdf_page"]),
            printed_page=page_row.get("printed_page"),
            chapter=str(page_row.get("chapter") or ""),
            figure_label=label,
            panel_label=panel,
            image_path="",
            image_sha256="",
            source_bbox=None,
            magnification=_magnification(caption),
            stain=_stains(caption),
            caption_text=caption,
            nearby_text=text,
            source_terms=list(page_row.get("source_terms") or []),
            normalized_entities=normalized,
            differential_entities=_differentials(normalized),
            organ_scope=str(page_row.get("organ_scope") or "unknown"),
            site_scope=str(page_row.get("site_scope") or ""),
            task_axis="dysplasia" if _has_dysplasia(caption) else "morphology",
            dysplasia_axis=_dysplasia_axis(caption),
            dysplasia_feature_ids=_dysplasia_features(caption) if _dysplasia_axis(caption) != "none" else [],
            rights_status=normalized_rights_status,
            reference_index=str(page_row.get("reference_index") or reference_index_kind({"organ_scope": page_row.get("organ_scope"), "secondary_reference": secondary_reference})),
            metadata={
                "render_status": "deferred",
                "asset_kind": "page_or_composite",
                "candidate_score": page_row.get("candidate_score", 0),
                "page_normalized_entities": page_entities,
                "secondary_reference": bool(secondary_reference),
                "reference_index": str(page_row.get("reference_index") or reference_index_kind({"organ_scope": page_row.get("organ_scope"), "secondary_reference": secondary_reference})),
                "usage_boundary": page_row.get("usage_boundary", "internal_research_only_pending_rights_review"),
                "rights_status_source": rights_status,
                "rights_review_required": normalized_rights_status == "unknown",
            },
        ).to_dict())
    return assets


_MAGNIFICATION_CANDIDATE_RE = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*[x×](?![A-Za-z])",
    flags=re.I,
)
_MAGNIFICATION_CONTEXT_RE = re.compile(
    r"\b(?:magnification|magnified|objective|microscop(?:e|ic|y)|micrograph|"
    r"photomicrograph|histolog(?:y|ic)|H\s*&?\s*E|HE|IHC|stain(?:ed|ing)?|"
    r"view|power)\b",
    flags=re.I,
)
_MAGNIFICATION_FALSE_CONTEXT_RE = re.compile(
    r"\b(?:risk|more\s+(?:common|frequent)|common|frequent|relative|difference|"
    r"incidence|prevalence|population|field|size|dimension(?:s)?|diameter|"
    r"length|width|height|thickness|ratio|increase(?:d)?|fold|general\s+population)\b",
    flags=re.I,
)


def _magnification(text: str) -> str:
    """Extract a microscopy magnification from bound caption text.

    A bare ``N x`` token is deliberately insufficient evidence.  Medical text
    routinely uses the same spelling for risk ratios (``10-80x``), dimensions
    (``4 x 3 mm``), field areas, and chapter headings (``2.3 Xanthoma``).
    Accept only a candidate adjacent to an explicit microscopy/stain context and
    reject dimensions/ranges even when such a context appears elsewhere nearby.
    """
    raw = re.sub(r"\s+", " ", str(text or "")).strip()
    if not raw:
        return "unknown"
    for match in _MAGNIFICATION_CANDIDATE_RE.finditer(raw):
        value = match.group(1)
        before = raw[max(0, match.start() - 80): match.start()]
        after = raw[match.end(): match.end() + 80]
        context = before + raw[match.start():match.end()] + after

        # ``4 x 3 mm`` and similar dimensions are not magnification.  The
        # optional whitespace in the candidate regex must therefore be paired
        # with an explicit post-token dimension check.
        if re.match(r"\s*(?:\d|[×x]\s*\d|(?:mm|cm|μm|µm|micron)s?\b)", after, flags=re.I):
            continue
        # A range such as ``3-5x`` or ``10–80x`` describes relative risk or
        # frequency; it is never an objective power.
        if re.search(r"\d\s*[-–—]\s*$", before):
            continue
        if _MAGNIFICATION_FALSE_CONTEXT_RE.search(context):
            continue
        if not _MAGNIFICATION_CONTEXT_RE.search(context):
            continue
        try:
            if float(value) <= 0:
                continue
        except ValueError:
            continue
        return f"{value}x"
    return "unknown"


def _stains(text: str) -> List[str]:
    stains = []
    if re.search(r"\bH\s*&?\s*E\b|haematoxylin|hematoxylin", text, flags=re.I):
        stains.append("H&E")
    for stain in ("PAS", "trichrome", "mucin", "Alcian blue", "MUC2", "Ki-67"):
        if re.search(re.escape(stain), text, flags=re.I):
            stains.append(stain)
    return stains


def _differentials(entities: Sequence[str]) -> List[str]:
    present = set(entities)
    if "H_SSL" in present:
        return ["H_HP", "H_TSA"]
    if "H_HP" in present:
        return ["H_SSL"]
    if "H_TA" in present:
        return ["H_TVA", "H_SSL"]
    if "H_TVA" in present:
        return ["H_TA"]
    return []


def _has_dysplasia(text: str) -> bool:
    return bool(re.search(r"\bdysplasia\b|adenomatous change|high[- ]grade|low[- ]grade", text, flags=re.I))


def _dysplasia_axis(text: str) -> str:
    low = text.casefold()
    if "high-grade" in low or "high grade" in low or "definite dysplasia" in low:
        return "high_grade_or_definite"
    if "low-grade" in low or "low grade" in low:
        return "low_grade"
    if "indefinite" in low:
        return "indefinite"
    return "none"


def _dysplasia_features(text: str) -> List[str]:
    low = text.casefold()
    mapping = {
        "cribriform_or_back_to_back_glands": ("cribriform", "back-to-back", "back to back"),
        "glandular_budding": ("budding",),
        "luminal_papillary_tufting": ("papillary tuft", "tufting"),
        "loss_of_polarity": ("loss of polarity", "polarity loss"),
        "marked_nuclear_atypia": ("marked atypia", "marked nuclear atypia"),
        "brisk_mitotic_activity": ("brisk mitotic",),
        "high_grade_focus": ("high-grade focus", "high grade focus"),
    }
    return [name for name, needles in mapping.items() if any(needle in low for needle in needles)]


def cards_from_assets(assets: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    cards: List[Dict[str, Any]] = []
    for asset in assets:
        # A rendered PDF page is only a review surface: it does not identify
        # which image belongs to which nearby text block.  Previously these
        # assets were promoted to cards using the entire page text, producing
        # false bindings such as reference-only pages or chapter key-facts
        # pages.  Native image assets carry a source bbox and spatial caption
        # evidence; page fallbacks stay visible in the asset queue but cannot
        # become searchable morphology evidence until reviewed.
        metadata = asset.get("metadata") if isinstance(asset.get("metadata"), Mapping) else {}
        if (
            metadata.get("asset_kind") == "page_or_composite"
            and str(asset.get("image_path") or "").strip()
            and metadata.get("render_status") == "rendered"
            and not asset.get("source_bbox")
        ):
            continue
        binding_method = str(asset.get("caption_binding_method") or "").strip().casefold()
        if binding_method == "page_text_fallback":
            # A native object with no spatially plausible caption is usually a
            # PDF decoration or a page-level text surface.  Keep it auditable,
            # but do not let page entities turn it into morphology evidence.
            continue
        entity_list = list(dict.fromkeys(asset.get("normalized_entities") or []))
        entities = set(entity_list)
        if not entity_list:
            continue
        hypotheses = [entity for entity in entity_list if entity in PILOT_CARD_FEATURES]
        # A page may mention more than one lesion; represent it as a differential card
        # so a source label is never silently converted to a definitive diagnosis.
        observation = "differential" if len(hypotheses) > 1 else "supportive"
        if not hypotheses:
            hypotheses = ["H_INFLAMMATORY"] if "reactive_regenerative_change" in entities else []
        if not hypotheses:
            continue
        features: List[str] = []
        for hypothesis in hypotheses:
            features.extend(feature for feature in PILOT_CARD_FEATURES[hypothesis] if feature in entities or feature in (asset.get("caption_text") or ""))
        if not features:
            # Keep the card useful for review even when a source caption only names a
            # lesion; the feature set remains explicitly machine-draft.
            features = list(PILOT_CARD_FEATURES[hypotheses[0]][:2])
        card_id = "CARD_" + hashlib.sha1(str(asset["asset_id"]).encode("utf-8")).hexdigest()[:16]
        dysplasia_axis = str(asset.get("dysplasia_axis") or "none")
        if dysplasia_axis != "none" and any(h in {"H_HP", "H_USA", "H_INFLAMMATORY"} for h in hypotheses):
            dysplasia_axis = "conflicting"
        cards.append(MorphologyEvidenceCard(
            card_id=card_id,
            asset_ids=[str(asset["asset_id"])],
            hypothesis_ids=hypotheses,
            feature_ids=list(dict.fromkeys(features)),
            organ_scope=str(asset.get("organ_scope") or "unknown"),
            task_axis="dysplasia" if dysplasia_axis != "none" else "morphology",
            dysplasia_axis=dysplasia_axis,
            dysplasia_feature_ids=list(asset.get("dysplasia_feature_ids") or []),
            observation_type=observation,
            morphology_summary=str(asset.get("caption_text") or asset.get("nearby_text") or "").strip()[:1000],
            discriminator_question=_question(hypotheses),
            adequacy_requirements=["crypt bases visible", "adequate orientation"],
            scale_requirements=[20.0] if dysplasia_axis != "none" else [5.0, 10.0],
            source_refs=[f"{asset['document_id']}/pdf_page/{asset['pdf_page']}/figure/{asset['figure_label']}"],
            annotation_status="machine_draft",
            dysplasia_primary_scale=20.0 if dysplasia_axis != "none" and str(asset.get("magnification") or "").startswith("20") else None,
            parent_context_scale=10.0 if dysplasia_axis != "none" and str(asset.get("magnification") or "").startswith("10") else None,
            d_suffix_supported=False,
            metadata={"rights_status": asset.get("rights_status", "unknown"), "label_leakage_guard": True},
        ).to_dict())
    return cards


def _xml_number(value: Any) -> float:
    """Parse a pdftohtml coordinate while tolerating malformed XML values."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _xml_bbox(node: ET.Element) -> List[float]:
    """Return ``[left, top, right, bottom]`` in pdftohtml page units."""
    left = _xml_number(node.attrib.get("left"))
    top = _xml_number(node.attrib.get("top"))
    width = max(0.0, _xml_number(node.attrib.get("width")))
    height = max(0.0, _xml_number(node.attrib.get("height")))
    return [left, top, left + width, top + height]


def _xml_text_nodes(page_node: ET.Element) -> List[Dict[str, Any]]:
    """Collect text and coordinates from a pdftohtml XML page.

    ``pdftohtml`` emits one node per visual line in most books, but some PDFs split
    a line into several adjacent nodes.  We retain the atomic nodes here and let
    the caption binder sort and join them.  Coordinates are kept in source page
    units so the resulting binding can be audited against the original XML.
    """
    result: List[Dict[str, Any]] = []
    for node in page_node.findall("text"):
        text = re.sub(r"\s+", " ", "".join(node.itertext())).strip()
        if not text:
            continue
        result.append({"text": text, "bbox": _xml_bbox(node), "element": node})
    return result


_FIGURE_LABEL_XML_RE = re.compile(
    # Keep hierarchical numeric figure identifiers such as Figure 4.39.1
    # intact.  The optional trailing letter is reserved for A-H panel labels;
    # numeric suffixes are part of the figure label itself.
    r"\b((?:fig(?:ure)?|plate)\.?\s*[A-Z]?\s*\d+(?:\.\d+)*)\s*([A-H])?\b",
    flags=re.I,
)
_PANEL_MARKER_XML_RE = re.compile(r"^[\(\[]?([A-H])[\)\].:;\-]?$", flags=re.I)


def _figure_label_from_text(text: str) -> Tuple[Optional[str], Optional[str]]:
    match = _FIGURE_LABEL_XML_RE.search(text)
    if not match:
        return None, None
    label = re.sub(r"\s+", " ", match.group(1)).strip()
    panel = match.group(2).upper() if match.group(2) else None
    return label, panel


def _bbox_union(boxes: Sequence[Sequence[float]]) -> Optional[List[float]]:
    if not boxes:
        return None
    return [
        min(float(box[0]) for box in boxes),
        min(float(box[1]) for box in boxes),
        max(float(box[2]) for box in boxes),
        max(float(box[3]) for box in boxes),
    ]


def _horizontal_overlap(a: Sequence[float], b: Sequence[float]) -> float:
    overlap = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
    width = max(1.0, min(float(a[2]) - float(a[0]), float(b[2]) - float(b[0])))
    return overlap / width


def _normalize_bbox(bbox: Optional[Sequence[float]], page_width: float, page_height: float) -> Optional[List[float]]:
    if bbox is None or page_width <= 0 or page_height <= 0:
        return None
    return [
        round(max(0.0, min(1.0, float(bbox[0]) / page_width)), 6),
        round(max(0.0, min(1.0, float(bbox[1]) / page_height)), 6),
        round(max(0.0, min(1.0, float(bbox[2]) / page_width)), 6),
        round(max(0.0, min(1.0, float(bbox[3]) / page_height)), 6),
    ]


def _clamp_bbox(bbox: Sequence[float], page_width: float, page_height: float) -> List[float]:
    """Clamp malformed/out-of-page PDF coordinates while retaining raw metadata."""
    left = max(0.0, min(float(page_width), float(bbox[0])))
    top = max(0.0, min(float(page_height), float(bbox[1])))
    right = max(left, min(float(page_width), float(bbox[2])))
    bottom = max(top, min(float(page_height), float(bbox[3])))
    return [left, top, right, bottom]


def _bind_caption_and_label(
    text_nodes: Sequence[Mapping[str, Any]],
    image_bbox: Sequence[float],
    page_width: float,
    page_height: float,
    page_image_bboxes: Optional[Sequence[Sequence[float]]] = None,
) -> Dict[str, Any]:
    """Bind one image object to its nearest figure caption and panel marker.

    The old implementation used all page text as the caption and the first figure
    label on the page.  That silently attached neighbouring figures on dense atlas
    pages.  This binder uses a deterministic spatial rule: prefer a figure label
    below the image, then caption lines below that label, while allowing a nearby
    above-image caption for layouts that place legends first.  It records the
    selected bboxes and method so low-confidence matches can be reviewed.
    """
    image = [float(value) for value in image_bbox]
    image_height = max(1.0, image[3] - image[1])
    image_width = max(1.0, image[2] - image[0])
    labels: List[Dict[str, Any]] = []
    markers: List[Dict[str, Any]] = []
    for item in text_nodes:
        text = str(item.get("text") or "").strip()
        bbox = [float(value) for value in item.get("bbox", (0, 0, 0, 0))]
        label, panel = _figure_label_from_text(text)
        if label:
            labels.append({"text": text, "bbox": bbox, "label": label, "panel": panel})
        marker = _PANEL_MARKER_XML_RE.fullmatch(text)
        if marker:
            markers.append({"text": text, "bbox": bbox, "panel": marker.group(1).upper()})

    def label_score(item: Mapping[str, Any]) -> Tuple[float, int, float]:
        bbox = item["bbox"]
        gap = bbox[1] - image[3] if bbox[1] >= image[3] else image[1] - bbox[3]
        vertical_penalty = max(0.0, gap) / max(1.0, image_height)
        horizontal = _horizontal_overlap(image, bbox)
        # Captions under an image are the dominant layout.  An above-image label
        # remains eligible, but receives a modest penalty.
        below = int(bbox[1] >= image[3] - 4.0)
        horizontal_distance = abs((bbox[0] + bbox[2]) / 2.0 - (image[0] + image[2]) / 2.0) / max(1.0, image_width)
        score = (2.0 if below else 0.8) + horizontal - 0.35 * vertical_penalty - 0.08 * horizontal_distance
        return score, below, -abs((bbox[0] + bbox[2]) / 2.0 - (image[0] + image[2]) / 2.0)

    label_item = max(labels, key=label_score) if labels else None
    figure_label = str(label_item["label"]) if label_item else "page"
    panel_label = label_item.get("panel") if label_item else None
    label_source = "figure_label_bbox" if label_item else "page_fallback"
    if label_item and panel_label and page_image_bboxes and len(page_image_bboxes) > 1:
        # A caption such as ``Fig. 2A`` is frequently laid out across the full
        # figure row.  Its suffix belongs to the panel nearest the caption's
        # leading edge; do not copy ``A`` onto every native image object.
        label_bbox = label_item["bbox"]
        label_width = max(1.0, label_bbox[2] - label_bbox[0])
        if label_width >= image_width * 1.35:
            nearest_index = min(
                range(len(page_image_bboxes)),
                key=lambda index: abs(float(page_image_bboxes[index][0]) - float(label_bbox[0])),
            )
            current_index = min(
                range(len(page_image_bboxes)),
                key=lambda index: sum(abs(float(page_image_bboxes[index][axis]) - float(image[axis])) for axis in (0, 1, 2, 3)),
            )
            if current_index != nearest_index:
                panel_label = None
                label_source = "figure_label_group_suffix_unassigned"

    # A caption usually starts at the figure label and continues for a handful of
    # lines.  Include adjacent lines with horizontal overlap or full-width legend
    # layout, and stop before the next figure label.
    caption_items: List[Mapping[str, Any]] = []
    if label_item:
        label_bbox = label_item["bbox"]
        label_top = label_bbox[1]
        sorted_items = sorted(text_nodes, key=lambda item: (float(item["bbox"][1]), float(item["bbox"][0])))
        for item in sorted_items:
            bbox = [float(value) for value in item["bbox"]]
            if bbox[1] < label_top - 2.0:
                continue
            if bbox[1] > label_top + max(180.0, image_height * 1.8):
                break
            item_label, _ = _figure_label_from_text(str(item.get("text") or ""))
            if item_label and item_label != label_item["label"] and caption_items:
                # The next figure legend starts a new binding region.  Without
                # this stop rule a tall image can absorb the following figure's
                # caption on two-column atlas pages.
                break
            if any(item.get("text") == known.get("text") and bbox == known.get("bbox") for known in caption_items):
                continue
            if _horizontal_overlap(image, bbox) >= 0.05 or bbox[2] - bbox[0] >= max(0.45 * page_width, image_width):
                caption_items.append(item)
            elif (
                caption_items
                and bbox[1] - caption_items[-1]["bbox"][3] <= 12.0
                and abs(bbox[0] - label_bbox[0]) <= max(80.0, 0.25 * page_width)
            ):
                caption_items.append(item)
    else:
        # No explicit figure label: use a short nearby text block on either side
        # of the image when it is spatially plausible.  Captions are commonly
        # placed above a row of images (for example, a two-column atlas layout),
        # so restricting the fallback to text below the image left valid panels
        # unresolved and encouraged a page-level text fallback.
        nearby_candidates: List[Tuple[float, Mapping[str, Any]]] = []
        for item in text_nodes:
            bbox = [float(value) for value in item["bbox"]]
            item_text = str(item.get("text") or "").strip()
            # Footer page numbers and one-character running headers are common
            # below image objects on title/section pages; they are not captions.
            if re.fullmatch(r"\d{1,4}", item_text) or re.fullmatch(r"[A-Z]", item_text):
                continue
            if bbox[3] <= image[1]:
                gap = image[1] - bbox[3]
            elif bbox[1] >= image[3]:
                gap = bbox[1] - image[3]
            else:
                gap = 0.0
            if gap > max(160.0, image_height):
                continue
            if _horizontal_overlap(image, bbox) >= 0.05 or bbox[2] - bbox[0] >= max(0.45 * page_width, image_width):
                nearby_candidates.append((gap, item))
        ranked_nearby = sorted(
            nearby_candidates,
            key=lambda pair: (pair[0], float(pair[1]["bbox"][1]), float(pair[1]["bbox"][0])),
        )
        if ranked_nearby:
            # Bind one contiguous caption band rather than the eight closest
            # arbitrary lines.  On dense pages the latter absorbs body text
            # above the figure and recreates the original page-text mismatch.
            anchor_gap = ranked_nearby[0][0]
            anchor_top = float(ranked_nearby[0][1]["bbox"][1])
            for gap, item in ranked_nearby:
                item_top = float(item["bbox"][1])
                if gap > anchor_gap + 12.0 or abs(item_top - anchor_top) > 42.0:
                    continue
                caption_items.append(item)

    # If a figure label is embedded in a text node, preserve it even when the
    # caption line has no horizontal overlap with a narrow image object.
    if label_item and not any(item.get("bbox") == label_item["bbox"] for item in caption_items):
        caption_items.insert(0, label_item)
    caption_items = sorted(caption_items, key=lambda item: (float(item["bbox"][1]), float(item["bbox"][0])))
    caption_text = re.sub(r"\s+", " ", " ".join(str(item.get("text") or "") for item in caption_items)).strip()
    caption_bbox = _bbox_union([[float(value) for value in item["bbox"]] for item in caption_items])
    if (
        not label_item
        and caption_text
        and re.search(r"\.indd\b|\bpage[- ]?\d+\b|\bmontgomery_chap\b", caption_text, flags=re.I)
        and not _entities_in_text_order(caption_text)
    ):
        caption_text = ""
        caption_bbox = None
        caption_items = []

    # Panel labels may appear as a standalone “A.” at the upper-left of an image,
    # or as a suffix on “Fig. 2A”.  Only accept a standalone marker when it is
    # close to an image edge; this avoids treating ordinary prose list markers as
    # panel labels.
    if panel_label is None:
        marker_candidates = []
        for marker in markers:
            bbox = marker["bbox"]
            near_left = bbox[0] <= image[0] + image_width * 0.22
            near_top = bbox[1] <= image[1] + image_height * 0.22
            distance = abs(bbox[0] - image[0]) + abs(bbox[1] - image[1])
            if near_left and near_top and distance <= max(80.0, image_width * 0.35):
                marker_candidates.append((distance, marker))
        if marker_candidates:
            panel_label = min(marker_candidates, key=lambda pair: pair[0])[1]["panel"]
    if label_item and label_item.get("panel") and panel_label:
        panel_label_source = "figure_label_suffix"
    elif panel_label:
        panel_label_source = "standalone_marker_bbox"
    elif label_item and label_item.get("panel"):
        panel_label_source = "figure_label_group_suffix_unassigned"
    else:
        panel_label_source = "unresolved"

    if label_item:
        method = "figure_label_and_spatial_caption"
        score = 0.9 if label_item["bbox"][1] >= image[3] - 4.0 else 0.72
    elif caption_items:
        method = "spatial_caption_without_figure_label"
        score = 0.45
    else:
        method = "page_text_fallback"
        score = 0.15
    return {
        "figure_label": figure_label,
        "panel_label": panel_label,
        "caption_text": caption_text,
        "caption_bbox": caption_bbox,
        "caption_binding_score": score,
        "caption_binding_method": method,
        "caption_node_count": len(caption_items),
        "label_source": label_source,
        "panel_label_source": panel_label_source,
    }


def detect_composite_panel_slices(image_path: Path, *, min_panel_fraction: float = 0.10) -> List[Dict[str, Any]]:
    """Detect simple white-gutter panels in a native composite image.

    Many atlas PDFs store a complete ``A/B/C`` figure as one raster object.  This
    deterministic splitter looks for near-white vertical and horizontal gutters;
    it intentionally returns no slices when the image has no unambiguous gutter,
    leaving the original native object intact for review.  It is a conservative
    helper, rather than an OCR or computer-vision diagnosis step.
    """
    try:
        from PIL import Image, ImageOps
    except ImportError:
        return []
    try:
        with Image.open(str(image_path)) as source:
            image = source.convert("RGB")
            width, height = image.size
            if width < 32 or height < 32:
                return []
            gray = ImageOps.grayscale(image)
            pixels = gray.load()
            threshold = 245
            # ``getbbox`` avoids materialising every non-white pixel for large
            # embedded microscope images.
            ink_mask = gray.point(lambda value: 255 if value < threshold else 0)
            ink_bbox = ink_mask.getbbox()
            if ink_bbox is None:
                return []
            content_left, content_top, content_right, content_bottom = ink_bbox
            content_width = max(1, content_right - content_left)
            content_height = max(1, content_bottom - content_top)
            # A gutter must be nearly white across almost the full orthogonal
            # span.  Requiring >= 98% avoids splitting ordinary bright tissue.
            col_blank = [sum(1 for y in range(content_top, content_bottom) if pixels[x, y] >= threshold) / float(content_height) for x in range(content_left, content_right)]
            row_blank = [sum(1 for x in range(content_left, content_right) if pixels[x, y] >= threshold) / float(content_width) for y in range(content_top, content_bottom)]

            def runs(values: Sequence[float], cutoff: float) -> List[Tuple[int, int]]:
                result: List[Tuple[int, int]] = []
                start: Optional[int] = None
                for index, value in enumerate(values):
                    if value >= cutoff and start is None:
                        start = index
                    elif value < cutoff and start is not None:
                        result.append((start, index))
                        start = None
                if start is not None:
                    result.append((start, len(values)))
                return result

            vertical_gutters = [(start + content_left, end + content_left) for start, end in runs(col_blank, 0.985) if end - start >= max(2, int(width * 0.006))]
            horizontal_gutters = [(start + content_top, end + content_top) for start, end in runs(row_blank, 0.985) if end - start >= max(2, int(height * 0.006))]

            # Do not treat page margins as internal separators.
            vertical_gutters = [run for run in vertical_gutters if run[0] > width * 0.03 and run[1] < width * 0.97]
            horizontal_gutters = [run for run in horizontal_gutters if run[0] > height * 0.03 and run[1] < height * 0.97]
            # Convert gutters to segment boundaries (the two edges of one gutter
            # should not create an empty panel).
            x_bounds = [0] + [run[0] for run in vertical_gutters] + [width]
            y_bounds = [0] + [run[0] for run in horizontal_gutters] + [height]
            x_bounds = sorted(set(x_bounds))
            y_bounds = sorted(set(y_bounds))
            # Include the far side of each gutter by replacing each boundary with
            # the end of its run.  This keeps all non-gutter pixels in a panel.
            x_bounds = [0] + [run[1] for run in vertical_gutters] + [width]
            y_bounds = [0] + [run[1] for run in horizontal_gutters] + [height]
            x_bounds = sorted(set(x_bounds))
            y_bounds = sorted(set(y_bounds))

            candidates: List[Tuple[int, int, int, int]] = []
            for yi in range(len(y_bounds) - 1):
                for xi in range(len(x_bounds) - 1):
                    left, top = x_bounds[xi], y_bounds[yi]
                    right, bottom = x_bounds[xi + 1], y_bounds[yi + 1]
                    if right - left < width * min_panel_fraction or bottom - top < height * min_panel_fraction:
                        continue
                    # Exclude segments that are themselves blank (outer margins).
                    x_samples = list(range(left, right, max(1, (right - left) // 32)))
                    y_samples = list(range(top, bottom, max(1, (bottom - top) // 32)))
                    blank = sum(1 for x in x_samples for y in y_samples if pixels[x, y] >= threshold)
                    samples = max(1, len(x_samples) * len(y_samples))
                    if blank / float(samples) >= 0.995:
                        continue
                    candidates.append((left, top, right, bottom))
            if len(candidates) < 2 or len(candidates) > 12:
                return []
            # A split is useful only when at least one internal gutter explains it.
            if not vertical_gutters and not horizontal_gutters:
                return []
            labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            return [{"panel_label": labels[index], "crop_bbox": list(box)} for index, box in enumerate(candidates)]
    except (OSError, ValueError):
        return []


def split_composite_image(image_path: Path, output_dir: Path, *, stem: str = "panel") -> List[Dict[str, Any]]:
    """Write deterministic panel crops and return their pixel bboxes."""
    slices = detect_composite_panel_slices(image_path)
    if not slices:
        return []
    try:
        from PIL import Image
        with Image.open(str(image_path)) as source:
            output_dir.mkdir(parents=True, exist_ok=True)
            results: List[Dict[str, Any]] = []
            for item in slices:
                label = str(item["panel_label"])
                target = output_dir / f"{stem}_panel_{label.lower()}.png"
                if not target.exists():
                    source.crop(tuple(int(value) for value in item["crop_bbox"])).save(str(target), format="PNG")
                results.append({"panel_label": label, "crop_bbox": list(item["crop_bbox"]), "image_path": target, "image_sha256": sha256_file(target)})
            return results
    except (ImportError, OSError, ValueError):
        return []


def extract_native_image_assets(
    source_path: Path,
    document_id: str,
    candidate_rows: Sequence[Mapping[str, Any]],
    output_root: Path,
    *,
    max_assets: int = 500,
    split_composites: bool = False,
    rights_status: str = "unknown",
    visual_screen: bool = False,
) -> List[Dict[str, Any]]:
    """Extract native image objects and their page bboxes for candidate pages.

    Poppler's ``pdftohtml -xml`` exposes image objects and text coordinates without
    requiring PyMuPDF.  The function keeps the source page and bbox in every asset;
    caption/panel interpretation remains machine-draft and can be corrected during
    expert review.  ``split_composites`` additionally emits deterministic child
    crops when a native image contains unambiguous white gutters.
    """
    pages = sorted({int(row["pdf_page"]) for row in candidate_rows})
    if not pages:
        return []
    image_root = output_root / "native_images"
    image_root.mkdir(parents=True, exist_ok=True)
    assets: List[Dict[str, Any]] = []
    # Consecutive ranges reduce repeated PDF parsing while keeping temporary files
    # bounded for the large source books.
    ranges: List[Tuple[int, int]] = []
    start = previous = pages[0]
    for page in pages[1:]:
        if page == previous + 1:
            previous = page
            continue
        ranges.append((start, previous))
        start = previous = page
    ranges.append((start, previous))
    candidate_set = set(pages)
    for first, last in ranges:
        with tempfile.TemporaryDirectory(prefix="morphology_html_") as temp:
            prefix = Path(temp) / "page"
            proc = _run(("pdftohtml", "-xml", "-nodrm", "-f", str(first), "-l", str(last), str(source_path), str(prefix)), check=False)
            xml_path = prefix.with_suffix(".xml")
            if proc.returncode or not xml_path.exists():
                continue
            try:
                tree = ET.parse(str(xml_path))
            except (ET.ParseError, OSError):
                continue
            for page_node in tree.getroot().findall("page"):
                try:
                    pdf_page = int(page_node.attrib.get("number", "0"))
                except ValueError:
                    continue
                if pdf_page not in candidate_set:
                    continue
                page_width = _xml_number(page_node.attrib.get("width"))
                page_height = _xml_number(page_node.attrib.get("height"))
                text_nodes = _xml_text_nodes(page_node)
                page_image_bboxes = [_xml_bbox(node) for node in page_node.findall("image")]
                nearby = re.sub(r"\s+", " ", " ".join(item["text"] for item in text_nodes)).strip()
                page_row = next((row for row in candidate_rows if int(row["pdf_page"]) == pdf_page), {})
                for ordinal, image_node in enumerate(page_node.findall("image"), 1):
                    src = image_node.attrib.get("src", "")
                    src_path = Path(src)
                    if not src_path.is_absolute():
                        src_path = xml_path.parent / src_path
                    if not src_path.exists():
                        continue
                    target = image_root / f"{document_id}_p{pdf_page:04d}_img{ordinal:03d}{src_path.suffix.lower() or '.png'}"
                    if not target.exists():
                        shutil.copyfile(str(src_path), str(target))
                    visual_result = screen_image(target) if visual_screen else None
                    if visual_result and visual_result.get("decision") == "reject":
                        # Keep the source PDF immutable and avoid promoting
                        # obvious arrow/mask/text layers into the asset set.
                        try:
                            target.unlink()
                        except OSError:
                            pass
                        continue
                    image_bbox = _xml_bbox(image_node)
                    left, top, right, bottom = image_bbox
                    width = max(0.0, right - left)
                    height = max(0.0, bottom - top)
                    # PDFs often contain hairlines, clipping masks, and page
                    # edge artifacts as ``image`` objects.  They have no
                    # meaningful caption and can otherwise inherit the page's
                    # morphology terms.  Ignore objects that are too small to
                    # be a figure panel relative to the source page.
                    if (
                        page_width <= 0
                        or page_height <= 0
                        or width < page_width * 0.05
                        or height < page_height * 0.05
                    ):
                        continue
                    binding = _bind_caption_and_label(text_nodes, image_bbox, page_width, page_height, page_image_bboxes)
                    # Keep an unresolved caption empty instead of silently
                    # promoting the whole page (which may contain neighbouring
                    # figures, headers, and footer numbers) to a caption.  Page
                    # text remains available as nearby context for entity hints.
                    caption = binding["caption_text"]
                    semantic_text = caption or str(page_row.get("text_excerpt") or "")
                    ordered_entities = _entities_in_text_order(semantic_text)
                    if len(ordered_entities) > 3:
                        ordered_entities = ordered_entities[:2]
                    scope, site, secondary = _scope_from_text(semantic_text, str(page_row.get("organ_scope") or "unknown"), str(page_row.get("site_scope") or ""))
                    axis = _dysplasia_axis(semantic_text)
                    variants: List[Dict[str, Any]] = [{
                        "path": target,
                        "page_bbox": image_bbox,
                        "panel_label": binding["panel_label"],
                        "asset_kind": "native_image_object",
                        "panel_crop_bbox": None,
                    }]
                    if split_composites:
                        panel_dir = image_root / "panels"
                        panel_rows = split_composite_image(target, panel_dir, stem=f"{document_id}_p{pdf_page:04d}_img{ordinal:03d}")
                        try:
                            from PIL import Image
                            with Image.open(str(target)) as native_image:
                                native_width, native_height = native_image.size
                        except (ImportError, OSError, ValueError):
                            native_width, native_height = max(1.0, float(width)), max(1.0, float(height))
                        if panel_rows:
                            # The parent object represents the whole composite;
                            # panel labels belong to the child crops.
                            variants[0]["panel_label"] = None
                        for panel_row in panel_rows:
                            crop = panel_row["crop_bbox"]
                            image_px_width = max(1.0, float(native_width))
                            image_px_height = max(1.0, float(native_height))
                            # The page bbox is transformed from native image pixel
                            # coordinates.  Store both page and pixel bboxes.
                            panel_bbox = [
                                left + (float(crop[0]) / image_px_width) * width,
                                top + (float(crop[1]) / image_px_height) * height,
                                left + (float(crop[2]) / image_px_width) * width,
                                top + (float(crop[3]) / image_px_height) * height,
                            ]
                            variants.append({
                                "path": panel_row["image_path"],
                                "page_bbox": panel_bbox,
                                "panel_label": panel_row["panel_label"],
                                "asset_kind": "native_composite_panel",
                                "panel_crop_bbox": crop,
                            })
                    parent_asset_id = f"{document_id}_p{pdf_page:04d}_img{ordinal:03d}"
                    for variant_index, variant in enumerate(variants):
                        variant_path = Path(variant["path"])
                        panel = variant["panel_label"]
                        asset_id = parent_asset_id if variant_index == 0 else f"{parent_asset_id}_panel_{str(panel).lower()}"
                        raw_variant_bbox = list(variant["page_bbox"])
                        variant_bbox = _clamp_bbox(raw_variant_bbox, page_width, page_height)
                        asset = FigureAsset(
                            asset_id=asset_id,
                            document_id=document_id,
                            pdf_page=pdf_page,
                            printed_page=page_row.get("printed_page"),
                            chapter=str(page_row.get("chapter") or ""),
                            figure_label=binding["figure_label"],
                            panel_label=panel,
                            image_path=str(variant_path.relative_to(output_root)),
                            image_sha256=sha256_file(variant_path),
                            source_bbox=variant_bbox,
                            caption_bbox=binding["caption_bbox"],
                            caption_binding_score=binding["caption_binding_score"],
                            caption_binding_method=binding["caption_binding_method"],
                            magnification=_magnification(semantic_text),
                            stain=_stains(semantic_text),
                            caption_text=caption,
                            nearby_text=nearby,
                            source_terms=list(page_row.get("source_terms") or []),
                            normalized_entities=ordered_entities,
                            differential_entities=_differentials(ordered_entities),
                            organ_scope=scope,
                            site_scope=site,
                            task_axis="dysplasia" if axis != "none" else "morphology",
                            dysplasia_axis=axis,
                            dysplasia_feature_ids=_dysplasia_features(semantic_text) if axis != "none" else [],
                            parent_context_asset_ids=[parent_asset_id] if variant_index else [],
                            rights_status=rights_status if rights_status in {"internal_research", "licensed", "unknown"} else "unknown",
                            reference_index=str(page_row.get("reference_index") or reference_index_kind({"organ_scope": scope, "secondary_reference": secondary})),
                            metadata={
                                "asset_kind": variant["asset_kind"],
                                "source_bbox_units": "pdftohtml_page_units",
                                "source_bbox_raw": raw_variant_bbox,
                                "source_bbox_clipped": raw_variant_bbox != variant_bbox,
                                "caption_bbox_units": "pdftohtml_page_units",
                                "page_bbox": [0.0, 0.0, page_width, page_height],
                                "source_bbox_normalized": _normalize_bbox(variant_bbox, page_width, page_height),
                                "caption_bbox_normalized": _normalize_bbox(binding["caption_bbox"], page_width, page_height),
                                "caption_node_count": binding["caption_node_count"],
                                "caption_label_source": binding["label_source"],
                                "panel_label_source": binding["panel_label_source"] if variant_index == 0 else "gutter_split_row_major",
                                "panel_crop_bbox_pixels": variant["panel_crop_bbox"],
                                "parent_native_asset_id": parent_asset_id if variant_index else None,
                                "secondary_reference": secondary,
                                "reference_index": str(page_row.get("reference_index") or reference_index_kind({"organ_scope": scope, "secondary_reference": secondary})),
                                "text_duplicate_group": page_row.get("text_duplicate_group"),
                                "preferred_page_id": page_row.get("preferred_page_id"),
                                "duplicate_page_of": page_row.get("duplicate_page_of"),
                                "usage_boundary": page_row.get("usage_boundary", "internal_research_only_pending_rights_review"),
                                "rights_status_source": rights_status,
                                "rights_review_required": rights_status == "unknown",
                                "visual_screen": visual_result,
                            },
                        ).to_dict()
                        assets.append(asset)
                        if len(assets) >= max_assets:
                            return assets
    return assets


def _question(hypotheses: Sequence[str]) -> str:
    pair = set(hypotheses)
    if pair == {"H_SSL", "H_HP"}:
        return "Are serration and crypt-base distortion visible through the full crypt length?"
    if "H_TSA" in pair:
        return "Are slit-like serration, ectopic crypts, and eosinophilic cytoplasm present?"
    if pair & {"H_TA", "H_TVA"}:
        return "Is a representative villous component present, and is the orientation adequate?"
    return "Which neutral morphology features are observable on this page or ROI?"


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)
