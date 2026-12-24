"""Deterministic PDF source manifest for the morphology library.

The source PDFs are treated as immutable artifacts.  Only metadata is written: a
relative source path, content hash, PDF page count and the availability of native
text/embedded images.  Page text and candidate-page indexing live in the separate
indexing stage.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .schemas import PRIMARY_ORGAN_SCOPES, SECONDARY_ORGAN_SCOPES, is_primary_scope


class SourceManifestError(RuntimeError):
    """Raised when a PDF cannot be inspected safely."""


def reference_index_kind(row: Mapping[str, Any]) -> str:
    """Return the deterministic primary/secondary index partition for a row."""
    scope = str(row.get("organ_scope") or "unknown")
    if is_primary_scope(scope, bool(row.get("secondary_reference"))):
        return "primary"
    return "secondary"


def is_primary_reference(row: Mapping[str, Any]) -> bool:
    return reference_index_kind(row) == "primary"


def partition_reference_rows(rows: Iterable[Mapping[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    result = {"primary": [], "secondary": []}
    for row in rows:
        item = dict(row)
        item["reference_index"] = reference_index_kind(item)
        result[item["reference_index"]].append(item)
    for key in result:
        result[key].sort(key=lambda value: (str(value.get("document_id", "")), int(value.get("pdf_page") or 0), str(value.get("asset_id", value.get("page_id", "")))))
    return result


# The matching strings are deliberately based on stable portions of the local
# filenames; users can add a source without changing the manifest algorithm.
DEFAULT_DOCUMENT_METADATA: Tuple[Mapping[str, Any], ...] = (
    {
        "match": "Digestive System Tumours.WHO Classification of Tumours.IARC.5th(2019)",
        "document_id": "WHO_DIGESTIVE_2019",
        "title": "Digestive System Tumours",
        "edition": "5th",
        "year": 2019,
        "publisher": "IARC/WHO",
        "priority": "P0",
    },
    {
        "match": "Diagnostic Pathology Gastrointestinal 3e",
        "document_id": "DIAGNOSTIC_PATHOLOGY_GI_3E",
        "title": "Diagnostic Pathology Gastrointestinal",
        "edition": "3e",
        "year": 2019,
        "publisher": "Elsevier",
        "priority": "P1",
    },
    {
        "match": "Diagnostic Pathology Gastrointestinal 2e",
        "document_id": "DIAGNOSTIC_PATHOLOGY_GI_2E",
        "title": "Diagnostic Pathology Gastrointestinal",
        "edition": "2e",
        "year": 2015,
        "publisher": "Elsevier",
        "priority": "P1",
    },
    {
        "match": "Morson",
        "document_id": "MORSON_DAWSON_2013",
        "title": "Morson and Dawson's Gastrointestinal Pathology",
        "edition": "6th",
        "year": 2013,
        "publisher": "Wiley-Blackwell",
        "priority": "P1",
    },
    {
        "match": "2015",
        "document_id": "DIFFERENTIAL_DIAGNOSES_2015",
        "title": "消化道外科病理鉴别诊断",
        "edition": "1st",
        "year": 2015,
        "publisher": "Elsevier",
        "priority": "P0",
    },
    {
        "match": "肠道病理诊断图谱",
        "document_id": "INTESTINAL_PATHOLOGY_ATLAS_2019",
        "title": "Atlas of Intestinal Pathology",
        "edition": "1st",
        "year": 2019,
        "publisher": None,
        "priority": "P0",
    },
    {
        "match": "Pathology and Genetics of Tumours of the Digestive",
        "document_id": "WHO_DIGESTIVE_2000",
        "title": "Pathology and Genetics of Tumours of the Digestive System",
        "edition": "1st",
        "year": 2000,
        "publisher": "IARC/WHO",
        "priority": "P2",
    },
)


def _tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise SourceManifestError("Required external tool is unavailable: {0}".format(name))
    return path


def _run(argv: Sequence[str], timeout: int, check: bool = True) -> subprocess.CompletedProcess:
    try:
        result = subprocess.run(
            list(argv),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            shell=False,
            timeout=timeout,
            universal_newlines=True,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SourceManifestError("External command failed: {0}".format(" ".join(argv))) from exc
    if check and result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise SourceManifestError(
            "External command returned {0}: {1}: {2}".format(
                result.returncode, " ".join(argv), detail[:500]
            )
        )
    return result


def _resolve_source(root: Path, value: Path) -> Path:
    root = root.expanduser().resolve()
    candidate = value if value.is_absolute() else root / value
    resolved = candidate.expanduser().resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise SourceManifestError("Source path escapes source root: {0}".format(value)) from exc
    if not resolved.is_file():
        raise SourceManifestError("Source is not a regular file: {0}".format(resolved))
    return resolved


def sha256_file(path: os.PathLike, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)


def _pdfinfo_fields(stdout: str) -> Dict[str, str]:
    fields: Dict[str, str] = {}
    for line in stdout.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        fields[key.strip()] = value.strip()
    return fields


def _metadata_for(filename: str) -> Dict[str, Any]:
    lower = filename.casefold()
    for entry in DEFAULT_DOCUMENT_METADATA:
        if str(entry["match"]).casefold() in lower:
            return {key: value for key, value in entry.items() if key != "match"}
    stem = Path(filename).stem
    slug = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^A-Za-z0-9]+", "_", slug).strip("_").upper() or "SOURCE"
    return {
        "document_id": slug,
        "title": stem,
        "edition": None,
        "year": None,
        "publisher": None,
        "priority": "UNSPECIFIED",
    }


def _image_count(pdfimages: str, path: Path, timeout: int) -> Tuple[int, Optional[str]]:
    result = _run([pdfimages, "-list", str(path)], timeout, check=False)
    count = 0
    for line in result.stdout.splitlines():
        stripped = line.strip()
        if stripped and stripped[0].isdigit():
            count += 1
    warning = None
    if result.returncode:
        warning = (result.stderr or "pdfimages failed").strip()[:500]
    return count, warning


def _text_status(
    pdftotext: str, path: Path, page_count: int, timeout: int
) -> Tuple[str, Optional[str]]:
    # Covers often have no text layer even when the body is native text.  Probe
    # the first, middle and last page so the manifest does not misclassify those
    # books as OCR-only.  Three deterministic probes are enough for a source
    # manifest; the candidate-page stage performs the full extraction.
    probe_pages = sorted(set((1, max(1, page_count // 2), page_count)))
    statuses = []
    warnings = []
    for page in probe_pages:
        result = _run(
            [
                pdftotext,
                "-f",
                str(page),
                "-l",
                str(page),
                "-layout",
                "-enc",
                "UTF-8",
                str(path),
                "-",
            ],
            timeout,
            check=False,
        )
        statuses.append(bool(result.stdout.strip()))
        if result.returncode:
            warnings.append((result.stderr or "pdftotext failed").strip()[:500])
    if all(statuses):
        status = "native_text"
    elif any(statuses):
        status = "mixed"
    else:
        status = "ocr"
    return status, ("; ".join(item for item in warnings if item) or None)


def build_source_manifest(
    source_dir: os.PathLike,
    output_path: Optional[os.PathLike] = None,
    *,
    timeout: int = 600,
) -> List[Dict[str, Any]]:
    """Inspect PDFs below ``source_dir`` and optionally write JSONL rows.

    The output is stable for a fixed source tree: relative POSIX paths, sorted rows,
    content hashes and no timestamps.  The input files are never opened for write.
    """

    root = Path(source_dir).expanduser().resolve()
    if not root.is_dir():
        raise SourceManifestError("Source directory does not exist: {0}".format(root))
    pdfinfo = _tool("pdfinfo")
    pdfimages = _tool("pdfimages")
    pdftotext = _tool("pdftotext")
    rows: List[Dict[str, Any]] = []
    # Include upper-case extensions while keeping one deterministic row per file.
    paths = sorted(
        {path for pattern in ("*.pdf", "*.PDF") for path in root.rglob(pattern)},
        key=lambda item: item.as_posix().casefold(),
    )
    for path in paths:
        resolved = _resolve_source(root, path)
        info_result = _run([pdfinfo, str(resolved)], timeout)
        info = _pdfinfo_fields(info_result.stdout)
        try:
            page_count = int(info.get("Pages", "0"))
        except ValueError as exc:
            raise SourceManifestError("Invalid page count for {0}".format(resolved)) from exc
        if page_count <= 0:
            raise SourceManifestError("PDF has no pages: {0}".format(resolved))
        image_count, image_warning = _image_count(pdfimages, resolved, timeout)
        text_status, text_warning = _text_status(pdftotext, resolved, page_count, timeout)
        metadata = _metadata_for(resolved.name)
        warnings = [item for item in (image_warning, text_warning) if item]
        rows.append(
            {
                "manifest_schema_version": "morphology_source_manifest_v1",
                "document_id": metadata["document_id"],
                "title": metadata["title"],
                "edition": metadata.get("edition"),
                "year": metadata.get("year"),
                "publisher": metadata.get("publisher"),
                "priority": metadata.get("priority", "UNSPECIFIED"),
                "rights_status": "unknown",
                "usage_boundary": "internal_research_only_pending_rights_review",
                "source_path": resolved.relative_to(root).as_posix(),
                "sha256": sha256_file(resolved),
                "byte_size": resolved.stat().st_size,
                "page_count": page_count,
                "text_extraction_status": text_status,
                "image_extraction_status": "embedded" if image_count else "rendered",
                "image_object_count": image_count,
                "pdfinfo_encrypted": info.get("Encrypted", ""),
                "pdf_version": info.get("PDF version", "unknown"),
                "page_size": info.get("Page size", "unknown"),
                "pdfinfo_title": info.get("Title", ""),
                "pdfinfo_author": info.get("Author", ""),
                "pdfinfo_creation_date": info.get("CreationDate", ""),
                "pdfinfo_producer": info.get("Producer"),
                "tool_warnings": warnings,
            }
        )
    rows.sort(key=lambda row: (str(row["document_id"]), str(row["source_path"])))
    if output_path is not None:
        write_jsonl(output_path, rows)
    return rows


def write_jsonl(path: os.PathLike, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write stable UTF-8 JSONL atomically, creating only the output directory."""

    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix="." + target.name + ".", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True, separators=(",", ":")))
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, str(target))
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def read_jsonl(path: os.PathLike) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise SourceManifestError("Invalid JSONL at {0}:{1}".format(path, line_number)) from exc
            if not isinstance(row, dict):
                raise SourceManifestError("JSONL row is not an object at {0}:{1}".format(path, line_number))
            result.append(row)
    return result
