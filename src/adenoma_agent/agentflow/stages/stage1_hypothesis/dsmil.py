"""Strict external UNI-DSMIL hypothesis adapter for AgentFlow v2.

The adapter deliberately stops at hypothesis seeding.  DSMIL probabilities are
not EvidenceLedger records, are not clinical probabilities, and never produce a
final diagnosis.  Missing external assets return ``model_unavailable``; present
but inconsistent assets fail validation instead of being repaired or replaced
with heuristic output.
"""

import hashlib
import importlib
import importlib.util
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


DSMIL_RESULT_SCHEMA_VERSION = "agentflow_dsmil_hypothesis_result_v3"
DSMIL_SEED_SOURCE = "UNI-DSMIL"

DSMIL_CLASS_LABELS = (
    "SSL",
    "SSLD",
    "HP",
    "TSA",
    "TSAD",
    "Unclassified serrated adenoma",
    "Tubular adenoma",
    "TAD",
    "Tubulovillous adenoma",
    "TVAD",
    "Inflammatory",
)

MORPHOLOGY_HYPOTHESES = (
    "H_SSL", "H_SSLD", "H_HP", "H_TSA", "H_TSAD", "H_USA",
    "H_TA", "H_TAD", "H_TVA", "H_TVAD", "H_INFLAMMATORY",
)

CLASS_TO_HYPOTHESIS = {
    "SSL": "H_SSL",
    "SSLD": "H_SSLD",
    "HP": "H_HP",
    "TSA": "H_TSA",
    "TSAD": "H_TSAD",
    "Unclassified serrated adenoma": "H_USA",
    "Tubular adenoma": "H_TA",
    "TAD": "H_TAD",
    "Tubulovillous adenoma": "H_TVA",
    "TVAD": "H_TVAD",
    "Inflammatory": "H_INFLAMMATORY",
}

DYSPLASIA_CLASS_TO_HYPOTHESIS = {
    "SSLD": "H_SSLD",
    "TSAD": "H_TSAD",
    "TAD": "H_TAD",
    "TVAD": "H_TVAD",
}


class DSMILError(RuntimeError):
    """Base exception for the external DSMIL boundary."""


class DSMILValidationError(DSMILError, ValueError):
    """An external artifact exists but violates the v2 contract."""


class DSMILPluginError(DSMILError):
    """The configured external plugin could not be loaded or invoked."""


class _MissingDSMILDependency(Exception):
    pass


def _bounded_probability(value: Any, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise DSMILValidationError("{0} must be numeric".format(name)) from exc
    if not math.isfinite(parsed) or parsed < 0.0 or parsed > 1.0:
        raise DSMILValidationError("{0} must be finite and in [0, 1]".format(name))
    return parsed


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(int(chunk_size))
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_payload(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_sha256(value: Any) -> bool:
    text = str(value or "")
    return len(text) == 64 and all(character in "0123456789abcdefABCDEF" for character in text)


def _diagnosis(hypothesis_id):
    from ..stage2_planning.context import PLANNING_DIAGNOSES
    return PLANNING_DIAGNOSES[hypothesis_id]


def canonical_class_map() -> Tuple[Mapping[str, Any], ...]:
    """Return the immutable canonical 11-class index/collapse definition."""

    return tuple(
        {
            "index": index,
            "label": label,
            "hypothesis_id": CLASS_TO_HYPOTHESIS[label],
            "diagnosis": _diagnosis(CLASS_TO_HYPOTHESIS[label]),
            "dysplasia_suffix": label in DYSPLASIA_CLASS_TO_HYPOTHESIS,
        }
        for index, label in enumerate(DSMIL_CLASS_LABELS)
    )


def _parse_class_map(payload: Any, *, missing_is_unavailable: bool = False) -> Tuple[str, ...]:
    if payload is None:
        if missing_is_unavailable:
            raise _MissingDSMILDependency("class_map_missing")
        raise DSMILValidationError("class_map is required")

    if isinstance(payload, Mapping) and "classes" in payload:
        payload = payload["classes"]

    labels: List[str]
    entries: Sequence[Any] = ()
    if isinstance(payload, Mapping):
        if set(str(key) for key in payload) == set(DSMIL_CLASS_LABELS):
            try:
                by_index = {int(index): str(label) for label, index in payload.items()}
            except (TypeError, ValueError) as exc:
                raise DSMILValidationError("class_map indices must be integers") from exc
        else:
            try:
                by_index = {int(index): str(label) for index, label in payload.items()}
            except (TypeError, ValueError) as exc:
                raise DSMILValidationError(
                    "class_map must map canonical labels to indices or indices to labels"
                ) from exc
        if set(by_index) != set(range(len(DSMIL_CLASS_LABELS))):
            raise DSMILValidationError("class_map indices must be contiguous 0..10")
        labels = [by_index[index] for index in range(len(DSMIL_CLASS_LABELS))]
    elif isinstance(payload, (list, tuple)):
        entries = payload
        if payload and all(isinstance(item, Mapping) for item in payload):
            by_index = {}
            for item in payload:
                if "index" not in item or "label" not in item:
                    raise DSMILValidationError("class_map entries require index and label")
                index = int(item["index"])
                if index in by_index:
                    raise DSMILValidationError("class_map contains duplicate indices")
                by_index[index] = str(item["label"])
            if set(by_index) != set(range(len(DSMIL_CLASS_LABELS))):
                raise DSMILValidationError("class_map indices must be contiguous 0..10")
            labels = [by_index[index] for index in range(len(DSMIL_CLASS_LABELS))]
        else:
            labels = [str(item) for item in payload]
    else:
        raise DSMILValidationError("class_map must be a mapping or sequence")

    if tuple(labels) != DSMIL_CLASS_LABELS:
        raise DSMILValidationError(
            "11-class map mismatch: expected {0}, got {1}".format(list(DSMIL_CLASS_LABELS), labels)
        )

    for item in entries:
        if not isinstance(item, Mapping):
            continue
        label = str(item["label"])
        if "hypothesis_id" in item and str(item["hypothesis_id"]) != CLASS_TO_HYPOTHESIS[label]:
            raise DSMILValidationError("class_map morphology collapse mismatch for {0}".format(label))
        if "dysplasia_suffix" in item and bool(item["dysplasia_suffix"]) != (
            label in DYSPLASIA_CLASS_TO_HYPOTHESIS
        ):
            raise DSMILValidationError("class_map dysplasia suffix mismatch for {0}".format(label))
    return tuple(labels)


def _probability_mapping(
    probabilities: Any,
    class_labels: Sequence[str] = DSMIL_CLASS_LABELS,
    *,
    tolerance: float = 1e-6,
) -> Dict[str, float]:
    if isinstance(probabilities, Mapping):
        if set(str(key) for key in probabilities) != set(class_labels):
            raise DSMILValidationError("probabilities must contain exactly the configured 11 classes")
        output = {
            label: _bounded_probability(probabilities[label], "probabilities.{0}".format(label))
            for label in class_labels
        }
    elif isinstance(probabilities, (list, tuple, np.ndarray)):
        if len(probabilities) != len(class_labels):
            raise DSMILValidationError("probabilities must contain exactly 11 values")
        output = {
            label: _bounded_probability(value, "probabilities[{0}]".format(index))
            for index, (label, value) in enumerate(zip(class_labels, probabilities))
        }
    else:
        raise DSMILValidationError("probabilities must be a class mapping or ordered sequence")
    total = math.fsum(output.values())
    if not math.isfinite(total) or abs(total - 1.0) > float(tolerance):
        raise DSMILValidationError(
            "DSMIL probabilities must sum to 1 within tolerance {0}; got {1}".format(tolerance, total)
        )
    return output


def direct_11class_probabilities(
    probabilities: Any,
    class_map: Any = DSMIL_CLASS_LABELS,
    *,
    tolerance: float = 1e-6,
) -> Tuple[Mapping[str, float], Mapping[str, float]]:
    """Validate and map the eleven independent classes without aggregation."""
    labels = _parse_class_map(class_map)
    values = _probability_mapping(probabilities, labels, tolerance=tolerance)
    return {CLASS_TO_HYPOTHESIS[label]: values[label] for label in labels}


def deterministic_top3(
    morphology_probabilities: Mapping[str, Any],
    tie_break_order: Sequence[str] = MORPHOLOGY_HYPOTHESES,
) -> Tuple[Tuple[str, float], ...]:
    """Rank morphology hypotheses by score, then by configured stable order."""

    if set(morphology_probabilities) != set(MORPHOLOGY_HYPOTHESES):
        raise DSMILValidationError("morphology_probabilities must contain all eleven hypotheses")
    if tuple(tie_break_order) and set(tie_break_order) != set(MORPHOLOGY_HYPOTHESES):
        raise DSMILValidationError("tie_break_order must contain each morphology hypothesis once")
    if len(tuple(tie_break_order)) != len(set(tie_break_order)):
        raise DSMILValidationError("tie_break_order contains duplicates")
    order = {hypothesis_id: index for index, hypothesis_id in enumerate(tie_break_order)}
    validated = {
        hypothesis_id: _bounded_probability(score, "morphology_probabilities.{0}".format(hypothesis_id))
        for hypothesis_id, score in morphology_probabilities.items()
    }
    ranked = sorted(validated.items(), key=lambda item: (-item[1], order[item[0]]))
    return tuple(ranked[:3])


def normalized_entropy(probabilities: Mapping[str, Any]) -> float:
    values = [_bounded_probability(value, "entropy_probability") for value in probabilities.values()]
    if not values:
        raise DSMILValidationError("entropy requires at least one probability")
    total = math.fsum(values)
    if abs(total - 1.0) > 1e-6:
        raise DSMILValidationError("entropy probabilities must sum to 1")
    entropy = -math.fsum(value * math.log(value) for value in values if value > 0.0)
    denominator = math.log(float(len(values)))
    return max(0.0, min(1.0, entropy / denominator if denominator > 0.0 else 0.0))


@dataclass(frozen=True)
class DSMILHypothesisSeed:
    seed_id: str
    source_model: str
    model_version: str
    hypothesis_id: str
    score: float
    rank: int
    evidence_ref: str
    calibration_status: str

    def __post_init__(self) -> None:
        if not self.seed_id or not self.source_model or not self.model_version or not self.evidence_ref:
            raise DSMILValidationError(
                "seed_id, source_model, model_version, and evidence_ref are required"
            )
        if self.hypothesis_id not in MORPHOLOGY_HYPOTHESES:
            raise DSMILValidationError("Unsupported DSMIL hypothesis: {0}".format(self.hypothesis_id))
        if int(self.rank) not in (1, 2, 3):
            raise DSMILValidationError("DSMIL seed rank must be 1, 2, or 3")
        if not self.calibration_status:
            raise DSMILValidationError("calibration_status is required")
        object.__setattr__(self, "score", _bounded_probability(self.score, "score"))
        object.__setattr__(self, "rank", int(self.rank))

    def to_dict(self) -> Mapping[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DSMILAdapterResult:
    case_id: str
    status: str
    dsmil_prediction: Mapping[str, float] = field(default_factory=dict)
    morphology_probabilities: Mapping[str, float] = field(default_factory=dict)
    top3_morphology_hypotheses: Tuple[DSMILHypothesisSeed, ...] = field(default_factory=tuple)
    normalized_entropy: Optional[float] = None
    checkpoint: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    calibration_status: str = "not_available"
    unavailable_reason: Optional[str] = None
    global_morphology: Tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    schema_version: str = DSMIL_RESULT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.case_id:
            raise DSMILValidationError("case_id is required")
        if self.status not in ("available", "model_unavailable"):
            raise DSMILValidationError("Unsupported DSMIL result status: {0}".format(self.status))
        seeds = tuple(self.top3_morphology_hypotheses)
        object.__setattr__(self, "top3_morphology_hypotheses", seeds)
        object.__setattr__(self, "dsmil_prediction", dict(self.dsmil_prediction or {}))
        object.__setattr__(self, "morphology_probabilities", dict(self.morphology_probabilities or {}))
        object.__setattr__(self, "checkpoint", dict(self.checkpoint or {}))
        object.__setattr__(self, "provenance", dict(self.provenance or {}))
        object.__setattr__(self, "global_morphology", tuple(dict(row) for row in self.global_morphology))
        if self.status == "available":
            if len(seeds) != 3 or tuple(seed.rank for seed in seeds) != (1, 2, 3):
                raise DSMILValidationError("An available DSMIL result requires ranked top-3 seeds")
            if len({seed.hypothesis_id for seed in seeds}) != 3:
                raise DSMILValidationError("DSMIL top-3 seeds must use distinct hypotheses")
            if set(self.dsmil_prediction) != set(DSMIL_CLASS_LABELS):
                raise DSMILValidationError("Available result requires all 11 class probabilities")
            if set(self.morphology_probabilities) != set(MORPHOLOGY_HYPOTHESES):
                raise DSMILValidationError("Available result requires all eleven morphology probabilities")
            if self.normalized_entropy is None:
                raise DSMILValidationError("Available result requires normalized_entropy")
            _bounded_probability(self.normalized_entropy, "normalized_entropy")
            _probability_mapping(self.dsmil_prediction)
            morphology = {
                hypothesis_id: _bounded_probability(
                    self.morphology_probabilities[hypothesis_id],
                    "morphology_probabilities.{0}".format(hypothesis_id),
                )
                for hypothesis_id in MORPHOLOGY_HYPOTHESES
            }
            if abs(math.fsum(morphology.values()) - 1.0) > 1e-6:
                raise DSMILValidationError("Morphology probabilities must sum to 1")
            if abs(
                float(self.normalized_entropy) - normalized_entropy(morphology)
            ) > 1e-6:
                raise DSMILValidationError(
                    "normalized_entropy does not match morphology probabilities"
                )
            expected_top_scores = sorted(morphology.values(), reverse=True)[:3]
            actual_top_scores = [morphology[seed.hypothesis_id] for seed in seeds]
            if any(
                abs(actual - expected) > 1e-9
                for actual, expected in zip(actual_top_scores, expected_top_scores)
            ):
                raise DSMILValidationError("DSMIL seeds do not represent the morphology top-3")
            for seed in seeds:
                if abs(seed.score - morphology[seed.hypothesis_id]) > 1e-9:
                    raise DSMILValidationError("DSMIL seed score does not match morphology probability")
            if not self.checkpoint or not self.provenance:
                raise DSMILValidationError(
                    "Available result requires checkpoint and provenance metadata"
                )
            if not self.calibration_status:
                raise DSMILValidationError("Available result requires calibration_status")
            if self.unavailable_reason is not None:
                raise DSMILValidationError("Available result cannot have unavailable_reason")
        else:
            if seeds or self.dsmil_prediction or self.morphology_probabilities:
                raise DSMILValidationError("model_unavailable result cannot contain synthetic predictions")
            if not self.unavailable_reason:
                raise DSMILValidationError("model_unavailable result requires unavailable_reason")

    @property
    def seeds(self) -> Tuple[DSMILHypothesisSeed, ...]:
        return self.top3_morphology_hypotheses

    @property
    def hypothesis_seeds(self) -> Tuple[DSMILHypothesisSeed, ...]:
        return self.top3_morphology_hypotheses

    @property
    def dsmil_hypothesis_seed(self) -> Tuple[DSMILHypothesisSeed, ...]:
        return self.top3_morphology_hypotheses

    def to_dict(self) -> Mapping[str, Any]:
        seeds = [seed.to_dict() for seed in self.top3_morphology_hypotheses]
        return {
            "schema_version": self.schema_version,
            "case_id": self.case_id,
            "status": self.status,
            "dsmil_prediction": dict(self.dsmil_prediction),
            "morphology_probabilities": dict(self.morphology_probabilities),
            "top3_morphology_hypotheses": seeds,
            "hypothesis_seeds": seeds,
            "seeds": seeds,
            "normalized_entropy": self.normalized_entropy,
            "checkpoint": dict(self.checkpoint),
            "provenance": dict(self.provenance),
            "calibration_status": self.calibration_status,
            "unavailable_reason": self.unavailable_reason,
        }


@dataclass(frozen=True)
class _ManifestIdentity:
    path: Path
    sha256: str
    case_id: str
    patch_ids: Tuple[str, ...]


@dataclass(frozen=True)
class _ValidatedUNICache:
    directory: Path
    features_path: Path
    index_path: Path
    metadata_path: Path
    features_sha256: str
    index_sha256: str
    feature_dim: int
    patch_ids: Tuple[str, ...]
    features: Any
    metadata: Mapping[str, Any]


def _iter_jsonl(path: Path) -> Iterable[Tuple[int, Mapping[str, Any]]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DSMILValidationError(
                    "Invalid JSONL at {0}:{1}: {2}".format(path, line_number, exc)
                ) from exc
            if not isinstance(payload, Mapping):
                raise DSMILValidationError(
                    "JSONL row must be an object at {0}:{1}".format(path, line_number)
                )
            yield line_number, payload


def _row_case_id(row: Mapping[str, Any], *, required: bool = True) -> str:
    for key in ("case_id", "case_alias", "slide_id"):
        value = str(row.get(key, "")).strip()
        if value:
            return value
    if required:
        raise DSMILValidationError("case_id (or case_alias/slide_id) is required")
    return ""


def _load_manifest(case_id: str, manifest_path: Path) -> _ManifestIdentity:
    path = Path(manifest_path)
    if not path.is_file():
        raise _MissingDSMILDependency("manifest_missing:{0}".format(path))
    patch_ids = []
    seen = set()
    for line_number, row in _iter_jsonl(path):
        row_case_id = _row_case_id(row)
        if row_case_id != case_id:
            continue
        patch_id = str(row.get("patch_id", "")).strip()
        if not patch_id:
            raise DSMILValidationError("manifest row {0} has no patch_id".format(line_number))
        if patch_id in seen:
            raise DSMILValidationError("manifest contains duplicate patch_id: {0}".format(patch_id))
        seen.add(patch_id)
        patch_ids.append(patch_id)
    if not patch_ids:
        raise DSMILValidationError("manifest contains no patches for case_id {0}".format(case_id))
    return _ManifestIdentity(
        path=path.resolve(),
        sha256=_sha256_file(path),
        case_id=case_id,
        patch_ids=tuple(patch_ids),
    )


_ALLOWED_LABEL_FLAGS = {"labelsincache", "labelsreadbyencoder"}
_FORBIDDEN_CACHE_KEYS = {
    "label",
    "labels",
    "classlabel",
    "classlabels",
    "labelindex",
    "classindex",
    "classmap",
    "groundtruth",
    "diagnosis",
    "diagnosticlabel",
    "grade",
    "outcome",
    "target",
    "supervision",
    "annotationlabel",
}


def _normalized_key(value: Any) -> str:
    return "".join(character for character in str(value).lower() if character.isalnum())


def _reject_feature_label_leakage(value: Any, path: str = "cache") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized = _normalized_key(key)
            child_path = "{0}.{1}".format(path, key)
            if normalized in _ALLOWED_LABEL_FLAGS:
                if child is not False:
                    raise DSMILValidationError(
                        "Feature-label leakage guard requires {0}=false".format(child_path)
                    )
            elif (
                normalized in _FORBIDDEN_CACHE_KEYS
                or "groundtruth" in normalized
                or "diagnosis" in normalized
                or "label" in normalized
                or normalized.endswith("grade")
                or "outcome" in normalized
                or "annotation" in normalized
            ):
                raise DSMILValidationError(
                    "Feature-label leakage field is forbidden in UNI cache: {0}".format(child_path)
                )
            _reject_feature_label_leakage(child, child_path)
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _reject_feature_label_leakage(child, "{0}[{1}]".format(path, index))


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise DSMILValidationError("Invalid JSON at {0}: {1}".format(path, exc)) from exc
    if not isinstance(payload, Mapping):
        raise DSMILValidationError("JSON document must be an object: {0}".format(path))
    return payload


def _required_hash(payload: Mapping[str, Any], names: Sequence[str], label: str) -> str:
    value = ""
    for name in names:
        if payload.get(name):
            value = str(payload[name])
            break
    if not _is_sha256(value):
        raise DSMILValidationError("{0} must be a 64-character SHA-256 digest".format(label))
    return value.lower()


def _validate_declared_hashes(
    payload: Mapping[str, Any],
    names: Sequence[str],
    expected: str,
    label: str,
    *,
    require_one: bool = False,
) -> None:
    declared = [(name, payload[name]) for name in names if payload.get(name) is not None]
    if require_one and not declared:
        raise DSMILValidationError("{0} is required".format(label))
    for name, value in declared:
        if not _is_sha256(value) or str(value).lower() != expected:
            raise DSMILValidationError("{0} mismatch in {1}".format(label, name))


def _resolve_cache_directory(cache_root: Path, case_id: str, filenames: Mapping[str, str]) -> Path:
    root = Path(cache_root)
    feature_name = filenames["features"]
    index_name = filenames["index"]
    metadata_name = filenames["metadata"]
    if all((root / name).is_file() for name in (feature_name, index_name, metadata_name)):
        return root.resolve()
    candidate = root / case_id
    if all((candidate / name).is_file() for name in (feature_name, index_name, metadata_name)):
        return candidate.resolve()
    raise _MissingDSMILDependency("uni_feature_cache_missing:{0}".format(root))


def validate_uni_feature_cache(
    cache_root: Path,
    case_id: str,
    manifest_path: Path,
    *,
    expected_feature_dim: Optional[int] = None,
    features_filename: str = "features.npy",
    index_filename: str = "index.jsonl",
    metadata_filename: str = "metadata.json",
) -> Mapping[str, Any]:
    """Validate a label-free UNI cache against the canonical manifest.

    The cache layout follows the repository's existing embedding convention:
    ``features.npy``, ``index.jsonl``, and ``metadata.json``.  The returned
    mapping is provenance only; the feature matrix is kept internal to adapter
    execution.
    """

    manifest = _load_manifest(str(case_id), Path(manifest_path))
    cache = _validate_uni_feature_cache(
        Path(cache_root),
        manifest,
        expected_feature_dim=expected_feature_dim,
        filenames={
            "features": str(features_filename),
            "index": str(index_filename),
            "metadata": str(metadata_filename),
        },
    )
    return {
        "case_id": str(case_id),
        "cache_dir": str(cache.directory),
        "item_count": len(cache.patch_ids),
        "patch_ids": list(cache.patch_ids),
        "feature_dim": cache.feature_dim,
        "manifest_sha256": manifest.sha256,
        "uni_feature_cache_sha256": cache.features_sha256,
        "uni_feature_index_sha256": cache.index_sha256,
        "labels_in_cache": False,
    }


def _validate_uni_feature_cache(
    cache_root: Path,
    manifest: _ManifestIdentity,
    *,
    expected_feature_dim: Optional[int],
    filenames: Mapping[str, str],
) -> _ValidatedUNICache:
    directory = _resolve_cache_directory(cache_root, manifest.case_id, filenames)
    features_path = directory / filenames["features"]
    index_path = directory / filenames["index"]
    metadata_path = directory / filenames["metadata"]
    metadata = _read_json(metadata_path)
    rows = [row for _line_number, row in _iter_jsonl(index_path)]
    _reject_feature_label_leakage(metadata, "metadata")
    _reject_feature_label_leakage(rows, "index")
    if metadata.get("labels_in_cache") is not False:
        raise DSMILValidationError("UNI feature metadata must explicitly set labels_in_cache=false")

    metadata_case_id = _row_case_id(metadata)
    if metadata_case_id != manifest.case_id:
        raise DSMILValidationError(
            "UNI cache case_id mismatch: expected {0}, got {1}".format(
                manifest.case_id, metadata_case_id
            )
        )
    manifest_hash = _required_hash(
        metadata,
        ("manifest_sha256", "source_manifest_sha256"),
        "UNI cache manifest_sha256",
    )
    if manifest_hash != manifest.sha256:
        raise DSMILValidationError("UNI cache manifest hash mismatch")
    _validate_declared_hashes(
        metadata,
        ("manifest_sha256", "source_manifest_sha256"),
        manifest.sha256,
        "UNI cache manifest hash",
        require_one=True,
    )

    features_sha256 = _sha256_file(features_path)
    index_sha256 = _sha256_file(index_path)
    declared_features_hash = _required_hash(
        metadata,
        ("features_sha256", "uni_feature_cache_sha256"),
        "UNI cache features_sha256",
    )
    declared_index_hash = _required_hash(
        metadata,
        ("index_sha256", "uni_feature_index_sha256"),
        "UNI cache index_sha256",
    )
    if declared_features_hash != features_sha256:
        raise DSMILValidationError("UNI features.npy hash mismatch")
    if declared_index_hash != index_sha256:
        raise DSMILValidationError("UNI index.jsonl hash mismatch")
    _validate_declared_hashes(
        metadata,
        ("features_sha256", "uni_feature_cache_sha256"),
        features_sha256,
        "UNI feature cache hash",
        require_one=True,
    )
    _validate_declared_hashes(
        metadata,
        ("index_sha256", "uni_feature_index_sha256"),
        index_sha256,
        "UNI feature index hash",
        require_one=True,
    )

    try:
        # NumPy 1.x on Python 3.6 requires a string path for mmap loading;
        # ``Path`` is accepted by newer NumPy releases but fails here before
        # the cache identity/order checks can run.
        features = np.load(str(features_path), allow_pickle=False, mmap_mode="r")
    except Exception as exc:
        raise DSMILValidationError("Cannot read numeric UNI feature cache: {0}".format(exc)) from exc
    if features.ndim != 2 or features.shape[0] <= 0 or features.shape[1] <= 0:
        raise DSMILValidationError("UNI features must be a non-empty 2D matrix")
    if not np.issubdtype(features.dtype, np.number):
        raise DSMILValidationError("UNI features must use a numeric dtype")
    if not np.isfinite(features).all():
        raise DSMILValidationError("UNI feature cache contains NaN or Inf")
    feature_dim = int(features.shape[1])
    try:
        metadata_dim = int(metadata.get("feature_dim", metadata.get("embedding_dim", 0)))
    except (TypeError, ValueError) as exc:
        raise DSMILValidationError("UNI metadata feature_dim must be an integer") from exc
    if metadata_dim <= 0 or metadata_dim != feature_dim:
        raise DSMILValidationError("UNI metadata/array feature dimensions disagree")
    if expected_feature_dim is not None and feature_dim != int(expected_feature_dim):
        raise DSMILValidationError(
            "UNI feature dimension mismatch: expected {0}, got {1}".format(
                int(expected_feature_dim), feature_dim
            )
        )
    try:
        item_count = int(metadata.get("item_count", -1))
    except (TypeError, ValueError) as exc:
        raise DSMILValidationError("UNI metadata item_count must be an integer") from exc
    if item_count != features.shape[0] or len(rows) != features.shape[0]:
        raise DSMILValidationError("UNI features/index/metadata item counts disagree")

    patch_ids = []
    for feature_row, row in enumerate(rows):
        if _row_case_id(row) != manifest.case_id:
            raise DSMILValidationError("Cross-case patch contamination in UNI cache")
        patch_id = str(row.get("patch_id", "")).strip()
        if not patch_id:
            raise DSMILValidationError("UNI cache index row has no patch_id")
        try:
            actual_feature_row = int(row.get("feature_row", -1))
        except (TypeError, ValueError) as exc:
            raise DSMILValidationError("UNI feature_row must be an integer") from exc
        if actual_feature_row != feature_row:
            raise DSMILValidationError("UNI feature_row is not contiguous or ordered")
        if row.get("manifest_sha256") and str(row["manifest_sha256"]).lower() != manifest.sha256:
            raise DSMILValidationError("UNI index row manifest hash mismatch")
        patch_ids.append(patch_id)
    if len(set(patch_ids)) != len(patch_ids):
        raise DSMILValidationError("UNI cache contains duplicate patch_id values")
    if tuple(patch_ids) != manifest.patch_ids:
        raise DSMILValidationError(
            "UNI cache patch identity/order mismatch: expected {0}, got {1}".format(
                list(manifest.patch_ids), patch_ids
            )
        )
    declared_patch_ids = metadata.get("patch_ids")
    if declared_patch_ids is not None and tuple(str(value) for value in declared_patch_ids) != manifest.patch_ids:
        raise DSMILValidationError("UNI metadata patch_ids do not match manifest order")

    return _ValidatedUNICache(
        directory=directory,
        features_path=features_path,
        index_path=index_path,
        metadata_path=metadata_path,
        features_sha256=features_sha256,
        index_sha256=index_sha256,
        feature_dim=feature_dim,
        patch_ids=tuple(patch_ids),
        features=features,
        metadata=dict(metadata),
    )


def _first(payload: Mapping[str, Any], names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        if name in payload and payload[name] is not None:
            return payload[name]
    return default


def _prediction_envelope(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    nested = payload.get("dsmil_prediction")
    if isinstance(nested, Mapping):
        merged = dict(payload)
        merged.pop("dsmil_prediction", None)
        merged.update(nested)
        return merged
    return payload


def _prediction_checkpoint(payload: Mapping[str, Any]) -> Tuple[str, Optional[str]]:
    checkpoint = payload.get("checkpoint")
    checkpoint_id = None
    checkpoint_hash = _first(payload, ("checkpoint_sha256", "model_checkpoint_sha256"), "")
    if isinstance(checkpoint, Mapping):
        checkpoint_hash = checkpoint_hash or _first(checkpoint, ("sha256", "checkpoint_sha256"), "")
        checkpoint_id = str(_first(checkpoint, ("id", "name", "path"), "") or "") or None
    elif checkpoint:
        checkpoint_id = str(checkpoint)
    if not _is_sha256(checkpoint_hash):
        raise DSMILValidationError("checkpoint_sha256 must be a 64-character SHA-256 digest")
    return str(checkpoint_hash).lower(), checkpoint_id


def _load_prediction_row(path: Path, case_id: str) -> Tuple[Mapping[str, Any], int, str]:
    if not Path(path).is_file():
        raise _MissingDSMILDependency("prediction_jsonl_missing:{0}".format(path))
    matches = []
    for line_number, row in _iter_jsonl(path):
        if _row_case_id(row) == case_id:
            matches.append((line_number, row))
    if not matches:
        raise _MissingDSMILDependency("prediction_missing_for_case:{0}".format(case_id))
    if len(matches) != 1:
        raise DSMILValidationError("Prediction JSONL contains duplicate rows for {0}".format(case_id))
    line_number, row = matches[0]
    return row, line_number, _sha256_file(path)


def predict_pretrained(*, features: np.ndarray, context: Mapping[str, Any]) -> Mapping[str, Any]:
    """Run the baseline single-stream checkpoint and reorder its training labels.

    Uses the original model implementation and the evaluation rule from
    train_dsmil_single_11class.py: softmax((bag + max-instance logits) / 2).
    Torch is loaded only when this predictor is invoked.
    """
    import torch

    checkpoint = Path(context["checkpoint_path"])
    options = dict(context.get("pretrained") or {})
    model_source = Path(options.get("model_source", "/data1/yuexin/Adenoma-baselines-v1/dsmil/model.py"))
    model_config = _read_json(checkpoint.parent / "dsmil_model_config.json")
    experiment = _read_json(checkpoint.parent / "experiment_config.json")
    training_labels = (
        "ssl", "hp", "TSA", "USA", "TA", "TVA", "IP",
        "ssl with highgrade dysplasia", "TSA with highgrade dysplasia",
        "TA with highgrade dysplasia", "TVA with highgrade dysplasia",
    )
    if tuple(experiment.get("task_spec", {}).get("class_names", ())) != training_labels:
        raise DSMILValidationError("Pretrained DSMIL training class order mismatch")
    if model_config["n_classes"] != 11 or model_config["embed_dim"] != context["feature_dim"]:
        raise DSMILValidationError("Pretrained DSMIL class count or feature dimension mismatch")
    if "checkpoint_fold" in options and model_config["fold"] != options["checkpoint_fold"]:
        raise DSMILValidationError("Pretrained DSMIL checkpoint fold mismatch")
    if options.get("magnification") and Path(experiment["feature_dir"]).name != options["magnification"]:
        raise DSMILValidationError("Pretrained DSMIL checkpoint magnification mismatch")
    module = _module_from_path(str(model_source))
    model = module.SingleStreamDSMIL(
        embed_dim=model_config["embed_dim"], hidden_dim=model_config["hidden_dim"],
        n_classes=11, attn_dim=model_config["attn_dim"], dropout=model_config["drop_out"],
    )
    device = torch.device(options.get("device", "cpu"))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.to(device).eval()
    with torch.inference_mode():
        output = model(torch.tensor(np.asarray(features), dtype=torch.float32, device=device))
        logits = 0.5 * (output["bag_logits"] + output["max_instance_logits"])
        probabilities = torch.softmax(logits, dim=1)[0].cpu().tolist()
    # Agent order: SSL, SSLD, HP, TSA, TSAD, USA, TA, TAD, TVA, TVAD, IP.
    permutation = (0, 7, 1, 2, 8, 3, 4, 9, 5, 10, 6)
    return {
        **dict(context),
        "probabilities": [probabilities[index] for index in permutation],
        "calibration_status": "uncalibrated_external_validation_only",
        "provenance": {
            "model_source": str(model_source),
            "training_class_labels": list(training_labels), "canonical_permutation": list(permutation),
            "fusion": "softmax(0.5 * (bag_logits + max_instance_logits))",
            "checkpoint_fold": model_config["fold"], "device": str(device),
            "split_manifest": options.get("split_manifest"),
        },
    }


def _module_from_path(plugin_path: str) -> ModuleType:
    candidate = Path(plugin_path)
    if candidate.suffix == ".py" or candidate.exists():
        if not candidate.is_file():
            raise _MissingDSMILDependency("plugin_missing:{0}".format(plugin_path))
        module_name = "adenoma_agent_external_dsmil_{0}".format(_sha256_file(candidate)[:16])
        spec = importlib.util.spec_from_file_location(module_name, str(candidate.resolve()))
        if spec is None or spec.loader is None:
            raise DSMILPluginError("Cannot create module spec for DSMIL plugin")
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            raise DSMILPluginError("Cannot import DSMIL plugin: {0}".format(exc)) from exc
        return module
    try:
        return importlib.import_module(plugin_path)
    except ModuleNotFoundError as exc:
        raise _MissingDSMILDependency("plugin_missing:{0}".format(plugin_path)) from exc
    except Exception as exc:
        raise DSMILPluginError("Cannot import DSMIL plugin: {0}".format(exc)) from exc


class DSMILHypothesisAdapter:
    """Validate an external DSMIL prediction and produce deterministic seeds."""

    def __init__(self, config: Optional[Mapping[str, Any]] = None):
        if config is None:
            default_path = Path(__file__).resolve().parents[5] / "configs" / "agentflow" / "dsmil_pretrained_10x_fold0.json"
            config = _read_json(default_path) if default_path.is_file() else {}
        self.config = dict(config)

    @classmethod
    def from_json(cls, path: Path) -> "DSMILHypothesisAdapter":
        candidate = Path(path)
        if not candidate.is_file():
            raise FileNotFoundError("DSMIL adapter config is missing: {0}".format(candidate))
        return cls(_read_json(candidate))

    def _unavailable(self, case_id: str, reason: str, **provenance: Any) -> DSMILAdapterResult:
        return DSMILAdapterResult(
            case_id=str(case_id),
            status="model_unavailable",
            provenance={
                "fallback_used": False,
                "synthetic_prediction_used": False,
                "hypothesis_seed_is_evidence": False,
                **provenance,
            },
            unavailable_reason=str(reason),
        )

    def _configured_path(self, explicit: Optional[Path], names: Sequence[str]) -> Optional[Path]:
        if explicit is not None and str(explicit).strip():
            return Path(explicit)
        value = _first(self.config, names)
        if value is None or not str(value).strip():
            return None
        return Path(str(value))

    def _cache_filenames(self) -> Mapping[str, str]:
        configured = dict(self.config.get("cache_files") or {})
        return {
            "features": str(configured.get("features", "features.npy")),
            "index": str(configured.get("index", "index.jsonl")),
            "metadata": str(configured.get("metadata", "metadata.json")),
        }

    def _tie_break_order(self) -> Tuple[str, ...]:
        configured = self.config.get("tie_break_order", MORPHOLOGY_HYPOTHESES)
        order = tuple(str(value) for value in configured)
        if len(order) != len(MORPHOLOGY_HYPOTHESES) or set(order) != set(MORPHOLOGY_HYPOTHESES):
            raise DSMILValidationError("Configured tie_break_order must contain all eleven hypotheses")
        return order

    def _load_plugin_predictor(
        self,
        plugin_path: Optional[Path],
        predictor: Optional[Callable[..., Mapping[str, Any]]],
    ) -> Tuple[Callable[..., Mapping[str, Any]], Mapping[str, Any]]:
        if predictor is not None:
            identity = "{0}.{1}".format(
                getattr(predictor, "__module__", predictor.__class__.__module__),
                getattr(predictor, "__qualname__", predictor.__class__.__qualname__),
            )
            return predictor, {"plugin_type": "injected_callable", "plugin_id": identity}
        if plugin_path is None:
            raise _MissingDSMILDependency("plugin_missing")
        module = _module_from_path(str(plugin_path))
        callable_name = str(self.config.get("plugin_callable", "predict"))
        callback = getattr(module, callable_name, None)
        if callback is None or not callable(callback):
            raise DSMILPluginError(
                "DSMIL plugin has no callable {0}".format(callable_name)
            )
        provenance = {
            "plugin_type": "python_module",
            "plugin_id": str(plugin_path),
            "plugin_callable": callable_name,
        }
        if Path(plugin_path).is_file():
            provenance["plugin_sha256"] = _sha256_file(Path(plugin_path))
        return callback, provenance

    def _validate_external_prediction(
        self,
        raw_payload: Mapping[str, Any],
        manifest: _ManifestIdentity,
        cache: _ValidatedUNICache,
        *,
        mode: str,
        checkpoint_path: Optional[Path],
    ) -> Mapping[str, Any]:
        payload = _prediction_envelope(raw_payload)
        require_echo = mode == "prediction_jsonl"

        echoed_case_id = _row_case_id(payload, required=require_echo)
        if echoed_case_id and echoed_case_id != manifest.case_id:
            raise DSMILValidationError("DSMIL prediction case_id mismatch")

        patch_ids = _first(payload, ("patch_ids", "ordered_patch_ids"))
        if patch_ids is None and require_echo:
            raise DSMILValidationError("DSMIL prediction patch_ids are required")
        if patch_ids is not None and tuple(str(value) for value in patch_ids) != manifest.patch_ids:
            raise DSMILValidationError("DSMIL prediction patch identity/order mismatch")

        declared_manifest_hash = _first(payload, ("manifest_sha256", "source_manifest_sha256"))
        if declared_manifest_hash is None and require_echo:
            raise DSMILValidationError("DSMIL prediction manifest_sha256 is required")
        if declared_manifest_hash is not None:
            if not _is_sha256(declared_manifest_hash) or str(declared_manifest_hash).lower() != manifest.sha256:
                raise DSMILValidationError("DSMIL prediction manifest hash mismatch")
        _validate_declared_hashes(
            payload,
            ("manifest_sha256", "source_manifest_sha256"),
            manifest.sha256,
            "DSMIL prediction manifest hash",
            require_one=require_echo,
        )

        declared_cache_hash = _first(
            payload,
            ("uni_feature_cache_sha256", "features_sha256", "feature_cache_sha256"),
        )
        if declared_cache_hash is None and require_echo:
            raise DSMILValidationError("DSMIL prediction uni_feature_cache_sha256 is required")
        if declared_cache_hash is not None:
            if not _is_sha256(declared_cache_hash) or str(declared_cache_hash).lower() != cache.features_sha256:
                raise DSMILValidationError("DSMIL prediction UNI feature cache hash mismatch")
        _validate_declared_hashes(
            payload,
            ("uni_feature_cache_sha256", "features_sha256", "feature_cache_sha256"),
            cache.features_sha256,
            "DSMIL prediction UNI feature cache hash",
            require_one=require_echo,
        )

        declared_index_hash = _first(payload, ("uni_feature_index_sha256", "index_sha256"))
        if declared_index_hash is not None:
            if not _is_sha256(declared_index_hash) or str(declared_index_hash).lower() != cache.index_sha256:
                raise DSMILValidationError("DSMIL prediction UNI feature index hash mismatch")
        _validate_declared_hashes(
            payload,
            ("uni_feature_index_sha256", "index_sha256"),
            cache.index_sha256,
            "DSMIL prediction UNI feature index hash",
        )

        declared_dim = _first(payload, ("feature_dim", "embedding_dim"))
        if declared_dim is None and require_echo:
            raise DSMILValidationError("DSMIL prediction feature_dim is required")
        if declared_dim is not None:
            try:
                parsed_dim = int(declared_dim)
            except (TypeError, ValueError) as exc:
                raise DSMILValidationError("DSMIL prediction feature_dim must be an integer") from exc
            if parsed_dim != cache.feature_dim:
                raise DSMILValidationError("DSMIL prediction feature dimension mismatch")

        configured_class_map = _parse_class_map(
            self.config.get("class_map"), missing_is_unavailable=True
        )
        external_class_map = payload.get("class_map", payload.get("class_labels"))
        if external_class_map is None and require_echo:
            raise DSMILValidationError("DSMIL prediction class_map is required")
        if external_class_map is not None:
            parsed_external = _parse_class_map(external_class_map)
            if parsed_external != configured_class_map:
                raise DSMILValidationError("DSMIL prediction class_map differs from configured class_map")

        probabilities = _first(payload, ("probabilities", "class_probabilities", "probability_vector"))
        if probabilities is None:
            raise DSMILValidationError("DSMIL prediction probabilities are required")
        tolerance = float(self.config.get("probability_tolerance", 1e-6))
        class_probabilities = _probability_mapping(
            probabilities,
            configured_class_map,
            tolerance=tolerance,
        )

        source_model = str(
            _first(payload, ("source_model", "model_name"), self.config.get("source_model", "")) or ""
        ).strip()
        expected_source_model = str(self.config.get("source_model", "") or "").strip()
        if not source_model:
            raise DSMILValidationError("DSMIL source_model is required")
        if expected_source_model and source_model != expected_source_model:
            raise DSMILValidationError("DSMIL source_model does not match configured model")

        model_version = str(
            _first(payload, ("model_version", "checkpoint_version"), self.config.get("model_version", ""))
            or ""
        ).strip()
        configured_model_version = str(self.config.get("model_version", "") or "").strip()
        if not model_version:
            raise DSMILValidationError("DSMIL model_version is required")
        if configured_model_version and model_version != configured_model_version:
            raise DSMILValidationError("DSMIL model_version does not match configured version")

        if mode == "checkpoint_plugin":
            if checkpoint_path is None or not checkpoint_path.is_file():
                raise _MissingDSMILDependency("checkpoint_missing:{0}".format(checkpoint_path or ""))
            checkpoint_hash = _sha256_file(checkpoint_path)
            checkpoint_id = str(checkpoint_path.resolve())
            echoed_checkpoint_hash = _first(
                payload, ("checkpoint_sha256", "model_checkpoint_sha256")
            )
            nested_checkpoint = payload.get("checkpoint")
            if echoed_checkpoint_hash is None and isinstance(nested_checkpoint, Mapping):
                echoed_checkpoint_hash = _first(
                    nested_checkpoint, ("sha256", "checkpoint_sha256")
                )
            if echoed_checkpoint_hash is not None and (
                not _is_sha256(echoed_checkpoint_hash)
                or str(echoed_checkpoint_hash).lower() != checkpoint_hash
            ):
                raise DSMILValidationError("DSMIL plugin checkpoint hash mismatch")
        else:
            checkpoint_hash, checkpoint_id = _prediction_checkpoint(payload)
            if checkpoint_path is not None:
                if not checkpoint_path.is_file():
                    raise _MissingDSMILDependency("checkpoint_missing:{0}".format(checkpoint_path))
                if _sha256_file(checkpoint_path) != checkpoint_hash:
                    raise DSMILValidationError("Prediction checkpoint hash does not match local checkpoint")
                checkpoint_id = str(checkpoint_path.resolve())

        external_provenance = payload.get("provenance")
        if require_echo and (not isinstance(external_provenance, Mapping) or not external_provenance):
            raise DSMILValidationError("DSMIL prediction requires non-empty provenance")
        if external_provenance is not None and not isinstance(external_provenance, Mapping):
            raise DSMILValidationError("DSMIL provenance must be an object")

        calibration_status = str(
            payload.get("calibration_status", self.config.get("calibration_status", "")) or ""
        ).strip()
        if not calibration_status:
            raise DSMILValidationError("DSMIL calibration_status is required")

        return {
            "class_probabilities": class_probabilities,
            "source_model": source_model,
            "model_version": model_version,
            "checkpoint_sha256": checkpoint_hash,
            "checkpoint_id": checkpoint_id,
            "external_provenance": dict(external_provenance or {}),
            "calibration_status": calibration_status,
        }

    def _available_result(
        self,
        case_id: str,
        validated: Mapping[str, Any],
        manifest: _ManifestIdentity,
        cache: _ValidatedUNICache,
        *,
        input_mode: str,
        evidence_ref: str,
        mode_provenance: Mapping[str, Any],
    ) -> DSMILAdapterResult:
        class_probabilities = dict(validated["class_probabilities"])
        morphology = direct_11class_probabilities(
            class_probabilities,
            self.config["class_map"],
            tolerance=float(self.config.get("probability_tolerance", 1e-6)),
        )
        ranked = deterministic_top3(morphology, self._tie_break_order())
        seeds = []
        for rank, (hypothesis_id, score) in enumerate(ranked, 1):
            seed_basis = {
                "case_id": case_id,
                "model_version": validated["model_version"],
                "hypothesis_id": hypothesis_id,
                "rank": rank,
                "manifest_sha256": manifest.sha256,
                "uni_feature_cache_sha256": cache.features_sha256,
                "checkpoint_sha256": validated["checkpoint_sha256"],
            }
            seeds.append(
                DSMILHypothesisSeed(
                    seed_id="DSMIL_SEED_{0}".format(_sha256_payload(seed_basis)[:20]),
                    source_model=str(validated["source_model"]),
                    model_version=str(validated["model_version"]),
                    hypothesis_id=hypothesis_id,
                    score=score,
                    rank=rank,
                    evidence_ref=evidence_ref,
                    calibration_status=str(validated["calibration_status"]),
                )
            )
        return DSMILAdapterResult(
            case_id=case_id,
            status="available",
            dsmil_prediction=class_probabilities,
            morphology_probabilities=morphology,
            top3_morphology_hypotheses=tuple(seeds),
            normalized_entropy=normalized_entropy(morphology),
            checkpoint={
                "id": validated.get("checkpoint_id"),
                "sha256": validated["checkpoint_sha256"],
                "model_version": validated["model_version"],
            },
            provenance={
                "input_mode": input_mode,
                "manifest_path": str(manifest.path),
                "manifest_sha256": manifest.sha256,
                "patch_ids": list(manifest.patch_ids),
                "uni_feature_cache_dir": str(cache.directory),
                "uni_feature_cache_sha256": cache.features_sha256,
                "uni_feature_index_sha256": cache.index_sha256,
                "feature_dim": cache.feature_dim,
                "class_map": list(canonical_class_map()),
                "external": dict(validated.get("external_provenance") or {}),
                "fallback_used": False,
                "synthetic_prediction_used": False,
                "hypothesis_seed_is_evidence": False,
                "score_semantics": "uncalibrated_hypothesis_ordering_only",
                **dict(mode_provenance),
            },
            calibration_status=str(validated["calibration_status"]),
        )

    def _validate_magnification(self, declarations) -> None:
        expected = self.config.get("expected_magnification")
        if expected is None:
            return  # Legacy external adapters did not declare a scale contract.
        def parse(value):
            return float(str(value).strip().lower().rstrip("x").replace("p", "."))
        values = [value for value in declarations if value not in (None, "")]
        if not values:
            raise DSMILValidationError("UNI feature magnification is required for {0} DSMIL".format(expected))
        try:
            matches = all(parse(value) == parse(expected) for value in values)
        except (TypeError, ValueError) as exc:
            raise DSMILValidationError("Invalid UNI feature magnification") from exc
        if not matches:
            raise DSMILValidationError("UNI feature magnification mismatch: expected {0}, got {1}".format(expected, values))

    def run_pt(self, case_id: str, feature_path: Path, *, feature_magnification=None) -> DSMILAdapterResult:
        """Run a pretrained bag without inventing patch identities or coordinates.

        This slide-level input is intentionally separate from the manifest/cache
        boundary used for ROI review. The caller supplies the bag's case identity.
        """
        import torch

        if not isinstance(case_id, str) or not case_id.strip():
            raise DSMILValidationError("case_id is required")
        _parse_class_map(self.config.get("class_map"))
        configured_dim = int(self.config.get("expected_feature_dim", 0))
        if configured_dim != 1024:
            raise DSMILValidationError("Pretrained UNI bags require feature_dim=1024")
        checkpoint = self._configured_path(None, ("checkpoint_path", "checkpoint"))
        if checkpoint is None or not checkpoint.is_file():
            return self._unavailable(case_id, "checkpoint_missing:{0}".format(checkpoint or ""))
        source = Path(feature_path)
        resolved = source
        seen = set()
        while resolved.is_file() and resolved.stat().st_size < 512:
            if resolved.resolve() in seen:
                raise DSMILValidationError("Cyclic feature path reference")
            seen.add(resolved.resolve())
            try:
                reference = resolved.read_text(encoding="utf-8").strip()
            except UnicodeError:
                break
            if not reference or "\n" in reference or not reference.endswith(".pt"):
                break
            old_prefix = "/data15/zhengke_usb2/yuexin_data/"
            if reference.startswith(old_prefix):
                reference = "/mnt/zhengke_usb2/yuexin_data/" + reference[len(old_prefix):]
            target = Path(reference)
            resolved = target if target.is_absolute() else resolved.parent / target
        if not resolved.is_file():
            return self._unavailable(case_id, "uni_features_missing:{0}".format(resolved))
        payload = torch.load(resolved, map_location="cpu", weights_only=True)
        declarations = [feature_magnification]
        for path in (source, resolved):
            declarations.extend(part for part in path.parts if part in ("2p5x", "5x", "10x", "20x"))
        if isinstance(payload, Mapping):
            declarations.extend(payload.get(key) for key in ("magnification", "target_magnification"))
            if "case_id" in payload and str(payload["case_id"]) != case_id:
                raise DSMILValidationError("UNI feature payload case_id mismatch")
            payload = next((payload[key] for key in ("features", "feature", "x", "data")
                            if isinstance(payload.get(key), torch.Tensor)), None)
        self._validate_magnification(declarations)
        if not isinstance(payload, torch.Tensor):
            raise DSMILValidationError("UNI PT payload must contain a feature tensor")
        if payload.ndim != 2 or payload.shape[0] == 0 or payload.shape[1] != configured_dim:
            raise DSMILValidationError("UNI features must have non-empty shape [N, 1024]")
        if payload.is_complex() or payload.dtype == torch.bool or not torch.isfinite(payload).all():
            raise DSMILValidationError("UNI features must be real finite numeric values")
        features = payload.detach().float().cpu().numpy()
        if not np.isfinite(features).all():
            raise DSMILValidationError("UNI features overflow float32")
        context = {
            "case_id": case_id, "checkpoint_path": str(checkpoint.resolve()),
            "feature_dim": configured_dim, "pretrained": dict(self.config.get("pretrained") or {}),
            "source_model": self.config.get("source_model", DSMIL_SEED_SOURCE),
            "model_version": self.config.get("model_version"),
        }
        if not context["model_version"]:
            raise DSMILValidationError("model_version is required")
        output = predict_pretrained(features=features, context=context)
        probabilities = _probability_mapping(output["probabilities"])
        morphology = direct_11class_probabilities(probabilities)
        reference = "uni_pt:{0}:{1}".format(resolved.resolve(), case_id)
        seeds = tuple(DSMILHypothesisSeed(
            seed_id="DSMIL_PT_{0}_{1}".format(case_id, hypothesis_id),
            source_model=context["source_model"], model_version=context["model_version"],
            hypothesis_id=hypothesis_id, score=score, rank=rank, evidence_ref=reference,
            calibration_status=output["calibration_status"],
        ) for rank, (hypothesis_id, score) in enumerate(deterministic_top3(morphology), 1))
        return DSMILAdapterResult(
            case_id=case_id, status="available", dsmil_prediction=probabilities,
            morphology_probabilities=morphology, top3_morphology_hypotheses=seeds,
            normalized_entropy=normalized_entropy(morphology),
            checkpoint={"id": str(checkpoint.resolve()), "model_version": context["model_version"]},
            provenance={"input_mode": "uni_pt", "feature_path": str(source.resolve()),
                        "resolved_feature_path": str(resolved.resolve()), "feature_dim": configured_dim,
                        "patch_count": len(features), "case_identity_source": "caller_or_payload",
                        "roi_identity_available": False,
                        "feature_magnification": self.config.get("expected_magnification"),
                        "external": dict(output["provenance"])},
            calibration_status=output["calibration_status"],
        )

    def run(
        self,
        case_id: str,
        manifest_path: Optional[Path] = None,
        *,
        prediction_jsonl_path: Optional[Path] = None,
        uni_cache_dir: Optional[Path] = None,
        checkpoint_path: Optional[Path] = None,
        plugin_path: Optional[Path] = None,
        predictor: Optional[Callable[..., Mapping[str, Any]]] = None,
    ) -> DSMILAdapterResult:
        """Run either prediction-JSONL mode or checkpoint/plugin mode.

        Mode selection is deterministic: a configured or explicit prediction
        JSONL selects prediction mode; otherwise checkpoint/plugin mode is used
        when any plugin input is present.  No mode ever falls back to a heuristic.
        """

        case_id = str(case_id or "").strip()
        if not case_id:
            raise DSMILValidationError("case_id is required")
        try:
            _parse_class_map(self.config.get("class_map"), missing_is_unavailable=True)
            manifest_candidate = self._configured_path(
                manifest_path,
                ("manifest_path", "five_x_manifest_path"),
            )
            if manifest_candidate is None:
                raise _MissingDSMILDependency("manifest_missing")
            manifest = _load_manifest(case_id, manifest_candidate)

            cache_candidate = self._configured_path(
                uni_cache_dir,
                ("uni_cache_dir", "uni_feature_cache_root", "uni_feature_cache"),
            )
            if cache_candidate is None:
                raise _MissingDSMILDependency("uni_feature_cache_missing")
            configured_dim = self.config.get("expected_feature_dim")
            if configured_dim in (None, ""):
                raise _MissingDSMILDependency("expected_feature_dim_missing")
            try:
                expected_dim = int(configured_dim)
            except (TypeError, ValueError) as exc:
                raise DSMILValidationError("expected_feature_dim must be an integer") from exc
            if expected_dim <= 0:
                raise DSMILValidationError("expected_feature_dim must be positive")
            cache = _validate_uni_feature_cache(
                cache_candidate,
                manifest,
                expected_feature_dim=expected_dim,
                filenames=self._cache_filenames(),
            )
            if self.config.get("expected_magnification"):
                # MIL may use a different patch grid from the 5x ROI search grid.
                for _, row in _iter_jsonl(manifest_candidate):
                    if _row_case_id(row) == case_id:
                        self._validate_magnification([row.get("target_magnification")])
                metadata_scale = cache.metadata.get("magnification", cache.metadata.get("target_magnification"))
                if metadata_scale is not None:
                    self._validate_magnification([metadata_scale])

            prediction_candidate = self._configured_path(
                prediction_jsonl_path,
                ("prediction_jsonl_path", "prediction_jsonl"),
            )
            checkpoint_candidate = self._configured_path(
                checkpoint_path,
                ("checkpoint_path", "checkpoint"),
            )
            plugin_candidate = self._configured_path(
                plugin_path,
                ("plugin_path", "plugin"),
            )

            configured_mode = str(self.config.get("input_mode", "auto") or "auto")
            if configured_mode not in ("auto", "prediction_jsonl", "checkpoint_plugin"):
                raise DSMILValidationError("Unsupported DSMIL input_mode: {0}".format(configured_mode))
            if configured_mode == "prediction_jsonl" or prediction_candidate is not None:
                if prediction_candidate is None:
                    raise _MissingDSMILDependency("prediction_jsonl_missing")
                row, line_number, prediction_hash = _load_prediction_row(
                    prediction_candidate, case_id
                )
                validated = self._validate_external_prediction(
                    row,
                    manifest,
                    cache,
                    mode="prediction_jsonl",
                    checkpoint_path=checkpoint_candidate,
                )
                evidence_ref = "dsmil_prediction_jsonl:{0}:{1}".format(
                    prediction_hash, case_id
                )
                return self._available_result(
                    case_id,
                    validated,
                    manifest,
                    cache,
                    input_mode="prediction_jsonl",
                    evidence_ref=evidence_ref,
                    mode_provenance={
                        "prediction_jsonl_path": str(prediction_candidate.resolve()),
                        "prediction_jsonl_sha256": prediction_hash,
                        "prediction_jsonl_line": line_number,
                    },
                )

            if configured_mode == "checkpoint_plugin" or any(
                value is not None
                for value in (checkpoint_candidate, plugin_candidate, predictor)
            ):
                if checkpoint_candidate is None or not checkpoint_candidate.is_file():
                    raise _MissingDSMILDependency(
                        "checkpoint_missing:{0}".format(checkpoint_candidate or "")
                    )
                callback, plugin_provenance = self._load_plugin_predictor(
                    plugin_candidate, predictor
                )
                checkpoint_hash = _sha256_file(checkpoint_candidate)
                context = {
                    "case_id": case_id,
                    "patch_ids": list(manifest.patch_ids),
                    "manifest_sha256": manifest.sha256,
                    "uni_feature_cache_sha256": cache.features_sha256,
                    "uni_feature_index_sha256": cache.index_sha256,
                    "feature_dim": cache.feature_dim,
                    "class_map": list(canonical_class_map()),
                    "checkpoint_path": str(checkpoint_candidate.resolve()),
                    "checkpoint_sha256": checkpoint_hash,
                    "source_model": self.config.get("source_model", DSMIL_SEED_SOURCE),
                    "model_version": self.config.get("model_version"),
                    "pretrained": dict(self.config.get("pretrained") or {}),
                }
                try:
                    output = callback(features=cache.features, context=context)
                except DSMILValidationError:
                    raise
                except Exception as exc:
                    raise DSMILPluginError("DSMIL plugin invocation failed: {0}".format(exc)) from exc
                if not isinstance(output, Mapping):
                    raise DSMILValidationError("DSMIL plugin must return a mapping")
                validated = self._validate_external_prediction(
                    output,
                    manifest,
                    cache,
                    mode="checkpoint_plugin",
                    checkpoint_path=checkpoint_candidate,
                )
                evidence_ref = "dsmil_plugin:{0}:{1}:{2}".format(
                    checkpoint_hash, cache.features_sha256, case_id
                )
                return self._available_result(
                    case_id,
                    validated,
                    manifest,
                    cache,
                    input_mode="checkpoint_plugin",
                    evidence_ref=evidence_ref,
                    mode_provenance=plugin_provenance,
                )

            raise _MissingDSMILDependency("no_dsmil_prediction_or_plugin_configured")
        except _MissingDSMILDependency as exc:
            return self._unavailable(case_id, str(exc))
        except DSMILPluginError as exc:
            return self._unavailable(
                case_id,
                "plugin_unavailable:{0}".format(exc),
                plugin_error=str(exc),
            )


__all__ = [
    "CLASS_TO_HYPOTHESIS",
    "DSMILAdapterResult",
    "DSMIL_CLASS_LABELS",
    "DSMILError",
    "DSMILHypothesisAdapter",
    "DSMILHypothesisSeed",
    "DSMILPluginError",
    "DSMILValidationError",
    "DYSPLASIA_CLASS_TO_HYPOTHESIS",
    "MORPHOLOGY_HYPOTHESES",
    "canonical_class_map",
    "direct_11class_probabilities",
    "deterministic_top3",
    "normalized_entropy",
    "validate_uni_feature_cache",
]
