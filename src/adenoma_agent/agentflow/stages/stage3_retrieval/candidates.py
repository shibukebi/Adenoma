"""Build reviewer ROI candidates directly from the canonical mucosa manifest.

This module is deliberately independent of architecture inference and spatial
aggregation.  A manifest row supplies coordinates and acquisition provenance;
the resulting candidates merely advertise which existing reviewer questions
can be asked at each physical scale.  They do not contain morphology findings.
"""

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

from adenoma_agent.agentflow.contracts.domain import ROICandidate


_MORPHOLOGY_REVIEW_FEATURES = (
    "reviewable_mucosa",
    "serration_to_crypt_base",
    "basal_crypt_dilation",
    "surface_limited_serration",
    "straight_crypt_bases",
    "ectopic_crypt_formation",
    "slit_like_serration",
    "villous_component_present",
    "tubular_villous_mixing",
    "crowded_adenomatous_glands",
    "reactive_regenerative_change",
    "adenomatous_architecture_absent",
    "serrated_architecture_absent",
)

_MORPHOLOGY_REVIEWERS = (
    "QualityMucosaReviewer",
    "SerratedArchitectureReviewer",
    "TSAReviewer",
    "ConventionalArchitectureReviewer",
    "InflammatoryReactiveReviewer",
)

_REJECTED_QUALITY_STATUSES = frozenset(
    (
        "excluded",
        "failed",
        "invalid",
        "not_evaluable",
        "rejected",
    )
)

_SCALE_COSTS = {2.5: 0.15, 5.0: 0.25, 10.0: 0.50, 20.0: 0.75}


def _safe_token(value: Any) -> str:
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "").strip())
    return token.strip("_") or "unnamed"


def _finite(value: Any, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        raise ValueError("{0} must be finite".format(name))
    if not math.isfinite(parsed):
        raise ValueError("{0} must be finite".format(name))
    return parsed


def _bounded(value: Any, name: str) -> float:
    parsed = _finite(value, name)
    if parsed < 0.0 or parsed > 1.0:
        raise ValueError("{0} must be in [0, 1]".format(name))
    return parsed


def _positive(value: Any, name: str) -> float:
    parsed = _finite(value, name)
    if parsed <= 0.0:
        raise ValueError("{0} must be positive".format(name))
    return parsed


def _magnification(value: Any, name: str) -> float:
    normalized = str(value or "").strip().lower()
    if normalized.endswith("x"):
        normalized = normalized[:-1].strip()
    return _positive(normalized, name)


def _bbox(value: Any, name: str = "level0_bbox") -> Tuple[int, int, int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("{0} must contain four coordinates".format(name))
    result = tuple(int(item) for item in value)
    if (
        result[0] < 0
        or result[1] < 0
        or result[2] <= result[0]
        or result[3] <= result[1]
    ):
        raise ValueError("{0} must be ordered and non-negative".format(name))
    return result


def _pair(value: Any, name: str) -> Tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("{0} must contain two values".format(name))
    return (_positive(value[0], "{0}[0]".format(name)), _positive(value[1], "{0}[1]".format(name)))


def _dimensions(value: Any, name: str) -> Tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("{0} must contain width and height".format(name))
    result = tuple(int(item) for item in value)
    if any(item <= 0 for item in result):
        raise ValueError("{0} values must be positive".format(name))
    return result


def _relative_error(observed: float, expected: float) -> float:
    return abs(float(observed) - float(expected)) / max(abs(float(expected)), 1e-12)


@dataclass(frozen=True)
class _ManifestPatch:
    slide_id: str
    patch_id: str
    level0_bbox: Tuple[int, int, int, int]
    source_scale: float
    mucosa_coverage: float
    uncertainty: float
    uncertainty_status: str
    quality: float
    quality_source: str
    clipped_fraction: float
    base_magnification: float
    level0_mpp: Tuple[float, float]
    fov_microns: Tuple[float, float]
    output_pixel_dimensions: Tuple[int, int]


class ManifestROICandidateBuilder(object):
    """Create deterministic, morphology-neutral candidates from manifest rows.

    ``build`` accepts either a JSONL path or an iterable of mappings.  The
    canonical source scale is 5x by default.  Architecture scores, patch-type
    predictions, component identifiers, and spatial summaries are intentionally
    neither read nor copied to candidate metadata.
    """

    schema_version = "manifest_roi_candidate_builder_v2"

    def __init__(
        self,
        min_mucosa_coverage: float = 0.30,
        source_magnification: float = 5.0,
        missing_uncertainty: float = 0.50,
        physical_tolerance: float = 0.10,
        enable_serial_section_dedup: bool = True,
        serial_section_min_candidates: int = 10,
    ):
        self.enable_serial_section_dedup = enable_serial_section_dedup
        self.serial_section_min_candidates = serial_section_min_candidates
        self.last_dedup_report = {}
        self.min_mucosa_coverage = _bounded(
            min_mucosa_coverage,
            "min_mucosa_coverage",
        )
        self.source_magnification = _positive(
            source_magnification,
            "source_magnification",
        )
        if abs(self.source_magnification - 5.0) > 1e-6:
            raise ValueError("ManifestROICandidateBuilder requires the canonical 5x source manifest")
        self.missing_uncertainty = _bounded(
            missing_uncertainty,
            "missing_uncertainty",
        )
        self.physical_tolerance = _bounded(
            physical_tolerance,
            "physical_tolerance",
        )

    def build(
        self,
        manifest_path_or_rows: Any,
        slide_dimensions: Optional[Any] = None,
        case_id: Optional[str] = None,
    ) -> Tuple[ROICandidate, ...]:
        rows = self._read_rows(manifest_path_or_rows)
        requested_case_id = str(case_id or "").strip()
        explicit_case_ids = {
            str(row.get("case_id") or row.get("case_alias") or "").strip()
            for row in rows
            if str(row.get("case_id") or row.get("case_alias") or "").strip()
        }
        if requested_case_id and explicit_case_ids:
            if requested_case_id not in explicit_case_ids:
                raise ValueError(
                    "Manifest contains no rows for case_id {0}".format(
                        requested_case_id
                    )
                )
            if any(
                not str(row.get("case_id") or row.get("case_alias") or "").strip()
                for row in rows
            ):
                raise ValueError(
                    "Manifest cannot mix explicit and implicit case identity"
                )
            rows = tuple(
                row
                for row in rows
                if str(row.get("case_id") or row.get("case_alias")).strip()
                == requested_case_id
            )
        patches = []
        identities = set()
        for row_number, row in enumerate(rows, 1):
            patch = self._normalize_row(row, row_number)
            identity = (patch.slide_id, patch.patch_id)
            if identity in identities:
                raise ValueError(
                    "Duplicate slide_id/patch_id in manifest: {0}/{1}".format(
                        patch.slide_id,
                        patch.patch_id,
                    )
                )
            identities.add(identity)
            if patch.mucosa_coverage >= self.min_mucosa_coverage:
                patches.append(patch)

        candidates = []
        for patch in sorted(
            patches,
            key=lambda item: (item.slide_id, item.patch_id, item.level0_bbox),
        ):
            dimensions = self._slide_dimensions(slide_dimensions, patch.slide_id)
            candidates.extend(self._patch_candidates(patch, dimensions))
        from .serial_filter import filter_candidates
        cache = Path(manifest_path_or_rows).parent / 'stage0' if isinstance(
            manifest_path_or_rows, (str, bytes, os.PathLike, Path)) else Path('__missing_stage0_cache__')
        candidates, self.last_dedup_report = filter_candidates(candidates, cache,
            enabled=self.enable_serial_section_dedup, minimum=self.serial_section_min_candidates,
            case_id=requested_case_id or None)
        return tuple(candidates)

    def build_candidates(
        self,
        manifest_path_or_rows: Any,
        slide_dimensions: Optional[Any] = None,
        case_id: Optional[str] = None,
    ) -> Tuple[ROICandidate, ...]:
        """Compatibility alias matching the v1 ``ROIManager`` call shape."""

        return self.build(
            manifest_path_or_rows,
            slide_dimensions=slide_dimensions,
            case_id=case_id,
        )

    @staticmethod
    def _read_rows(manifest_path_or_rows: Any) -> Tuple[Mapping[str, Any], ...]:
        if isinstance(manifest_path_or_rows, (str, bytes, os.PathLike, Path)):
            path = Path(manifest_path_or_rows)
            rows = []
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            "Invalid manifest JSON at line {0}: {1}".format(
                                line_number,
                                exc,
                            )
                        )
                    if not isinstance(row, Mapping):
                        raise ValueError(
                            "Manifest line {0} must be a JSON object".format(line_number)
                        )
                    rows.append(row)
            return tuple(rows)
        if isinstance(manifest_path_or_rows, Mapping):
            return (manifest_path_or_rows,)
        try:
            rows = tuple(manifest_path_or_rows)
        except TypeError:
            raise TypeError("manifest_path_or_rows must be a JSONL path or an iterable of mappings")
        for index, row in enumerate(rows, 1):
            if not isinstance(row, Mapping):
                raise TypeError("Manifest row {0} is not a mapping".format(index))
        return rows

    def _normalize_row(self, row: Mapping[str, Any], row_number: int) -> _ManifestPatch:
        slide_id = str(
            row.get("slide_id")
            or row.get("case_alias")
            or row.get("case_id")
            or ""
        ).strip()
        patch_id = str(row.get("patch_id") or "").strip()
        if not slide_id or not patch_id:
            raise ValueError(
                "Manifest row {0} requires slide_id/case_alias and patch_id".format(
                    row_number
                )
            )
        level0_bbox = _bbox(row.get("level0_bbox"))
        coverage = _bounded(row.get("mucosa_coverage"), "mucosa_coverage")
        source_scale = _magnification(
            row.get("target_magnification"),
            "target_magnification",
        )
        if abs(source_scale - self.source_magnification) > 1e-6:
            raise ValueError(
                "Manifest row {0} is {1:g}x; only canonical {2:g}x rows are accepted".format(
                    row_number,
                    source_scale,
                    self.source_magnification,
                )
            )

        uncertainty_value = row.get("mean_uncertainty")
        if uncertainty_value is None:
            uncertainty = self.missing_uncertainty
            uncertainty_status = "missing_neutral_default"
        else:
            uncertainty = _bounded(uncertainty_value, "mean_uncertainty")
            uncertainty_status = "manifest"

        explicit_quality, quality_source = self._quality(row)
        clipped_fraction = self._clipped_fraction(row, level0_bbox)
        quality = max(0.0, min(1.0, explicit_quality * clipped_fraction))

        physical = row.get("physical_provenance")
        if not isinstance(physical, Mapping):
            raise ValueError(
                "Manifest row {0} requires physical_provenance".format(row_number)
            )
        physical_scale = _positive(
            physical.get("requested_magnification"),
            "physical_provenance.requested_magnification",
        )
        if abs(physical_scale - source_scale) > 1e-6:
            raise ValueError(
                "Manifest row {0} target and physical magnification disagree".format(
                    row_number
                )
            )
        base_magnification = _positive(
            physical.get("base_magnification"),
            "physical_provenance.base_magnification",
        )
        mpp = (
            _positive(physical.get("mpp_x"), "physical_provenance.mpp_x"),
            _positive(physical.get("mpp_y"), "physical_provenance.mpp_y"),
        )
        fov = _pair(physical.get("fov_microns"), "physical_provenance.fov_microns")
        output_dimensions = _dimensions(
            physical.get("output_pixel_dimensions"),
            "physical_provenance.output_pixel_dimensions",
        )
        self._validate_physical_geometry(
            level0_bbox=level0_bbox,
            source_scale=source_scale,
            base_magnification=base_magnification,
            mpp=mpp,
            fov=fov,
            output_dimensions=output_dimensions,
            row_number=row_number,
        )
        return _ManifestPatch(
            slide_id=slide_id,
            patch_id=patch_id,
            level0_bbox=level0_bbox,
            source_scale=source_scale,
            mucosa_coverage=coverage,
            uncertainty=uncertainty,
            uncertainty_status=uncertainty_status,
            quality=quality,
            quality_source=quality_source,
            clipped_fraction=clipped_fraction,
            base_magnification=base_magnification,
            level0_mpp=mpp,
            fov_microns=fov,
            output_pixel_dimensions=output_dimensions,
        )

    @staticmethod
    def _quality(row: Mapping[str, Any]) -> Tuple[float, str]:
        for key in ("quality_score", "manifest_quality", "quality"):
            if key not in row or row.get(key) is None:
                continue
            value = row.get(key)
            if isinstance(value, Mapping):
                if value.get("score") is None:
                    raise ValueError("{0}.score is required when quality is an object".format(key))
                value = value.get("score")
            return _bounded(value, key), key
        status = str(row.get("status") or "").strip().lower()
        if status in _REJECTED_QUALITY_STATUSES:
            return 0.0, "status:{0}".format(status)
        return 1.0, "manifest_default"

    @staticmethod
    def _clipped_fraction(
        row: Mapping[str, Any],
        level0_bbox: Tuple[int, int, int, int],
    ) -> float:
        value = row.get("clipped_level0_bbox")
        if value in (None, [], ()):
            return 1.0
        clipped = _bbox(value, "clipped_level0_bbox")
        if (
            clipped[0] < level0_bbox[0]
            or clipped[1] < level0_bbox[1]
            or clipped[2] > level0_bbox[2]
            or clipped[3] > level0_bbox[3]
        ):
            raise ValueError("clipped_level0_bbox must be contained in level0_bbox")
        requested_area = (level0_bbox[2] - level0_bbox[0]) * (
            level0_bbox[3] - level0_bbox[1]
        )
        clipped_area = (clipped[2] - clipped[0]) * (clipped[3] - clipped[1])
        return float(clipped_area) / float(requested_area)

    def _validate_physical_geometry(
        self,
        level0_bbox: Tuple[int, int, int, int],
        source_scale: float,
        base_magnification: float,
        mpp: Tuple[float, float],
        fov: Tuple[float, float],
        output_dimensions: Tuple[int, int],
        row_number: int,
    ) -> None:
        width = float(level0_bbox[2] - level0_bbox[0])
        height = float(level0_bbox[3] - level0_bbox[1])
        expected_level0_width = float(output_dimensions[0]) * base_magnification / source_scale
        expected_level0_height = float(output_dimensions[1]) * base_magnification / source_scale
        errors = (
            _relative_error(width, expected_level0_width),
            _relative_error(height, expected_level0_height),
            _relative_error(fov[0], width * mpp[0]),
            _relative_error(fov[1], height * mpp[1]),
        )
        expected_output_mpp = (
            mpp[0] * base_magnification / source_scale,
            mpp[1] * base_magnification / source_scale,
        )
        errors += (
            _relative_error(fov[0] / output_dimensions[0], expected_output_mpp[0]),
            _relative_error(fov[1] / output_dimensions[1], expected_output_mpp[1]),
        )
        if any(error > self.physical_tolerance + 1e-12 for error in errors):
            raise ValueError(
                "Manifest row {0} bbox and physical_provenance are inconsistent at {1:g}x".format(
                    row_number,
                    source_scale,
                )
            )

    @staticmethod
    def _slide_dimensions(value: Any, slide_id: str) -> Optional[Tuple[int, int]]:
        if value is None:
            return None
        if isinstance(value, Mapping):
            value = value.get(slide_id)
            if value is None:
                return None
        return _dimensions(value, "slide_dimensions")

    def _patch_candidates(
        self,
        patch: _ManifestPatch,
        slide_dimensions: Optional[Tuple[int, int]],
    ) -> Tuple[ROICandidate, ...]:
        safe_slide_id = _safe_token(patch.slide_id)
        safe_patch_id = _safe_token(patch.patch_id)
        id_suffix = "{0}__{1}".format(safe_slide_id, safe_patch_id)
        base_suitability = max(
            0.0,
            min(
                1.0,
                patch.mucosa_coverage
                * patch.quality
                * (1.0 - 0.25 * patch.uncertainty),
            ),
        )
        coverage = max(
            0.0,
            min(1.0, patch.mucosa_coverage * patch.clipped_fraction),
        )
        common_metadata = {
            "candidate_builder": self.schema_version,
            "candidate_source": "five_x_mucosa_manifest",
            "source_patch_id": patch.patch_id,
            "source_level0_bbox": list(patch.level0_bbox),
            "source_magnification": patch.source_scale,
            "manifest_mucosa_coverage": patch.mucosa_coverage,
            "manifest_mean_uncertainty": patch.uncertainty,
            "uncertainty_status": patch.uncertainty_status,
            "manifest_quality": patch.quality,
            "quality_source": patch.quality_source,
            "clipped_fraction": patch.clipped_fraction,
            "base_magnification": patch.base_magnification,
            "level0_mpp": list(patch.level0_mpp),
            "source_fov_microns": list(patch.fov_microns),
            "review_targets_are_not_observations": True,
        }

        overview_id = "ROI_2P5X_{0}".format(id_suffix)
        five_id = "ROI_5X_{0}".format(id_suffix)
        ten_id = "ROI_10X_{0}".format(id_suffix)
        overview_bbox = self._scaled_bbox(
            patch.level0_bbox,
            source_scale=patch.source_scale,
            target_scale=2.5,
            slide_dimensions=slide_dimensions,
        )
        ten_bbox = self._scaled_bbox(
            patch.level0_bbox,
            source_scale=patch.source_scale,
            target_scale=10.0,
            slide_dimensions=slide_dimensions,
        )

        output = [
            self._candidate(
                patch=patch,
                roi_id=overview_id,
                bbox=overview_bbox,
                scale=2.5,
                semantics="manifest_mucosa_overview",
                features=("reviewable_mucosa",),
                reviewers=("QualityMucosaReviewer",),
                suitability=base_suitability,
                spatial_coverage=coverage,
                metadata=common_metadata,
            ),
            self._candidate(
                patch=patch,
                roi_id=five_id,
                bbox=patch.level0_bbox,
                scale=5.0,
                semantics="manifest_morphology_review_field",
                features=_MORPHOLOGY_REVIEW_FEATURES,
                reviewers=_MORPHOLOGY_REVIEWERS,
                suitability=base_suitability,
                spatial_coverage=coverage,
                metadata=dict(common_metadata, parent_roi_id=overview_id),
            ),
            self._candidate(
                patch=patch,
                roi_id=ten_id,
                bbox=ten_bbox,
                scale=10.0,
                semantics="manifest_crypt_review_field",
                features=_MORPHOLOGY_REVIEW_FEATURES,
                reviewers=_MORPHOLOGY_REVIEWERS,
                suitability=base_suitability,
                spatial_coverage=coverage,
                metadata=dict(common_metadata, parent_roi_id=five_id),
            ),
        ]
        for child_index, child_bbox in enumerate(self._quadrants(ten_bbox)):
            output.append(
                self._candidate(
                    patch=patch,
                    roi_id="ROI_20X_{0}_q{1:02d}".format(id_suffix, child_index),
                    bbox=child_bbox,
                    scale=20.0,
                    semantics="manifest_cytology_review_field",
                    features=("high_grade_or_definite_dysplasia",),
                    reviewers=("QualityMucosaReviewer", "DysplasiaReviewer"),
                    suitability=base_suitability,
                    spatial_coverage=coverage,
                    metadata=dict(
                        common_metadata,
                        parent_roi_id=ten_id,
                        child_index=child_index,
                    ),
                )
            )
        return tuple(output)

    @staticmethod
    def _candidate(
        patch: _ManifestPatch,
        roi_id: str,
        bbox: Tuple[int, int, int, int],
        scale: float,
        semantics: str,
        features: Sequence[str],
        reviewers: Sequence[str],
        suitability: float,
        spatial_coverage: float,
        metadata: Mapping[str, Any],
    ) -> ROICandidate:
        expected_output_mpp = (
            (patch.level0_mpp[0] + patch.level0_mpp[1])
            / 2.0
            * patch.base_magnification
            / float(scale)
        )
        scale_metadata = dict(metadata)
        scale_metadata.update(
            {
                "requested_magnification": float(scale),
                "expected_output_mpp": expected_output_mpp,
            }
        )
        return ROICandidate(
            roi_id=roi_id,
            slide_id=patch.slide_id,
            level0_bbox=bbox,
            scale=float(scale),
            roi_semantics=semantics,
            candidate_features=tuple(features),
            allowed_reviewers=tuple(dict.fromkeys(tuple(reviewers) + (("MorphologyReviewer",) if any(r != "QualityMucosaReviewer" for r in reviewers) else ()))),
            suitability=suitability,
            spatial_coverage=spatial_coverage,
            estimated_cost=_SCALE_COSTS[float(scale)],
            source_patch_ids=(patch.patch_id,),
            source_cluster_id=None,
            pixel_dimensions=patch.output_pixel_dimensions,
            mpp=expected_output_mpp,
            metadata=scale_metadata,
        )

    @staticmethod
    def _scaled_bbox(
        bbox: Tuple[int, int, int, int],
        source_scale: float,
        target_scale: float,
        slide_dimensions: Optional[Tuple[int, int]],
    ) -> Tuple[int, int, int, int]:
        width = max(1, int(round((bbox[2] - bbox[0]) * source_scale / target_scale)))
        height = max(1, int(round((bbox[3] - bbox[1]) * source_scale / target_scale)))
        center_x = (bbox[0] + bbox[2]) / 2.0
        center_y = (bbox[1] + bbox[3]) / 2.0
        x1 = max(0, int(round(center_x - width / 2.0)))
        y1 = max(0, int(round(center_y - height / 2.0)))
        if slide_dimensions:
            slide_width, slide_height = slide_dimensions
            if width <= slide_width:
                x1 = min(x1, slide_width - width)
            if height <= slide_height:
                y1 = min(y1, slide_height - height)
        return (x1, y1, x1 + width, y1 + height)

    @staticmethod
    def _quadrants(
        bbox: Tuple[int, int, int, int]
    ) -> Tuple[Tuple[int, int, int, int], ...]:
        x1, y1, x2, y2 = bbox
        if x2 - x1 < 2 or y2 - y1 < 2:
            return (bbox,)
        x_mid = x1 + (x2 - x1) // 2
        y_mid = y1 + (y2 - y1) // 2
        return (
            (x1, y1, x_mid, y_mid),
            (x_mid, y1, x2, y_mid),
            (x1, y_mid, x_mid, y2),
            (x_mid, y_mid, x2, y2),
        )


__all__ = ["ManifestROICandidateBuilder"]
