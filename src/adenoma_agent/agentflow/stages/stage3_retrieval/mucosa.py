"""Adapter for the existing weighted Mucosa Extractor artifacts.

Stage 3 reads extractor outputs only.  It never loads a segmentation model or
reimplements the extractor's preprocessing/inference path.
"""
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

import numpy as np
from dataclasses import asdict

from adenoma_agent.agentflow.contracts.domain import ROICandidate
from .candidates import ManifestROICandidateBuilder


class MucosaArtifactError(ValueError):
    pass


@dataclass(frozen=True)
class ROIQualityReport(object):
    roi_id: str
    scale: float
    level0_bbox: Tuple[int, int, int, int]
    tissue_fraction: Optional[float]
    mucosa_fraction: Optional[float]
    background_fraction: Optional[float]
    status: str
    failure_reason: Optional[str]
    mask_identity: Optional[str]
    policy_version: str

    def to_dict(self):
        return asdict(self)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class MucosaExtractionResult(object):
    wsi_id: str
    extraction_run_id: str
    extractor_version: str
    model_identity: Mapping[str, Any]
    checkpoint_hash: Optional[str]
    configuration_hash: Optional[str]
    preprocessing_version: Optional[str]
    artifact_root: str
    manifest_reference: str
    patch_manifest_reference: str
    mask_references: Mapping[str, str]
    mask_coordinate_metadata: Mapping[str, Any]
    physical_resolution: Mapping[str, Any]
    qc_reference: Optional[str]
    fragment_metadata: Mapping[str, Any] = field(default_factory=dict)
    extraction_status: str = "unknown"
    manifest_sha256: Optional[str] = None
    patch_manifest_sha256: Optional[str] = None

    def to_dict(self):
        return {
            "wsi_id": self.wsi_id,
            "extraction_run_id": self.extraction_run_id,
            "extractor_version": self.extractor_version,
            "model_identity": dict(self.model_identity),
            "checkpoint_hash": self.checkpoint_hash,
            "configuration_hash": self.configuration_hash,
            "preprocessing_version": self.preprocessing_version,
            "artifact_root": self.artifact_root,
            "manifest_reference": self.manifest_reference,
            "patch_manifest_reference": self.patch_manifest_reference,
            "mask_references": dict(self.mask_references),
            "mask_coordinate_metadata": dict(self.mask_coordinate_metadata),
            "physical_resolution": dict(self.physical_resolution),
            "qc_reference": self.qc_reference,
            "fragment_metadata": dict(self.fragment_metadata),
            "extraction_status": self.extraction_status,
            "manifest_sha256": self.manifest_sha256,
            "patch_manifest_sha256": self.patch_manifest_sha256,
        }


class MucosaExtractorAdapter(object):
    """Read and validate the current ``mucosa_extractor_v1_compact`` bundle."""

    def load_slide_result(self, wsi_id, artifact_ref):
        root = Path(artifact_ref).resolve()
        manifest_path = root / "manifest.json" if root.is_dir() else root
        if not manifest_path.is_file():
            raise MucosaArtifactError("Mucosa extractor manifest is missing: {0}".format(manifest_path))
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != "mucosa_extractor_v1_compact":
            raise MucosaArtifactError("Unsupported mucosa extractor schema")
        if payload.get("status") not in ("complete", "complete_with_tile_errors"):
            raise MucosaArtifactError("Mucosa extractor status is not usable: {0}".format(payload.get("status")))
        slides = {str(row.get("slide_id")): row for row in payload.get("slides", ())}
        slide = slides.get(str(wsi_id))
        if slide is None:
            raise MucosaArtifactError("Mucosa extractor has no slide result for {0}".format(wsi_id))
        files = payload.get("files", {})
        patch_manifest = Path(files.get("five_x_patch_manifest", root / "five_x_patch_manifest.jsonl"))
        if not patch_manifest.is_absolute():
            patch_manifest = (manifest_path.parent / patch_manifest).resolve()
        maps = Path(slide.get("maps", ""))
        if not maps.is_absolute():
            maps = (manifest_path.parent / maps).resolve()
        qc = Path(slide.get("qc_panel", "")) if slide.get("qc_panel") else None
        if qc is not None and not qc.is_absolute():
            qc = (manifest_path.parent / qc).resolve()
        if not maps.is_file() or not patch_manifest.is_file():
            raise MucosaArtifactError("Mucosa extractor mask or 5x manifest is missing")
        coordinate = {
            "level0_window": slide.get("level0_window"),
            "map_shape": slide.get("map_shape"),
            "mask_downsample": slide.get("mask_downsample"),
            "coordinate_version": "mucosa_extractor_v1_level0_window_downsample",
        }
        if not isinstance(coordinate["level0_window"], (list, tuple)) or len(coordinate["level0_window"]) != 4:
            raise MucosaArtifactError("Mucosa mask lacks level0_window metadata")
        if float(coordinate["mask_downsample"] or 0.0) <= 0.0:
            raise MucosaArtifactError("Mucosa mask lacks positive mask_downsample")
        with np.load(str(maps), allow_pickle=False) as arrays:
            if "mucosa_candidate_mask" not in arrays or "valid_mask" not in arrays:
                raise MucosaArtifactError("Mucosa maps.npz lacks required mask arrays")
            mask = np.asarray(arrays["mucosa_candidate_mask"])
            valid = np.asarray(arrays["valid_mask"])
            if mask.ndim != 2 or valid.shape != mask.shape:
                raise MucosaArtifactError("Mucosa mask and valid mask shapes do not match")
        return MucosaExtractionResult(
            wsi_id=str(wsi_id),
            extraction_run_id=str(payload.get("run_id") or ""),
            extractor_version=str(payload.get("schema_version")),
            model_identity=dict(payload.get("model") or {}),
            checkpoint_hash=payload.get("model", {}).get("checkpoint_sha256"),
            configuration_hash=hashlib.sha256(json.dumps(payload.get("config", {}), sort_keys=True).encode("utf-8")).hexdigest(),
            preprocessing_version=payload.get("config", {}).get("mapping_version"),
            artifact_root=str(manifest_path.parent),
            manifest_reference=str(manifest_path),
            patch_manifest_reference=str(patch_manifest),
            mask_references={"maps_npz": str(maps), "mucosa_candidate_mask": str(maps),
                             "tissue_mask": str(maps)},
            mask_coordinate_metadata=coordinate,
            physical_resolution={"base_magnification": slide.get("base_magnification"),
                                 "mpp": {"source": "manifest_physical_provenance"}},
            qc_reference=str(qc) if qc is not None else None,
            fragment_metadata={"source_component_ids_available": "unknown"},
            extraction_status=str(payload.get("status")),
            manifest_sha256=_sha256(manifest_path),
            patch_manifest_sha256=_sha256(patch_manifest),
        )

    def validate_provenance(self, result):
        if not isinstance(result, MucosaExtractionResult):
            raise TypeError("validate_provenance expects MucosaExtractionResult")
        if result.extraction_status not in ("complete", "complete_with_tile_errors"):
            raise MucosaArtifactError("Mucosa extraction is not usable")
        for key, value in result.mask_references.items():
            if not Path(value).is_file():
                raise MucosaArtifactError("Missing mucosa artifact {0}: {1}".format(key, value))
        if not result.patch_manifest_sha256:
            raise MucosaArtifactError("Patch manifest provenance hash is unavailable")
        return True

    def load_patch_manifest(self, result):
        self.validate_provenance(result)
        rows = []
        with Path(result.patch_manifest_reference).open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        return tuple(rows)

    def load_mucosa_mask(self, result):
        self.validate_provenance(result)
        with np.load(result.mask_references["maps_npz"], allow_pickle=False) as arrays:
            return np.asarray(arrays["mucosa_candidate_mask"], dtype=np.uint8).copy()

    def mask_coverage(self, result, level0_bbox):
        return self.mask_qc(result, level0_bbox)["mucosa_fraction"]

    def mask_qc(self, result, level0_bbox, *, role="source", policy=None, mucosa_only=False):
        """Measure the actual ROI against extractor masks in level-0 space.

        Cell intersections are area weighted, so clipped ROIs and partial mask
        cells do not receive the coverage of their enclosing source patch.
        """
        policy = policy or BasicROIQCPolicy()
        mask = self.load_mucosa_mask(result)
        valid = None
        if not mucosa_only:
            with np.load(result.mask_references.get("tissue_mask", result.mask_references["maps_npz"]), allow_pickle=False) as arrays:
                valid = np.asarray(arrays["valid_mask"], dtype=np.float32)
        window = tuple(float(value) for value in result.mask_coordinate_metadata["level0_window"])
        downsample = float(result.mask_coordinate_metadata["mask_downsample"])
        x1, y1, x2, y2 = [float(value) for value in level0_bbox]
        mx1 = max(0, int(math.floor((x1 - window[0]) / downsample)))
        my1 = max(0, int(math.floor((y1 - window[1]) / downsample)))
        mx2 = min(mask.shape[1], int(math.ceil((x2 - window[0]) / downsample)))
        my2 = min(mask.shape[0], int(math.ceil((y2 - window[1]) / downsample)))
        if mx2 <= mx1 or my2 <= my1:
            if mucosa_only:
                return dict(mucosa_fraction=0.0, tissue_fraction=None, background_fraction=None,
                            status="fail", reason="below_min_mucosa_coverage",
                            policy_version="mucosa_fraction_0.30_v1")
            return {"mucosa_fraction": 0.0, "tissue_fraction": 0.0,
                    "background_fraction": 1.0, "status": "fail",
                    "reason": "outside_mask", "policy_version": policy.version}
        mucosa = tissue = area = 0.0
        for my in range(my1, my2):
            cy1, cy2 = window[1] + my * downsample, window[1] + (my + 1) * downsample
            for mx in range(mx1, mx2):
                cx1, cx2 = window[0] + mx * downsample, window[0] + (mx + 1) * downsample
                overlap = max(0.0, min(x2, cx2) - max(x1, cx1)) * max(0.0, min(y2, cy2) - max(y1, cy1))
                if overlap:
                    area += overlap
                    mucosa += overlap * float(mask[my, mx] > 0)
                    if valid is not None:
                        tissue += overlap * float(valid[my, mx] > 0)
        if area <= 0:
            if mucosa_only:
                return dict(mucosa_fraction=0.0, tissue_fraction=None, background_fraction=None,
                            status="fail", reason="below_min_mucosa_coverage",
                            policy_version="mucosa_fraction_0.30_v1")
            return {"mucosa_fraction": 0.0, "tissue_fraction": 0.0,
                    "background_fraction": 1.0, "status": "fail",
                    "reason": "outside_mask"}
        if mucosa_only:
            mf = mucosa / ((x2 - x1) * (y2 - y1))
            passed = mf >= 0.30
            return dict(mucosa_fraction=mf, tissue_fraction=None, background_fraction=None,
                        status="pass" if passed else "fail",
                        reason=None if passed else "below_min_mucosa_coverage",
                        policy_version="mucosa_fraction_0.30_v1")
        mf, tf = mucosa / area, tissue / area
        tissue_min, background_max = policy.thresholds(role)
        status = "pass" if tf >= tissue_min and (1.0 - tf) <= background_max and mf > 0 else "fail"
        return {"mucosa_fraction": mf, "tissue_fraction": tf,
                "background_fraction": max(0.0, 1.0 - tf),
                "status": status, "policy_version": policy.version,
                "reason": None if status == "pass" else "insufficient_local_tissue"}


@dataclass(frozen=True)
class BasicROIQCPolicy(object):
    version: str = "basic_roi_qc_v1"
    role_thresholds: Mapping[str, Tuple[float, float]] = field(default_factory=lambda: {
        "overview": (0.05, 0.98), "source": (0.20, 0.90),
        "parent": (0.15, 0.92), "child": (0.20, 0.90),
    })

    def thresholds(self, role):
        return self.role_thresholds.get(str(role), self.role_thresholds["source"])


@dataclass(frozen=True)
class MucosaCandidatePool(object):
    pool_id: str
    extraction: MucosaExtractionResult
    candidates: Tuple[ROICandidate, ...]
    excluded: Tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    generation_config: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return {
            "pool_id": self.pool_id,
            "extraction": self.extraction.to_dict(),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "excluded": [dict(row) for row in self.excluded],
            "generation_config": dict(self.generation_config),
        }


class MucosaAwareCandidatePoolBuilder(object):
    """Reuse the extractor's 5x manifest and attach mask provenance."""

    schema_version = "agentflow_mucosa_candidate_pool_v1"
    qc_policy_version = "basic_roi_qc_v1"

    def __init__(self, adapter=None, min_mucosa_coverage=0.30, enable_serial_section_dedup=True, serial_section_min_candidates=10):
        self.enable_serial_section_dedup = enable_serial_section_dedup
        self.serial_section_min_candidates = serial_section_min_candidates
        self.single_image=False
        self.validation_mode="strict"
        self.adapter = adapter or MucosaExtractorAdapter()
        self.min_mucosa_coverage = float(min_mucosa_coverage)
        self.qc_policy = BasicROIQCPolicy()
        if not 0.0 <= self.min_mucosa_coverage <= 1.0:
            raise ValueError("min_mucosa_coverage must be in [0,1]")

    def build(self, *, wsi_id, artifact_ref, slide_dimensions=None):
        if getattr(self,'single_image',False):
            root=Path(artifact_ref);manifest=root/'manifest.json' if root.is_dir() else root
            data=json.loads(manifest.read_text())
            declared={str(row['slide_id']) for row in (data.get('slides') or []) if row.get('slide_id')}
            if declared and str(wsi_id) not in declared:
                from adenoma_agent.agentflow.contracts.validation import L1ValidationError
                raise L1ValidationError('Mucosa case binding mismatch')
            patch_file=Path((data.get('files') or {}).get('five_x_patch_manifest') or 'five_x_patch_manifest.jsonl')
            if not patch_file.is_absolute():patch_file=manifest.parent/patch_file
            if patch_file.exists() and not patch_file.read_text().strip():
                extraction=MucosaExtractionResult(str(wsi_id),'unavailable','unspecified',{},None,None,None,str(manifest.parent),str(manifest),str(patch_file),{},{},{},None,extraction_status='empty')
                return MucosaCandidatePool('POOL_EMPTY_'+str(wsi_id),extraction,(),(),dict(auxiliary_skipped=True,validation_warnings=[dict(code='mucosa_auxiliary_empty')]))
        extraction = self.adapter.load_slide_result(wsi_id, artifact_ref)
        self.adapter.validate_provenance(extraction)
        rows = self.adapter.load_patch_manifest(extraction)
        research = self.validation_mode == "research"
        coverage_min = 0.30 if research else self.min_mucosa_coverage
        filtered = [row for row in rows if float(row.get("mucosa_coverage", 0.0)) >= coverage_min]
        builder = ManifestROICandidateBuilder(min_mucosa_coverage=coverage_min,
            enable_serial_section_dedup=self.enable_serial_section_dedup,
            serial_section_min_candidates=self.serial_section_min_candidates)
        candidates = list(builder.build(extraction.patch_manifest_reference, slide_dimensions=slide_dimensions, case_id=wsi_id))
        by_key = {(str(row.get("slide_id")), str(row.get("patch_id"))): row for row in filtered}
        enriched = []
        qc_excluded = []
        for candidate in candidates:
            row = by_key.get((candidate.slide_id, candidate.source_patch_ids[0] if candidate.source_patch_ids else ""))
            if row is None:
                row = next((item for item in filtered if str(item.get("patch_id")) in set(candidate.source_patch_ids)), None)
            metadata = dict(candidate.metadata)
            metadata.update({
                "candidate_pool_schema": self.schema_version,
                "mucosa_extraction_run_id": extraction.extraction_run_id,
                "mucosa_manifest_sha256": extraction.patch_manifest_sha256,
                "mucosa_mask_reference": extraction.mask_references["maps_npz"],
                "source_component_ids": list((row or {}).get("source_component_ids", ())),
                "fragment_id": (row or {}).get("fragment_id"),
                "mucosa_coverage": float((row or {}).get("mucosa_coverage", 0.0)),
                "source_mucosa_coverage": float((row or {}).get("mucosa_coverage", 0.0)),
            })
            role = {2.5: "overview", 5.0: "source", 10.0: "parent", 20.0: "child"}[float(candidate.scale)]
            kwargs = dict(role=role, policy=self.qc_policy)
            if research:
                kwargs["mucosa_only"] = True
            qc = self.adapter.mask_qc(extraction, candidate.level0_bbox, **kwargs)
            report = ROIQualityReport(candidate.roi_id, float(candidate.scale), candidate.level0_bbox,
                                      qc["tissue_fraction"], qc["mucosa_fraction"], qc["background_fraction"],
                                      qc["status"], qc["reason"], extraction.manifest_sha256,
                                      qc.get("policy_version", self.qc_policy.version))
            metadata.update({"roi_qc_report": report.to_dict(), "roi_qc_status": qc["status"],
                             "roi_qc_policy_version": qc.get("policy_version", self.qc_policy.version),
                             "source_mask_identity": extraction.manifest_sha256,
                             "tissue_mask_identity": extraction.mask_references.get("tissue_mask", extraction.mask_references["maps_npz"]),
                             "mucosa_mask_identity": extraction.mask_references.get("mucosa_candidate_mask", extraction.mask_references["maps_npz"]),
                             "roi_tissue_fraction": qc["tissue_fraction"],
                             "roi_mucosa_fraction": qc["mucosa_fraction"],
                             "roi_background_fraction": qc["background_fraction"],
                             "child_mucosa_coverage": qc["mucosa_fraction"] if candidate.scale == 20.0 else None,
                             "child_tissue_fraction": qc["tissue_fraction"] if candidate.scale == 20.0 else None,
                             "child_background_fraction": qc["background_fraction"] if candidate.scale == 20.0 else None,
                             "child_qc_status": qc["status"] if candidate.scale == 20.0 else None,
                             "child_qc_reason": qc["reason"] if candidate.scale == 20.0 else None})
            candidate = candidate.__class__(**dict(candidate.to_dict(),
                    suitability=float(candidate.suitability),
                    spatial_coverage=qc["mucosa_fraction"], metadata=metadata))
            enriched.append(candidate)
            if qc["status"] != "pass":
                qc_excluded.append({"roi_id": candidate.roi_id, "scale": candidate.scale,
                                    "level0_bbox": list(candidate.level0_bbox),
                                    "reason": qc["reason"], "roi_qc_report": report.to_dict()})
            continue
        pool_id = "POOL_MUCOSA_" + (extraction.patch_manifest_sha256 or "unknown")[:16]
        excluded = tuple({
            "patch_id": row.get("patch_id"), "mucosa_coverage": row.get("mucosa_coverage"),
            "reason": "below_min_mucosa_coverage",
        } for row in rows if row not in filtered) + tuple(qc_excluded)
        return MucosaCandidatePool(
            pool_id, extraction, tuple(enriched), excluded,
            {"min_mucosa_coverage": coverage_min, "candidate_builder": self.schema_version,
             "roi_qc_policy_version": "mucosa_fraction_0.30_v1" if research else self.qc_policy.version,
             "qc_excluded_count": len(qc_excluded), **builder.last_dedup_report},
        )


__all__ = (
    "MucosaArtifactError", "MucosaExtractionResult", "MucosaExtractorAdapter",
    "MucosaCandidatePool", "MucosaAwareCandidatePoolBuilder",
)
