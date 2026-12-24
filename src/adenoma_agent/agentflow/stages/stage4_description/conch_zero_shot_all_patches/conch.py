"""CONCH zero-shot classification for compositional-ratio assessments."""
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence, Tuple

import requests


@dataclass(frozen=True)
class ConchPatchPrediction:
    patch_id: str
    label: str
    confidence: float
    probabilities: Mapping[str, float] = field(default_factory=dict)
    image_ref: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return {
            "patch_id": self.patch_id,
            "label": self.label,
            "confidence": float(self.confidence),
            "probabilities": dict(self.probabilities),
            "image_ref": self.image_ref,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ConchCompositionalRatioResult:
    clue_id: str
    assessment_type: str
    target_components: Tuple[str, ...]
    predictions: Tuple[ConchPatchPrediction, ...]
    counts: Mapping[str, int]
    proportions: Mapping[str, float]
    coverage: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return {
            "clue_id": self.clue_id,
            "assessment_type": self.assessment_type,
            "target_components": list(self.target_components),
            "predictions": [item.to_dict() for item in self.predictions],
            "counts": dict(self.counts),
            "proportions": dict(self.proportions),
            "coverage": dict(self.coverage),
            "provenance": dict(self.provenance),
        }


class ConchZeroShotAllPatchClient(object):
    """HTTP client for custom-label CONCH patch classification."""

    def __init__(self, endpoint="http://127.0.0.1:8200/predict", timeout_seconds=240, batch_size=32, session=None, model_version="unreported", hierarchical_checkpoint="shared/models/CONCH/pytorch_model.bin", hierarchical_device="cuda:0", hierarchical_endpoint=None):
        self.endpoint = str(endpoint)
        self.timeout_seconds = float(timeout_seconds)
        self.batch_size = int(batch_size)
        self.model_version = str(model_version)
        from pathlib import Path
        checkpoint_path = Path(hierarchical_checkpoint)
        if not checkpoint_path.is_absolute():
            checkpoint_path = Path(__file__).resolve().parents[6] / checkpoint_path
        self.hierarchical_checkpoint = str(checkpoint_path)
        self.hierarchical_device = str(hierarchical_device)
        self.hierarchical_endpoint = hierarchical_endpoint
        self.session = session or requests.Session()
        if not self.endpoint.startswith(("http://", "https://")):
            raise ValueError("CONCH endpoint must be HTTP(S)")
        if self.batch_size <= 0 or self.timeout_seconds <= 0:
            raise ValueError("CONCH batch_size and timeout_seconds must be positive")

    def measure_hierarchical(self, patches, *, clue_id, provenance=None):
        import os
        service = os.environ.get('AGENTFLOW_CONCH_HIERARCHICAL_URL') or self.hierarchical_endpoint
        if service:
            import json
            from urllib.request import Request, urlopen
            from .hierarchical import HierarchicalResult
            request = Request(service.rstrip('/') + '/measure_hierarchical',
                              data=json.dumps(dict(patches=list(patches), clue_id=clue_id,
                                                   prepared_coverage=dict(getattr(patches, 'coverage', {})),
                                                   provenance=provenance or {})).encode(),
                              headers={'Content-Type': 'application/json'})
            with urlopen(request, timeout=self.timeout_seconds) as response:
                return HierarchicalResult(json.load(response))
        from .hierarchical import FrozenScorer, measure
        if not hasattr(self, "_hierarchical_scorer"):
            self._hierarchical_scorer = FrozenScorer(self.hierarchical_checkpoint, self.hierarchical_device)
        return measure(patches, self._hierarchical_scorer, clue_id=clue_id,
            provenance=dict(provenance or {}, checkpoint=self.hierarchical_checkpoint, device=self.hierarchical_device))

    def classify(self, patches, *, labels, task="compositional_ratio"):
        patches = tuple(dict(row) for row in patches)
        labels = tuple(str(item).strip() for item in labels if str(item).strip())
        if not patches:
            raise ValueError("CONCH all-patch classification requires at least one patch")
        if len(labels) < 2:
            raise ValueError("CONCH compositional classification requires at least two labels")
        output = []
        for start in range(0, len(patches), self.batch_size):
            batch = patches[start:start + self.batch_size]
            response = self.session.post(
                self.endpoint,
                json={
                    "image_paths": [str(row["image_path"]) for row in batch],
                    "labels": list(labels),
                    "task": task,
                },
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            predictions = payload.get("predictions") if isinstance(payload, Mapping) else None
            if not isinstance(predictions, list) or len(predictions) != len(batch):
                raise ValueError("CONCH response prediction count does not match patch batch")
            for row, prediction in zip(batch, predictions):
                patch_id = str(row.get("patch_id") or row.get("roi_id") or prediction.get("patch_id") or "")
                output.append(ConchPatchPrediction(
                    patch_id=patch_id,
                    label=str(prediction.get("label") or ""),
                    confidence=float(prediction.get("confidence", 0.0)),
                    probabilities=dict(prediction.get("probabilities") or {}),
                    image_ref=str(row.get("image_path") or prediction.get("image_path") or ""),
                    metadata={"source_patch_id": row.get("source_patch_id")},
                ))
        return tuple(output)

    def rank_focal_presence(self, patches, *, clue):
        """Raw cosine retrieval, independent of batch size; no probability fallback."""
        import math
        if not isinstance(clue, str) or not clue.strip():
            raise ValueError('Missing Stage 2 retrieval description')
        rows = tuple(dict(row) for row in patches)
        ids = [r['roi_id'] for r in rows]
        if not rows or len(set(ids)) != len(ids):
            raise ValueError('Empty or duplicate focal candidate IDs')
        ranked = []
        for start in range(0, len(rows), self.batch_size):
            batch = rows[start:start + self.batch_size]
            response = self.session.post(self.endpoint.rsplit('/', 1)[0] + '/rank_focal',
                json={'candidates': list(batch), 'query': clue, 'protocol': 'conch_cosine_v1'},
                timeout=self.timeout_seconds)
            response.raise_for_status()
            payload = response.json()
            if payload.get('protocol') != 'conch_cosine_v1' or payload.get('score_definition') != 'cosine_l2_image_text':
                raise ValueError('CONCH focal protocol mismatch')
            predictions = payload['rankings']
            response_ids = [r['roi_id'] for r in predictions]
            if len(set(response_ids)) != len(response_ids) or set(response_ids) != {r['roi_id'] for r in batch}:
                raise ValueError('Invalid focal response IDs')
            for row in predictions:
                if not math.isfinite(float(row['conch_similarity'])):
                    raise ValueError('Nonfinite focal similarity')
                ranked.append(dict(row, model_identity=payload['model_identity'],
                    preprocessing=payload['preprocessing'], protocol=payload['protocol'],
                    score_definition=payload['score_definition']))
        ranked.sort(key=lambda r: (-float(r['conch_similarity']), r['roi_id']))
        return tuple(ranked)


def aggregate_compositional_ratio(predictions, *, clue_id, target_components, provenance=None):
    """Aggregate one label per patch into representative component proportions."""
    target_components = tuple(str(item).strip() for item in target_components if str(item).strip())
    if len(target_components) < 2:
        raise ValueError("Compositional ratio requires at least two target components")
    predictions = tuple(predictions)
    if not predictions:
        raise ValueError("Cannot aggregate an empty CONCH prediction set")
    labels = {item.label for item in predictions}
    unknown = labels - set(target_components)
    counts = Counter(item.label for item in predictions if item.label in target_components)
    denominator = sum(counts.values())
    proportions = {
        component: (float(counts.get(component, 0)) / float(denominator) if denominator else 0.0)
        for component in target_components
    }
    return ConchCompositionalRatioResult(
        clue_id=str(clue_id),
        assessment_type="COMPOSITIONAL_RATIO",
        target_components=target_components,
        predictions=predictions,
        counts=dict(counts),
        proportions=proportions,
        coverage={
            "classified_patch_count": len(predictions),
            "component_patch_count": denominator,
            "unmapped_patch_count": len(predictions) - denominator,
            "unmapped_labels": sorted(unknown),
            "area_weighted": False,
        },
        provenance=dict(provenance or {}),
    )


def build_conch_patch_rows(candidates, roi_preparer, *, source_magnification=5.0, crop_magnification=None, crop_pixels=256):
    """Materialize every canonical source patch for all-patch classification.

    Only one candidate per source patch at the canonical source magnification
    is accepted.  The function does not subsample, rank, or use diagnosis
    labels; ordering is deterministic by source patch ID.
    Optional crop_magnification recrops the same centers at a fixed physical
    field of view; source_magnification still selects the candidate grid.
    """
    selected = [
        candidate for candidate in candidates
        if float(candidate.scale) == float(source_magnification)
        and candidate.source_patch_ids
    ]
    total_selected = len({(str(getattr(item,"slide_id","") or ""), str(item.source_patch_ids[0])) for item in selected})
    selected = [item for item in selected if item.metadata.get("roi_qc_status", "pass") == "pass"]
    qc_pass = len({(str(getattr(item,"slide_id","") or ""), str(item.source_patch_ids[0])) for item in selected})
    qc_excluded = total_selected - qc_pass
    selected.sort(key=lambda item: (str(getattr(item,"slide_id","") or ""), str(item.source_patch_ids[0]), item.roi_id))
    rows = []
    seen = set()
    for candidate in selected:
        patch_id = str(candidate.source_patch_ids[0])
        identity = (str(getattr(candidate, 'slide_id', '') or ''), patch_id)
        if identity in seen:
            continue
        try:
            prepared = roi_preparer.prepare(candidate)
            if crop_magnification is not None:
                prepared = roi_preparer.cropper.crop_context(
                    prepared, roi_preparer.output_dir, magnification=crop_magnification,
                    pixels=crop_pixels, mark_roi=False)
            preparation_failure = None
        except Exception as exc:
            from types import SimpleNamespace
            prepared = SimpleNamespace(image_path='', image_sha256=None, metadata={})
            preparation_failure = str(exc)
        rows.append({
            "preparation_failure": preparation_failure,
            "patch_id": patch_id,
            "roi_id": candidate.roi_id,
            "image_path": prepared.image_path,
            "image_sha256": getattr(prepared, "image_sha256", None),
            "image_hash_scope": getattr(prepared, "metadata", {}).get("image_hash_scope"),
            "slide_id": getattr(candidate, "slide_id", None),
            "magnification": float(crop_magnification or candidate.scale),
            "level0_bbox": list(getattr(prepared, "metadata", {}).get("context_level0_bbox", candidate.level0_bbox)),
            "source_level0_bbox": list(candidate.level0_bbox),
            "crop_registration": getattr(prepared, "metadata", {}) if crop_magnification is not None else {},
            "mucosa_coverage": candidate.metadata.get("mucosa_coverage", candidate.spatial_coverage),
            "source_patch_ids": list(candidate.source_patch_ids),
            "roi_qc_report": candidate.metadata.get("roi_qc_report"),
            "qc_total_count": total_selected,
            "qc_pass_count": qc_pass,
            "qc_excluded_count": qc_excluded,
        })
        seen.add(identity)
    return CanonicalPatchRows(rows, dict(source_patch_count=total_selected,
        qc_pass_count=qc_pass, qc_excluded_count=qc_excluded))


__all__ = (
    "ConchPatchPrediction", "ConchCompositionalRatioResult",
    "ConchZeroShotAllPatchClient", "aggregate_compositional_ratio",
    "build_conch_patch_rows",
)


class CanonicalPatchRows(tuple):
    """Keep empty-set QC coverage without inventing a patch."""
    def __new__(cls, rows, coverage):
        obj = super().__new__(cls, rows)
        obj.coverage = coverage
        return obj


def select_composition_scope(candidates, scope):
    """Resolve an explicit all-patch scope; unknown membership is an error."""
    candidates = tuple(candidates)
    kind = scope.get('kind')
    if kind == 'case':
        return candidates
    if kind not in ('slide', 'lesion'):
        raise ValueError('Unsupported composition scope')
    key = kind + '_id'
    target = scope.get(key)
    if not isinstance(target, str) or not target:
        raise ValueError('Composition scope requires ' + key)
    membership = lambda c: getattr(c, key, None) if kind == 'slide' else c.metadata.get(key)
    if any(not membership(c) for c in candidates):
        raise ValueError('Composition scope membership unavailable: ' + key)
    return tuple(c for c in candidates if membership(c) == target)
