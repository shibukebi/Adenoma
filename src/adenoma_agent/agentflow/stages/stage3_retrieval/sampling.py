"""Deterministic, morphology-neutral spatial sampling over a CandidatePool."""
import hashlib
import random
from dataclasses import dataclass, field
from typing import Any, Mapping, Tuple

from .mucosa import MucosaCandidatePool


@dataclass(frozen=True)
class RetrievalCandidates(object):
    retrieval_result_id: str
    tool_id: str
    candidate_pool_ref: str
    status: str
    candidates: Tuple[Mapping[str, Any], ...]
    coverage: Mapping[str, Any] = field(default_factory=dict)
    sampling_config: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return {
            "retrieval_result_id": self.retrieval_result_id,
            "tool_id": self.tool_id,
            "candidate_pool_ref": self.candidate_pool_ref,
            "status": self.status,
            "candidates": [dict(row) for row in self.candidates],
            "coverage": dict(self.coverage),
            "sampling_config": dict(self.sampling_config),
        }


class MucosaSpatialSampler(object):
    tool_id = "mucosa_spatial_sampling"

    def sample(self, pool, *, budget=8, seed=17, overlap_fraction=0.80):
        if not isinstance(pool, MucosaCandidatePool):
            raise TypeError("MucosaSpatialSampler expects MucosaCandidatePool")
        budget = int(budget)
        if budget < 0:
            raise ValueError("budget must be non-negative")
        if not 0.0 <= float(overlap_fraction) <= 1.0:
            raise ValueError("overlap_fraction must be in [0,1]")
        rng = random.Random(int(seed))
        candidates = list(pool.candidates)
        rng.shuffle(candidates)
        candidates.sort(key=lambda item: (-float(item.spatial_coverage), -float(item.suitability), item.roi_id))
        selected = []
        represented_fragments = set()
        for candidate in candidates:
            fragment = candidate.metadata.get("fragment_id") or candidate.metadata.get("source_cluster_id")
            if fragment and fragment not in represented_fragments and len(selected) < budget:
                if self._non_overlapping(candidate, selected, overlap_fraction):
                    selected.append(candidate)
                    represented_fragments.add(fragment)
        for candidate in candidates:
            if len(selected) >= budget:
                break
            if candidate in selected or not self._non_overlapping(candidate, selected, overlap_fraction):
                continue
            selected.append(candidate)
        rows = []
        for rank, candidate in enumerate(selected, 1):
            rows.append({
                "candidate_id": candidate.roi_id,
                "roi_id": candidate.roi_id,
                "fragment_id": candidate.metadata.get("fragment_id"),
                "selection_rank": rank,
                "retrieval_score": None,
                "score_type": None,
                "selection_reason": "spatial_stratified_sampling",
                "level0_bbox": list(candidate.level0_bbox),
                "source_patch_ids": list(candidate.source_patch_ids),
            })
        pool_digest = hashlib.sha256(pool.pool_id.encode("utf-8")).hexdigest()[:16]
        return RetrievalCandidates(
            "RR_MUCOSA_" + pool_digest,
            self.tool_id,
            pool.pool_id,
            "completed" if rows else "no_candidates",
            tuple(rows),
            {
                "available_candidate_count": len(candidates),
                "sampled_candidate_count": len(rows),
                "represented_fragment_count": len(represented_fragments),
                "unique_roi_count": len({row["roi_id"] for row in rows}),
                "coverage_is_area_complete": False,
                "uncovered_candidate_count": max(0, len(candidates) - len(rows)),
            },
            {"budget": budget, "seed": int(seed), "overlap_fraction": float(overlap_fraction)},
        )

    @staticmethod
    def _non_overlapping(candidate, selected, overlap_fraction):
        for other in selected:
            if MucosaSpatialSampler._bbox_iou(candidate.level0_bbox, other.level0_bbox) >= float(overlap_fraction):
                return False
        return True

    @staticmethod
    def _bbox_iou(first, second):
        x1, y1 = max(first[0], second[0]), max(first[1], second[1])
        x2, y2 = min(first[2], second[2]), min(first[3], second[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        a = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
        b = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
        union = a + b - intersection
        return float(intersection) / float(union) if union else 0.0


__all__ = ("RetrievalCandidates", "MucosaSpatialSampler")
