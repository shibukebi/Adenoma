"""Deterministic hierarchical CONCH architecture routing helpers."""

import math
from collections import Counter
from typing import Any, Dict, Iterable, Mapping, Sequence


HIERARCHICAL_VERSION = "conch_hierarchical_architecture_v1"
SERRATED_THRESHOLD = 0.85


def softmax(values: Sequence[float], logit_scale: float) -> Sequence[float]:
    scaled = [float(value) * float(logit_scale) for value in values]
    if not all(math.isfinite(value) for value in scaled):
        raise ValueError("Hierarchical architecture scores must be finite")
    pivot = max(scaled)
    exponentials = [math.exp(value - pivot) for value in scaled]
    denominator = sum(exponentials)
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError("Hierarchical architecture softmax denominator is invalid")
    return tuple(value / denominator for value in exponentials)


def route_patch(
    *,
    s_tubular: float,
    s_villous: float,
    s_serrated: float,
    logit_scale: float,
    threshold: float = SERRATED_THRESHOLD,
    original_conventional_prediction: str,
) -> Dict[str, Any]:
    """Route one patch without changing its frozen conventional prediction."""

    threshold = float(threshold)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Serrated threshold must be finite and in [0, 1]")
    scores = (float(s_villous), float(s_tubular), float(s_serrated))
    if not all(math.isfinite(value) for value in scores):
        return {
            "selected_pathway": "classification_failed",
            "architecture_class": None,
            "p_serrated": None,
            "original_conventional_prediction": original_conventional_prediction,
        }
    probabilities = softmax(scores, logit_scale)
    p_serrated = float(probabilities[2])
    if not math.isfinite(p_serrated) or not 0.0 <= p_serrated <= 1.0:
        return {
            "selected_pathway": "classification_failed",
            "architecture_class": None,
            "p_serrated": None,
            "original_conventional_prediction": original_conventional_prediction,
        }
    if p_serrated >= threshold:
        pathway = "serrated"
        architecture_class = "serrated"
        conventional_prediction = None
    else:
        pathway = "conventional"
        architecture_class = original_conventional_prediction
        conventional_prediction = original_conventional_prediction
    return {
        "selected_pathway": pathway,
        "architecture_class": architecture_class,
        "conventional_prediction": conventional_prediction,
        "original_conventional_prediction": original_conventional_prediction,
        "p_serrated": p_serrated,
        "p_villous": float(probabilities[0]),
        "p_tubular": float(probabilities[1]),
        "serrated_gate_threshold": threshold,
    }


def aggregate_architecture(rows: Iterable[Mapping[str, Any]], *, threshold: float = SERRATED_THRESHOLD) -> Dict[str, Any]:
    """Create all-patch and conventional-only patch-count fractions."""

    rows = tuple(rows)
    successful = [row for row in rows if row.get("architecture_class") in {
        "serrated", "conventional_tubular", "conventional_villous",
    }]
    counts = Counter(str(row["architecture_class"]) for row in successful)
    denominator = len(successful)
    conventional_counts = {
        "conventional_tubular": counts.get("conventional_tubular", 0),
        "conventional_villous": counts.get("conventional_villous", 0),
    }
    conventional_denominator = sum(conventional_counts.values())
    return {
        "schema_version": "conch_hierarchical_architecture_assessment_v1",
        "method": HIERARCHICAL_VERSION,
        "gate_threshold": float(threshold),
        "component_counts": {
            "conventional_tubular": counts.get("conventional_tubular", 0),
            "conventional_villous": counts.get("conventional_villous", 0),
            "serrated": counts.get("serrated", 0),
        },
        "component_fractions_all": {
            component: (counts.get(component, 0) / denominator if denominator else None)
            for component in ("conventional_tubular", "conventional_villous", "serrated")
        },
        "conventional_composition": {
            "tubular_fraction": (
                conventional_counts["conventional_tubular"] / conventional_denominator
                if conventional_denominator else None
            ),
            "villous_fraction": (
                conventional_counts["conventional_villous"] / conventional_denominator
                if conventional_denominator else None
            ),
            "denominator": conventional_denominator,
            "status": "measured" if conventional_denominator else "no_conventional_candidates",
        },
        "classified_patch_count": denominator,
        "classification_failed_count": len(rows) - len(successful),
        "measurement_type": "predicted_patch_count_fraction",
        "histologic_area_fraction_validated": False,
        "clinical_probability_calibrated": False,
    }


__all__ = ["HIERARCHICAL_VERSION", "SERRATED_THRESHOLD", "softmax", "route_patch", "aggregate_architecture"]


def is_compatible_ratio_components(components):
    aliases = {name + suffix: name for name in ('serrated', 'tubular', 'villous') for suffix in ('', '_architecture')}
    values = tuple(components or ())
    return bool(values) and all(value in aliases for value in values) and len({aliases[value] for value in values}) >= 2
