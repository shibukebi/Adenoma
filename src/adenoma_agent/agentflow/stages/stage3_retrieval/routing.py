"""Protocol-driven Stage 3 retrieval capability routing."""
from typing import Mapping


class UnsupportedAssessmentProtocol(ValueError):
    pass


def compile_assessment(task, registry):
    """Resolve a registered Stage 3 capability from an assessment task/spec."""
    assessment_type = task.get("assessment_type") if isinstance(task, Mapping) else getattr(task, "assessment_type", None)
    if assessment_type == "FOCAL_PRESENCE":
        return registry.resolve("mucosa_aware_roi_sampling")
    if assessment_type == "COMPOSITIONAL_RATIO":
        return registry.resolve("conch_zero_shot_all_patches")
    raise UnsupportedAssessmentProtocol("Unsupported assessment protocol: {0}".format(assessment_type))


__all__ = ("UnsupportedAssessmentProtocol", "compile_assessment")
