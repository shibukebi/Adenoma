"""Explicit pipeline identity derived from task contract, never Reviewer name."""

PIPELINE_MORPHOLOGY = "MORPHOLOGY"
PIPELINE_DYSPLASIA = "DYSPLASIA"
PIPELINE_IDS = (PIPELINE_MORPHOLOGY, PIPELINE_DYSPLASIA)
DYSPLASIA_TASK_PROFILES = frozenset((
    "mandatory_dysplasia_screening",
    "high_grade_dysplasia_assessment",
    "dysplasia_presence_screening",
))


def pipeline_id_for(task_profile, origin=None):
    """Resolve pipeline from registered task contract and origin.

    ``reviewer_id`` is intentionally absent from this function. A single
    Reviewer implementation may serve both pipeline identities.
    """
    if str(origin or "") == "system_mandatory" or str(task_profile or "") in DYSPLASIA_TASK_PROFILES:
        return PIPELINE_DYSPLASIA
    return PIPELINE_MORPHOLOGY


__all__ = [
    "PIPELINE_MORPHOLOGY", "PIPELINE_DYSPLASIA", "PIPELINE_IDS",
    "DYSPLASIA_TASK_PROFILES", "pipeline_id_for",
]
