"""Canonical unified Direct dysplasia assessment contract."""

DYSPLASIA_PROFILE_ID = "standard_colorectal_dysplasia_presence_v1"
LEGACY_DYSPLASIA_PROFILE_ID = "standard_colorectal_dysplasia_v1"
LEGACY_DYSPLASIA_TARGETS = (
    "dysplasia_presence",
    "dysplasia_grade",
    "high_grade_focus",
    "reactive_regenerative_differential",
)
PRESENCE_TARGETS = ("dysplasia_presence",)
DYSPLASIA_TARGETS = PRESENCE_TARGETS

def validate_dysplasia_plan(plan, validation_mode='strict'):
    if validation_mode=='research':
        return isinstance(plan,dict),None if isinstance(plan,dict) else 'Planning metadata must be an object'
    if not isinstance(plan, dict) or plan.get("required") is not True:
        return False, "Dysplasia planning must be required"
    profile = plan.get("assessment_profile")
    if profile == DYSPLASIA_PROFILE_ID:
        if tuple(plan.get("assessment_targets", ())) != PRESENCE_TARGETS:
            return False, "Presence profile requires exactly dysplasia_presence"
        if len(plan.get("retrieval_descriptions", ())) != 1 or not all(str(x).strip() for x in plan.get("retrieval_descriptions", ())):
            return False, "Presence profile requires one retrieval description"
        return True, None
    if profile == LEGACY_DYSPLASIA_PROFILE_ID:
        # Explicit compatibility only; callers must opt into the legacy profile.
        texts = " ".join(str(x).casefold() for x in plan.get("assessment_targets", ()))
        required = {"dysplasia_presence": ("presence", "neoplastic"), "dysplasia_grade": ("grade", "low", "high"), "high_grade_focus": ("high", "grade", "focus"), "reactive_regenerative_differential": ("reactive", "regenerative")}
        missing = [name for name, words in required.items() if not all(word in texts for word in words)]
        return (not missing, "Missing fixed dysplasia target(s): " + ", ".join(missing) if missing else None)
    return False, "Dysplasia assessment_profile must be " + DYSPLASIA_PROFILE_ID

