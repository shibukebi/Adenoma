from adenoma_agent.agentflow.contracts.magnification import PRIMARY_MAGNIFICATION_POLICY

def normalize_ratio_clues(plan):
    """Separate measured composition from binary feature polarity, with an audit."""
    from copy import deepcopy
    if not isinstance(plan, dict):
        return []
    clues = plan.get('morphology_clues')
    if not isinstance(clues, list):
        return []
    entries = plan.get('clue_assessment_specs')
    specs = {s['clue_id']: s for s in entries if isinstance(s, dict)
             and isinstance(s.get('clue_id'), str)} if isinstance(entries, list) else {}
    warnings = []
    for clue in clues:
        if not isinstance(clue, dict):
            continue
        spec = specs.get(clue['clue_id'], {}) if isinstance(clue.get('clue_id'), str) else {}
        if clue.get('evaluation_scope') != 'global' and spec.get('assessment_type') != 'COMPOSITIONAL_RATIO':
            continue
        changes = {}
        for key, value in [('absence_significance', 'defining'), ('visual_options', None),
                           ('supports_if_present', []), ('opposes_if_present', [])]:
            if key not in clue or clue[key] != value:
                changes[key] = dict(before=deepcopy(clue.get(key)), after=deepcopy(value))
                clue[key] = deepcopy(value)
        if spec and spec.get('absence_significance') != 'defining':
            changes['spec.absence_significance'] = dict(before=spec.get('absence_significance'), after='defining')
            spec['absence_significance'] = 'defining'
        if changes:
            warnings.append(dict(code='ratio_clue_normalized', clue_id=clue.get('clue_id'), changes=changes))
    return warnings


def planning_report(plan, magnification_contract="singleton_array_v1"):
    """Record parsing and ratio normalization only. No plan validation or repair."""
    warnings = normalize_ratio_clues(plan)
    clues = plan.get("morphology_clues") if isinstance(plan, dict) else None

    def references(field):
        return [c.get("clue_id") for c in clues if isinstance(c, dict)
                and isinstance(c.get(field), list) and "H1" in c[field]] if isinstance(clues, list) else []

    return dict(valid=True, validation_performed=False, errors=[], warnings=warnings,
                primary_magnification_policy=("single_value_magnification_v2"
                    if magnification_contract == "single_value_v2" else PRIMARY_MAGNIFICATION_POLICY),
                supporting_clue_ids=references("supports_if_present"),
                counterevidence_clue_ids=references("opposes_if_present"))


def validate_morphology_plan(plan, input_payload, *, magnification_contract="singleton_array_v1", **legacy):
    """Compatibility entry point. Legacy validation flags no longer affect output."""
    return planning_report(plan, magnification_contract)
