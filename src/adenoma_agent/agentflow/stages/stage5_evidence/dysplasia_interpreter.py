from dataclasses import replace
from adenoma_agent.agentflow.contracts.tasks import (
    REQUIREMENTS, SCREENING_FEATURES, SubtypeDysplasiaInterpretation,
)

def interpret_presence(task):
    """Single-target local observation; grading and extent are never inferred."""
    accepted = [r for r in task.observations if r['review_status'] in ('accepted', 'accepted_automated', 'accepted_unmapped')]
    by_roi, ids = {}, set()
    for row in accepted:
        obs = row['observation']
        for finding in obs['findings']:
            if finding['feature_id'] != 'dysplasia_presence':
                continue
            status = finding['status']
            adequate = (obs['quality'].get('overall_evaluability') == 'adequate'
                        and obs['quality'].get('adequate_for_requested_features')
                        and finding['feature_evaluability'] == 'adequate'
                        and finding['status_confidence'] >= 0.5)
            if status != 'not_evaluable' and not adequate:
                status = 'uncertain'
            by_roi.setdefault(obs['primary_roi_id'], set()).add(status)
            ids.add('REV_%s_%s' % (obs['request_id'], finding['feature_id']))
    values = set().union(*by_roi.values()) if by_roi else set()
    if not accepted:
        assessment, presence = 'unassessed', 'unassessed'
    elif any({'present', 'absent'} <= v for v in by_roi.values()):
        assessment, presence = 'conflicting', 'indeterminate'
    elif 'present' in values:
        assessment, presence = 'resolved', 'present'
    elif values == {'absent'}:
        assessment, presence = 'resolved', 'absent_in_reviewed_tissue'
    elif values == {'not_evaluable'}:
        assessment, presence = 'not_evaluable', 'not_evaluable'
    else:
        assessment, presence = 'indeterminate', 'indeterminate'
    results = []
    for hid, requirement in REQUIREMENTS.items():
        known = assessment == 'resolved'
        # A local presence screen has no lesion-alignment contract.  Keep
        # candidate consistency unknown until such a rule and source exist.
        results.append(SubtypeDysplasiaInterpretation(
            hid, requirement, presence, 'not_assessed', 'presence_only', None, 'not_assessed',
            'not_assessed', 'unresolved', 'indeterminate',
            tuple(sorted(ids)), ('Only reviewed tissue; grade and extent not assessed.',),
            reviewed_roi_ids=tuple(sorted(by_roi))))
    return replace(task, assessment_status=assessment, dysplasia_presence=presence,
                   reviewed_roi_ids=tuple(sorted(by_roi)), subtype_interpretations=tuple(results))


def interpret_task(task):
    """Interpret only explicitly accepted, evaluable observations; never seeds."""
    if task.assessment_profile == "standard_colorectal_dysplasia_presence_v1":
        return interpret_presence(task)
    accepted = [row for row in task.observations if row["review_status"] in ("accepted", "accepted_automated", "accepted_unmapped")]
    statuses = {feature: [] for feature in SCREENING_FEATURES}
    evidence_ids = []
    reviewed_rois = set()
    roi_statuses = {}
    for row in accepted:
        observation = row["observation"]
        quality = observation["quality"]
        if quality.get("overall_evaluability") != "adequate" or not quality.get("adequate_for_requested_features"):
            continue
        for finding in observation["findings"]:
            feature = finding["feature_id"]
            if feature not in statuses or finding["feature_evaluability"] != "adequate" or finding["status_confidence"] < 0.5:
                continue
            status = finding["status"]
            reviewed_rois.add(observation['primary_roi_id'])
            statuses[feature].append(status)
            roi_statuses.setdefault((observation["primary_roi_id"], feature), set()).add(status)
            evidence_ids.append("REV_{0}_{1}".format(observation["request_id"], feature))
    conflict = any({"present", "absent"}.issubset(values) for values in roi_statuses.values())

    def resolved(feature):
        values = statuses[feature]
        if "present" in values:
            return "identified"
        if "absent" in values:
            return "not_identified_in_reviewed_tissue"
        return "indeterminate"

    baseline, low, high, reactive = (resolved(feature) for feature in SCREENING_FEATURES)
    neoplastic = baseline
    if "identified" in (baseline, low, high):
        neoplastic = "identified"
    elif baseline == "not_identified_in_reviewed_tissue" and "indeterminate" in (low, high):
        neoplastic = "indeterminate"
    # Conventional grading is checked in its subtype context. An SSL does
    # not require a resolved conventional low-grade finding to assess its
    # additional dysplastic component.
    all_resolved = "indeterminate" not in (neoplastic, high, reactive)
    if any(row["review_status"] == "pending" for row in task.observations):
        assessment = "pending_review"
    elif task.observations and not accepted:
        assessment = "indeterminate"
    elif conflict:
        assessment = "conflicting"
    elif accepted and all_resolved:
        assessment = "resolved"
    elif accepted and all(row["observation"]["quality"].get("overall_evaluability") == "not_evaluable" for row in accepted):
        assessment = "not_evaluable"
    elif accepted:
        assessment = "indeterminate"
    else:
        assessment = "unassessed"
    if assessment == "not_evaluable":
        neoplastic = high = reactive = "not_evaluable"
    # A high-grade finding and a neoplasia-negative finding in the same ROI
    # require review, rather than silently selecting the preferred statement.
    for row in accepted:
        by_id = {f["feature_id"]: f["status"] for f in row["observation"]["findings"]}
        if by_id.get("dysplastic_epithelial_morphology") == "absent" and any(
            by_id.get(f) == "present" for f in ("low_grade_dysplastic_morphology", "high_grade_focus")
        ):
            assessment = "conflicting"
    results = []
    for hypothesis_id, requirement in REQUIREMENTS.items():
        known = assessment == "resolved"
        positive = neoplastic == "identified"
        negative = neoplastic == "not_identified_in_reviewed_tissue"
        consistency, satisfied = "indeterminate", "unresolved"
        if known:
            if requirement in ("intrinsic", "required_for_classification"):
                consistency = "compatible" if positive else "conflicting"
                satisfied = "satisfied" if positive else "not_satisfied"
            elif requirement in ("not_expected", "not_defining"):
                consistency = "conflicting" if positive else "compatible"
                satisfied = "not_defining" if requirement == "not_defining" else ("satisfied" if negative else "not_satisfied")
            else:
                consistency, satisfied = "compatible", "satisfied"
        grade = "unassessed" if not accepted else "indeterminate"
        if known:
            grade = "high_grade" if high == "identified" else "low_grade" if low == "identified" else "not_applicable" if negative else "indeterminate"
        applicability = "conventional_adenoma_grading"
        if hypothesis_id == "H_SSL":
            applicability, grade = "ssld_not_graded", "not_applicable" if known else "unassessed"
        elif hypothesis_id == "H_TSA":
            applicability = "superimposed_high_grade_assessment"
            if known and positive and high != "identified" and low != "identified":
                grade = "not_applicable"
        elif hypothesis_id not in ("H_TA", "H_TVA"):
            applicability = "context_dependent"
        if known and positive and hypothesis_id in ("H_TA", "H_TVA") and grade == "indeterminate":
            consistency, satisfied = "indeterminate", "unresolved"
        role = {
            "optional_component": "additional_component", "intrinsic": "intrinsic",
            "required_for_classification": "classification_required", "not_expected": "not_expected",
            "not_defining": "not_defining",
        }[requirement]
        if not known:
            role = "unresolved"
        elif negative:
            role = "not_identified_in_reviewed_tissue"
        results.append(SubtypeDysplasiaInterpretation(
            hypothesis_id, requirement, neoplastic if accepted else "unassessed",
            reactive if accepted else "unassessed", role, grade, applicability,
            high if accepted else "unassessed", satisfied, consistency,
            tuple(sorted(set(evidence_ids))),
            ("Interpretation applies to reviewed tissue, not whole-slide absence.",),
            reviewed_roi_ids=tuple(sorted(reviewed_rois)),
        ))
    return replace(task, assessment_status=assessment, subtype_interpretations=tuple(results))
