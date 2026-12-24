"""Deterministic Stage 5 consistency checks and subtype–Dysplasia review."""
from collections import defaultdict
from itertools import combinations
from adenoma_agent.agentflow.contracts.domain import EvidenceRelation
from adenoma_agent.agentflow.contracts.evidence_groups import evidence_group

RULES = {
    "hp_high_grade_dysplasia": {
        "leading_hypothesis_id": "H_HP",
        "finding_features": ("high_grade_focus", "high_grade_or_definite_dysplasia"),
    }
}
SCHEMA_VERSION = "subtype_dysplasia_consistency_v1"

class DiagnosticConsistencyChecker:
    """Existing engine compatibility checks; never changes scores."""
    @staticmethod
    def _scales_compatible(first_scale, second_scale):
        if first_scale is None or second_scale is None:
            return True
        first_scale, second_scale = float(first_scale), float(second_scale)
        return min(first_scale, second_scale) > 0 and max(first_scale, second_scale) / min(first_scale, second_scale) <= 2.0 + 1e-9

    def scope_status(self, hypotheses, current):
        if current == 'out_of_scope_suspected':
            return current
        return 'adequate' if any(float(item.evidence_score) > 0.0 and not item.missing_required_features
                                 for item in hypotheses) else 'incomplete'

    def evidence_disagreement_relations(self, records, quality_threshold, iou_threshold):
        output = []
        by_feature = defaultdict(list)
        for record in records:
            if record.status in ("present", "absent") and record.feature_evaluability == "adequate":
                by_feature[record.feature].append(record)
        for feature, rows in by_feature.items():
            for first, second in combinations(rows, 2):
                if evidence_group(first.metadata, first.feature) != evidence_group(second.metadata, second.feature):
                    continue
                if first.status == second.status or min(first.quality, second.quality) < quality_threshold:
                    continue
                same_roi = bool(first.roi_id and first.roi_id == second.roi_id)
                scale_compatible = self._scales_compatible(first.scale, second.scale)
                overlap = self._bbox_iou(first.level0_bbox, second.level0_bbox)
                first_lesion, second_lesion = first.metadata.get('lesion_id'), second.metadata.get('lesion_id')
                same_lesion = not first_lesion or not second_lesion or first_lesion == second_lesion
                same_view = same_lesion and scale_compatible and (same_roi or overlap >= iou_threshold)
                quality_feature = feature in ("reviewable_mucosa", "epithelium_present") or first.source == "QualityMucosaReviewer" or second.source == "QualityMucosaReviewer"
                relation_type = "quality_disagreement" if quality_feature and same_view else "true_contradiction" if same_view else "spatial_heterogeneity"
                output.append(EvidenceRelation(
                    relation_id="REL_" + relation_type.upper() + "_" + first.evidence_id + "_" + second.evidence_id,
                    relation_type=relation_type,
                    evidence_ids=(first.evidence_id, second.evidence_id), feature_id=feature,
                    confidence=min(first.confidence * first.quality, second.confidence * second.quality),
                    metadata={"scope": "reviewed_tissue", "iou": overlap, "same_roi": same_roi,
                              "scale_compatible": scale_compatible},
                ))
        return tuple(output)

    @staticmethod
    def _bbox_iou(first, second):
        first, second = tuple(first or ()), tuple(second or ())
        if len(first) != 4 or len(second) != 4:
            return 0.0
        intersection = max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(0, min(first[3], second[3]) - max(first[1], second[1]))
        union = max(0, first[2]-first[0])*max(0, first[3]-first[1]) + max(0, second[2]-second[0])*max(0, second[3]-second[1]) - intersection
        return intersection / union if union else 0.0

    def contradiction_states(self, records, relations, round_id, rules):
        by_id = {r.evidence_id: r for r in records}
        from adenoma_agent.agentflow.contracts.state import ContradictionState
        return tuple(ContradictionState(
            contradiction_id=relation.relation_id, feature_id=relation.feature_id,
            target_roi_ids=tuple(sorted({by_id[e].roi_id for e in relation.evidence_ids if e in by_id and by_id[e].roi_id})),
            evidence_ids=relation.evidence_ids,
            affected_hypothesis_ids=tuple(sorted(h for h, feature_rules in rules.items() if relation.feature_id in feature_rules)),
            severity=relation.confidence, resolution_status='active', relation_type=relation.relation_type,
            round_created=round_id) for relation in relations
            if relation.relation_type in ('true_contradiction', 'quality_disagreement'))

def review_consistency(state, snapshot, *, review_policy=None):
    records = tuple(snapshot.records)
    order = {item: index for index, item in enumerate(getattr(state, "candidate_hypothesis_ids", ())) }
    leading = max(state.hypotheses, key=lambda h: (h.ranking_score, -order.get(h.hypothesis_id, 9999)), default=None)
    if leading is None:
        return {"schema_version": SCHEMA_VERSION, "case_id": state.case_id, "leading_hypothesis_id": None,
                "review_flags": [], "ranking_modified": False, "dysplasia_state_modified": False}
    task = getattr(state, "dysplasia_assessment", None)
    if task is not None and task.assessment_profile == "standard_colorectal_dysplasia_presence_v1":
        return {"schema_version": SCHEMA_VERSION, "case_id": state.case_id, "leading_hypothesis_id": leading.hypothesis_id, "review_flags": [], "ranking_modified": False, "dysplasia_state_modified": False}
    dysplasia = [r for r in records if r.metadata.get("evidence_group") == "dysplasia_evidence"
                 and r.metadata.get("review_status") in ("accepted", "accepted_automated", "accepted_unmapped")
                 and r.status == "present" and r.feature in RULES["hp_high_grade_dysplasia"]["finding_features"]
                 and r.feature_evaluability == "adequate"]
    flags = []
    if leading.hypothesis_id == "H_HP" and dysplasia:
        lesion_ids = {str(r.metadata.get("lesion_id") or "") for r in dysplasia}
        lesion_ids.discard("")
        scopes = sorted({str(r.metadata.get("observation_scope") or "reviewed_tissue") for r in dysplasia})
        if len(lesion_ids) == 1:
            alignment, flag_type, severity = "same_lesion_confirmed", "potential_diagnostic_discordance", "requires_review"
        elif len(lesion_ids) > 1:
            alignment, flag_type, severity = "different_lesions_confirmed", "multi_lesion_interpretation_limitation", "informational"
        else:
            alignment, flag_type, severity = "insufficient_lesion_alignment", "insufficient_lesion_alignment", "requires_review"
        human = all(bool(r.metadata.get("human_reviewed")) for r in dysplasia)
        flags.append({
            "flag_id": "FLAG_" + leading.hypothesis_id + "_HIGH_GRADE_DYSPLASIA",
            "rule_id": "hp_high_grade_dysplasia",
            "flag_type": flag_type, "severity": severity,
            "subtype_hypothesis_id": leading.hypothesis_id,
            "dysplasia_finding": "high_grade_focus",
            "dysplasia_evidence_ids": [r.evidence_id for r in dysplasia],
            "subtype_evidence_ids": [],
            "lesion_alignment": alignment,
            "observation_scopes": scopes,
            "review_policy": review_policy or next((r.metadata.get("evidence_policy") for r in dysplasia if r.metadata.get("evidence_policy")), None),
            "human_reviewed": human,
            "explanation": "High-grade dysplasia evidence co-occurs with a code-leading HP hypothesis; this requires reassessment without proving the subtype is incorrect.",
            "suggested_review_question": "Are the subtype and dysplasia findings attributable to the same lesion, and is the HP classification adequately supported?",
        })
    return {"schema_version": SCHEMA_VERSION, "case_id": state.case_id,
            "leading_hypothesis_id": leading.hypothesis_id,
            "review_flags": flags, "ranking_modified": False, "dysplasia_state_modified": False}

