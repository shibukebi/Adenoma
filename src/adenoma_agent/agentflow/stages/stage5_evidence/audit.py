"""Read-only attribution and consistency audit for Stage 5."""
import json
from pathlib import Path

def build_contribution_audit(state, snapshot, *, source_run_id=None, ranking_policy_hash=None, review_policy=None, initial=None):
    records = {r.evidence_id: r for r in snapshot.records}
    assessments = {a.assessment_id: a for a in state.assessment_results}
    rows = []
    for effect in state.evidence_effects:
        assessment = assessments.get(effect.evidence_id)
        metadata = dict(effect.metadata or {})
        source_ids = list(assessment.evidence_ids) if assessment else list(metadata.get("source_evidence_ids", ()))
        source_rows = [records[x] for x in source_ids if x in records]
        active = bool(effect.active and all(r.metadata.get("review_status", "accepted") in ("accepted", "accepted_automated", "accepted_unmapped") for r in source_rows))
        exclusion = None
        if not active:
            exclusion = "inactive_or_review_not_accepted"
        elif metadata.get("diagnostic_mapping_status") == "unmapped":
            exclusion = "unmapped_feature"
        row = {
            "assessment_id": effect.evidence_id,
            "evidence_group_id": metadata.get("assessment_key") or (assessment.metadata.get("assessment_key") if assessment else effect.feature_id),
            "hypothesis_id": effect.hypothesis_id,
            "source_evidence_ids": source_ids,
            "source_clue_ids": list((assessment.provenance if assessment else {}).get("source_clue_ids", metadata.get("source_clue_ids", ()))),
            "source_roi_ids": [r.roi_id for r in source_rows if r.roi_id],
            "source_task_ids": sorted({str(r.metadata.get("task_id")) for r in source_rows if r.metadata.get("task_id")}),
            "patch_ids": sorted({str(r.patch_id) for r in source_rows if r.patch_id}),
            "assessment_domain": (assessment.metadata.get("assessment_domain") if assessment else metadata.get("assessment_domain")),
            "finding": assessment.aggregated_finding if assessment else metadata.get("status"),
            "observation_scope": assessment.scope if assessment else metadata.get("scope"),
            "rule_id": effect.kb_rule_id,
            "rule_snapshot_sha256": metadata.get("rule_sha256"),
            "effect": effect.direction,
            "diagnostic_weight": effect.diagnostic_weight,
            "confidence_factor": effect.confidence,
            "quality_factor": effect.quality,
            "independence_factor": effect.independence,
            "effective_contribution": effect.contribution if active else 0.0,
            "mapping_status": "mapped" if not exclusion else "unmapped" if exclusion == "unmapped_feature" else "excluded",
            "active_status": bool(effect.active),
            "scoring_status": "scored" if active and exclusion is None else "excluded",
            "exclusion_reason": exclusion,
            "review_policy": review_policy,
            "human_reviewed": all(r.metadata.get("human_reviewed", False) for r in source_rows) if source_rows else None,
        }
        rows.append(row)
    reconciliation = []
    for hypothesis in state.hypotheses:
        total = sum(float(r["effective_contribution"]) for r in rows if r["hypothesis_id"] == hypothesis.hypothesis_id)
        difference = (float(hypothesis.initial_evidence_score) + total) - float(hypothesis.evidence_score)
        reconciliation.append({
            "hypothesis_id": hypothesis.hypothesis_id,
            "initial_evidence_score": hypothesis.initial_evidence_score,
            "sum_group_contributions": total,
            "final_evidence_score": hypothesis.evidence_score,
            "reconciliation_status": "matched" if abs(difference) <= 1e-9 else "mismatch",
            "absolute_difference": abs(difference),
        })
    from .research import freeze_initial, prediction
    try:
        attribution = prediction(state, initial or freeze_initial(state))
        attribution["final_ranking_top1"] = attribution["final_top1"]
        attribution["ranking_changed_by_evidence"] = attribution["ranking_changed"]
    except ValueError:
        attribution = {"status": "unavailable", "reason": "initial_top3_unavailable"}
    assessment_updates = []
    for assessment in state.assessment_results:
        effects = [e for e in state.evidence_effects if e.evidence_id == assessment.assessment_id]
        assessment_updates.append({
            'assessment_id': assessment.assessment_id, 'evidence_ids': list(assessment.evidence_ids),
            'accepted': bool(assessment.evidence_ids), 'entered_aggregation': True,
            'interpretation_path': ('chief_inferred' if any(e.metadata.get('source') == 'chief_inferred' for e in effects)
                                    else 'fixed_rule' if effects else 'not_interpreted'),
            'no_contribution_reason': None if effects else 'no_applicable_effect_or_neutral_insufficient',
            'effect_ids': [e.effect_id for e in effects],
            'score_update': reconciliation, 'ranking_attribution': attribution})
    from .consistency import review_consistency
    consistency = review_consistency(state, snapshot, review_policy=review_policy)
    return {"schema_version": "stage5_contribution_audit_v1", "source_run_id": source_run_id,
            "source_state_id": state.state_id, "source_ledger_snapshot_id": snapshot.snapshot_id,
            "ranking_policy_hash": ranking_policy_hash, "review_policy": review_policy,
            "assessment_updates": assessment_updates, "contributions": rows, "reconciliation": reconciliation,
            "ranking_attribution": attribution, "consistency_review": consistency}

def write_contribution_audit(output_dir, audit):
    directory = Path(output_dir) / "stage5"; directory.mkdir(parents=True, exist_ok=True)
    for name, value in (("contribution_audit.json", audit), ("contribution_reconciliation.json", audit["reconciliation"]),
                        ("ranking_attribution.json", audit["ranking_attribution"]),
                        ("consistency_review.json", audit["consistency_review"])):
        (directory / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

