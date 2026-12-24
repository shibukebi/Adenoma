"""Versioned single-pass research projection; scores are not probabilities."""
from dataclasses import replace

POLICY = "single_pass_top3_research_v1"

def freeze_initial(state):
    ids = tuple(state.candidate_hypothesis_ids)
    if len(ids) != 3 or len(set(ids)) != 3 or state.hypothesis_seed_status != "available":
        raise ValueError("Research output requires three legal Stage 1 candidates")
    seeds = tuple(str(s["hypothesis_id"]) for s in sorted(state.hypothesis_seeds, key=lambda s: int(s["rank"]))[:3])
    if ids != seeds or any(state.hypothesis(h) is None for h in ids):
        raise ValueError("Initial candidates do not match Stage 1 seeds")
    return dict(case_id=state.case_id, initial_state_id=state.state_id,
                initial_top3_ids=list(ids), initial_top3_order=list(ids), stage1_source=list(state.hypothesis_seeds))

def prediction(state, initial):
    ids = initial["initial_top3_order"]
    if state.case_id != initial["case_id"] or tuple(ids) != state.candidate_hypothesis_ids:
        raise ValueError("Frozen candidate/case boundary changed")
    effects = [e for e in state.evidence_effects if e.active and e.contribution != 0 and e.hypothesis_id in ids]
    ranked = sorted(ids, key=lambda h: (-state.hypothesis(h).ranking_score, ids.index(h))) if effects else list(ids)
    top = state.hypothesis(ranked[0])
    return dict(initial, status="available", hypothesis_id=top.hypothesis_id, diagnosis=top.subtype,
        ranking_scope="initial_top3", current_ranked_top3_ids=ranked,
        selection_source="evidence_update" if effects else "initial_ranking",
        evidence_contributed=bool(effects), initial_top1=ids[0], final_top1=ranked[0],
        top1_changed=ids[0] != ranked[0], ranking_changed=ids != ranked,
        evidence_effect_ids=[e.effect_id for e in effects],
        ranking_source=state.diagnostic_confidence.get("ranking_source", "existing_evidence_ranking"),
        calibrated_confidence=None,
        scores_are_probabilities=False)

def project(decision, state, initial):
    result = prediction(state, initial)
    validated = dict(status="available" if decision.status == "final" else "unavailable",
        legacy_status=decision.status, final_label=decision.final_label if decision.status == "final" else None,
        reason=None if decision.status == "final" else "validated_authorization_not_satisfied",
        diagnostic_confidence=dict(state.diagnostic_confidence), readiness=dict(state.diagnostic_readiness),
        evidence_queue=dict(state.evidence_queue))
    limitations = list(decision.unresolved_questions)
    if validated["status"] != "available": limitations.append("validated_decision_unavailable")
    if state.diagnostic_confidence.get("status") != "calibrated": limitations.append("diagnostic_calibration_unavailable")
    if not state.diagnostic_readiness.get("evidence_sufficient"): limitations.append("evidence_insufficient")
    if not state.evidence_queue or state.evidence_queue.get("status") != "evaluated": limitations.append("evidence_queue_not_confirmed_satisfied")
    if not result["evidence_contributed"]: limitations.append("no_effective_evidence_update")
    if not state.dysplasia_assessment or state.dysplasia_assessment.assessment_status != "resolved": limitations.append("dysplasia_unresolved")
    return replace(decision, status="research_completed", final_label=result["diagnosis"],
        final_diagnosis=result["diagnosis"], morphology_hypothesis_id=result["hypothesis_id"],
        diagnostic_confidence=None, output_policy=POLICY, final_label_status="research_single_pass",
        chief_explanation={"status": "not_run"},
        research_prediction=result, validated_decision=validated, limitations=tuple(dict.fromkeys(limitations)),
        morphology_result=dict(decision.morphology_result or {}, research_prediction=result, validated_decision=validated))
