import json
from adenoma_agent.agentflow.contracts.evidence_groups import SUBTYPE_EVIDENCE, evidence_group

# Names are the classifier/prompt taxonomy, not a morphology knowledge base.
PLANNING_DIAGNOSES = {
"H_SSL": "Sessile serrated lesion without high-grade dysplasia",
"H_SSLD": "Sessile serrated lesion with high-grade dysplasia",
"H_TSA": "Traditional serrated adenoma without high-grade dysplasia",
"H_TSAD": "Traditional serrated adenoma with high-grade dysplasia",
"H_TA": "Tubular adenoma without high-grade dysplasia",
"H_TAD": "Tubular adenoma with high-grade dysplasia",
"H_TVA": "Tubulovillous adenoma without high-grade dysplasia",
"H_TVAD": "Tubulovillous adenoma with high-grade dysplasia",
"H_HP": "Hyperplastic polyp", "H_USA": "Unclassified serrated adenoma",
"H_INFLAMMATORY": "Inflammatory polyp",
}


def _json_copy(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))




def validate_planning_input(value):
    """Validate caller-owned data; neither repair nor summarize medical text."""
    def reject_scores(item):
        if isinstance(item, dict):
            for key, nested in item.items():
                if str(key).lower() in {
                    'score', 'scores', 'prior', 'prior_score', 'ranking_score', 'evidence_score',
                    'confidence', 'probability', 'probabilities', 'logit', 'logits',
                    'dsmil_prediction', 'morphology_probabilities', 'dysplasia_candidate_scores',
                }:
                    raise ValueError('Planning input cannot contain prediction scores: ' + str(key))
                reject_scores(nested)
        elif isinstance(item, (tuple, list)):
            for nested in item:
                reject_scores(nested)

    reject_scores(value)
    legacy_required = {"hypotheses", "observed_evidence", "previous_plans", "unresolved_questions"}
    modern_required = {"planning_mode", "hypotheses", "global_morphology", "verified_observations",
                       "previous_plans", "pairwise_coverage", "unresolved_questions"}
    modern_with_compat = modern_required | {"observed_evidence"}
    if not isinstance(value, dict) or set(value) not in (legacy_required, modern_required, modern_with_compat):
        raise ValueError("Stage 2 input must contain the documented planning context fields")
    modern = set(value) in (modern_required, modern_with_compat)
    if modern:
        if value["planning_mode"] not in ("full", "incremental"):
            raise ValueError("planning_mode must be full or incremental")
        for name in ("global_morphology", "verified_observations", "pairwise_coverage"):
            if not isinstance(value[name], list):
                raise ValueError("{0} must be an array".format(name))
            if any(not isinstance(row, dict) for row in value[name]):
                raise ValueError("{0} entries must be objects".format(name))
        forbidden = {"score", "ranking_score", "confidence", "probability", "prior", "logit"}
        for name in ("global_morphology", "verified_observations", "pairwise_coverage"):
            for row in value[name]:
                if forbidden.intersection(row):
                    raise ValueError("{0} cannot contain model scores or confidence values".format(name))
    hypotheses = value["hypotheses"]
    if not isinstance(hypotheses, list) or len(hypotheses) != 3:
        raise ValueError("Stage 2 requires exactly three supplied hypotheses")
    for rank, row in enumerate(hypotheses, 1):
        # H1/H2/H3 are ephemeral references for this planning invocation.
        # Keep accepting the old rank form for replay compatibility.
        if not isinstance(row, dict):
            raise ValueError("Hypotheses must contain an id and diagnosis")
        if set(row) == {"id", "diagnosis"}:
            if row["id"] != "H" + str(rank):
                raise ValueError("Hypothesis ids must preserve supplied H1/H2/H3 order")
        elif set(row) == {"rank", "diagnosis"}:
            if type(row["rank"]) is not int or row["rank"] != rank:
                raise ValueError("Hypotheses must preserve supplied rank 1/2/3")
        else:
            raise ValueError("Hypotheses must contain exactly id/diagnosis")
        if not isinstance(row["diagnosis"], str) or not row["diagnosis"].strip():
            raise ValueError("Hypothesis diagnosis must be nonempty text")
    if len({row["diagnosis"] for row in hypotheses}) != 3:
        raise ValueError("Hypothesis names must be unique")
    if all(set(row) == {"id", "diagnosis"} for row in hypotheses) and [row["id"] for row in hypotheses] != ["H1", "H2", "H3"]:
        raise ValueError("Hypothesis ids must be exactly H1, H2, H3 in current-round order")
    observed_keys = {"feature", "status", "source", "roi_id", "magnification", "review_status"}
    previous_keys = {"clue_id", "feature_name", "execution_status"}
    observation_field = "verified_observations" if modern else "observed_evidence"
    for name in (observation_field, "previous_plans", "unresolved_questions"):
        if not isinstance(value[name], list):
            raise ValueError("{0} must be an array".format(name))
    for row in value[observation_field]:
        if not isinstance(row, dict) or not observed_keys.issubset(row) or set(row) - observed_keys - {"observation_id", "evidence_id"}:
            raise ValueError("Observation fields must preserve provenance and exclude scores")
        if row["status"] not in ("present", "absent", "uncertain", "not_evaluable") or row["review_status"] not in ("pending", "pending_manual_review", "accepted", "accepted_automated", "accepted_unmapped", "rejected", "rejected_contract"):
            raise ValueError("Unknown observation/review status")
        for key, item in row.items():
            if key in ("roi_id", "magnification") and item is None:
                continue
            if not isinstance(item, str) or not item.strip():
                raise ValueError("Observation values must be explicit text or unknown spatial context")
    if modern and "observed_evidence" in value:
        if not isinstance(value["observed_evidence"], list):
            raise ValueError("observed_evidence must be an array")
        for row in value["observed_evidence"]:
            if (not isinstance(row, dict) or not observed_keys.issubset(row)
                    or set(row) - observed_keys - {"observation_id", "evidence_id"}):
                raise ValueError("observed_evidence entries must preserve provenance")
    for row in value["previous_plans"]:
        optional = {"task_id", "action_id", "invocation_id", "attempt_id", "source"}
        if not isinstance(row, dict) or not previous_keys.issubset(row) or set(row) - previous_keys - optional:
            raise ValueError("Previous Planning must contain execution history, not observations or scores")
        if any(not isinstance(item, str) or not item.strip() for item in row.values()):
            raise ValueError("Previous Planning values must be nonempty text")
    if any(not isinstance(item, str) or not item.strip() for item in value["unresolved_questions"]):
        raise ValueError("Unresolved questions must be nonempty strings")
    return _json_copy(value)


def build_planning_input(state, snapshot, previous_plans=None, unresolved_questions=None):
    """Project only actual observations/history; no KB discriminators or scores."""
    if snapshot.case_id != state.case_id or snapshot.snapshot_id != state.ledger_snapshot_id:
        raise ValueError("Planning input state/snapshot identities do not match")
    candidate_ids = tuple(state.candidate_hypothesis_ids)
    if len(candidate_ids) != 3 or any(item not in PLANNING_DIAGNOSES for item in candidate_ids):
        raise ValueError("Planning requires the fixed three-candidate boundary")
    ranked = sorted((state.hypothesis(item) for item in candidate_ids),
                    key=lambda item: (-item.ranking_score, candidate_ids.index(item.hypothesis_id)))
    observed, previous, questions, seen = [], [], [], set()
    modern_contract = hasattr(state, "global_morphology")
    global_morphology = [dict(row) for row in getattr(state, "global_morphology", ())]
    if not global_morphology:
        global_morphology = [
            dict(row) for row in getattr(state, "case_context", {}).get("global_morphology", ())
        ]
    task = getattr(state, "dysplasia_assessment", None)
    task_rows = task.observations if task is not None else ()
    reviewed = {row["observation"]["observation_id"]: row["review_status"] for row in task_rows}

    def add_observation(feature, status, source, roi_id, scale, review_status, observation_id=None, evidence_id=None):
        key = (observation_id or evidence_id, feature, roi_id)
        if key in seen:
            return
        seen.add(key)
        row = {
            "feature": feature, "status": status, "source": source, "roi_id": roi_id,
            "magnification": scale if isinstance(scale, str) else "{0:g}x".format(float(scale)) if scale is not None else None,
            "review_status": review_status,
        }
        if observation_id:
            row["observation_id"] = observation_id
        if evidence_id:
            row["evidence_id"] = evidence_id
        observed.append(row)
        if status in ("uncertain", "not_evaluable") or review_status == "pending":
            questions.append("Review {0} in {1}: observation={2}, review={3}".format(feature, roi_id, status, review_status))

    active_ids = set(state.active_evidence_ids)
    for row in getattr(state, 'observed_evidence', ()):
        if evidence_group(row, row['feature']) != SUBTYPE_EVIDENCE:
            continue
        if row.get('evidence_id') and row['evidence_id'] not in active_ids:
            continue
        add_observation(row['feature'], row['status'], row['source'], row['roi_id'],
                        row['magnification'], row['review_status'], row.get('observation_id'), row.get('evidence_id'))
    for record in snapshot.records:
        if evidence_group(record.metadata, record.feature) != SUBTYPE_EVIDENCE:
            continue
        if record.evidence_id not in active_ids:
            continue
        if record.evidence_type != "reviewer_evidence" or record.status not in ("present", "absent", "uncertain", "not_evaluable"):
            continue
        observation_id = record.metadata.get("observation_id")
        review = reviewed.get(observation_id, record.metadata.get("review_status", "pending"))
        add_observation(record.feature, record.status, record.source, record.roi_id,
                        record.scale, review, observation_id, record.evidence_id)
    # Pipeline B observations and interpretations stay in their own evidence
    # group. Stage 2 receives execution history, not an unlabelled grading task.
    if previous_plans is None:
        # Old rule-generated questions/discriminators are not passed back as
        # medical context. Only explicit LLM clue provenance is reusable here.
        for row in state.review_history:
            if row.get("clue_id") and row.get("feature_name"):
                previous.append({
                    "clue_id": row["clue_id"], "feature_name": row["feature_name"],
                    "execution_status": row.get("execution_status", "observed" if row.get("status") == "evidence" else "failed"),
                    "invocation_id": row["planning_invocation_id"],
                })
                if row.get("stage2_attempt_id"):
                    previous[-1]["attempt_id"] = row["stage2_attempt_id"]
        if task is not None and task.vlm_attempt_ids:
            previous.append({
                "clue_id": task.task_id, "task_id": task.task_id,
                "feature_name": "Independent mandatory dysplasia screening",
                "execution_status": task.workflow_status, "source": "system_mandatory_screening",
            })
    else:
        previous = previous_plans
    # Only observation/measurement gaps may flow back. Required medical rules,
    # hypothesis-specific rule effects and scores stay downstream in Stage 5.
    questions.extend(getattr(state, 'diagnostic_readiness', {}).get('planning_questions', ()))
    if unresolved_questions is not None:
        questions.extend(unresolved_questions)
    for relation in state.evidence_relations:
        if relation.relation_type in ("true_contradiction", "quality_disagreement"):
            questions.append("Resolve {0} for {1}; evidence references: {2}".format(
                relation.relation_type, relation.feature_id, ", ".join(relation.evidence_ids),
            ))
    pairwise_coverage = []
    for row in previous:
        if row.get("clue_id") and row.get("feature_name"):
            pairwise_coverage.append({
                "clue_id": row["clue_id"],
                "feature_name": row["feature_name"],
                "execution_status": row["execution_status"],
            })
    payload = {
        "hypotheses": [{"id": "H{0}".format(index), "diagnosis": PLANNING_DIAGNOSES[item.hypothesis_id]}
                       for index, item in enumerate(ranked, 1)],
        "previous_plans": previous,
        "unresolved_questions": list(dict.fromkeys(questions)),
    }
    if modern_contract:
        payload.update({
        "planning_mode": "incremental" if previous else "full",
        "global_morphology": global_morphology,
        "verified_observations": [row for row in observed if row.get("review_status") in ("accepted", "accepted_automated", "accepted_unmapped")],
        # Compatibility projection for existing replay readers.  New Stage 2
        # consumers should use verified_observations and unresolved_questions.
        "observed_evidence": observed,
        "pairwise_coverage": pairwise_coverage,
        })
    else:
        payload["observed_evidence"] = observed
    return validate_planning_input(payload)


