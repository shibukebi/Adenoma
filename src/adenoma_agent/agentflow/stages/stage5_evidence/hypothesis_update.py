"""Hypothesis ranking updates for Stage 5.

This module contains the state transition from feature-level evidence effects
to updated hypothesis states.  It deliberately does not read the Ledger or
interpret mandatory dysplasia observations; those concerns stay at the Stage 5
service boundary and in the dedicated interpreter.
"""
from collections import defaultdict

from adenoma_agent.agentflow.contracts.state import HypothesisState


def update_hypothesis_states(state, records, effects, scores, rankings, update_id, rejection_score=-2.0):
    """Return updated hypotheses from already-adjudicated evidence effects."""
    determinate = defaultdict(set)
    for record in records:
        if record.status in ("present", "absent") and record.feature_evaluability == "adequate":
            determinate[record.feature].add(record.evidence_id)
    output = []
    for previous in state.hypotheses:
        supporting = tuple(sorted(
            effect.evidence_id for effect in effects
            if effect.hypothesis_id == previous.hypothesis_id
            and effect.active and effect.direction == "support"
        ))
        contradicting = tuple(sorted(
            effect.evidence_id for effect in effects
            if effect.hypothesis_id == previous.hypothesis_id
            and effect.active and effect.direction == "oppose"
        ))
        observed_required = tuple(
            feature for feature in previous.required_features if determinate.get(feature)
        )
        missing_required = tuple(
            feature for feature in previous.required_features if feature not in observed_required
        )
        score = scores[previous.hypothesis_id]
        delta = score - previous.evidence_score
        if score <= float(rejection_score):
            status = "rejected"
        elif delta > 1e-12:
            status = "strengthened"
        elif delta < -1e-12:
            status = "weakened"
        elif score == 0.0:
            status = "uncertain"
        else:
            status = "active"
        output.append(HypothesisState(
            hypothesis_id=previous.hypothesis_id,
            pathway=previous.pathway,
            subtype=previous.subtype,
            evidence_score=score,
            prior_score=previous.prior_score,
            ranking_score=rankings[previous.hypothesis_id],
            status=status,
            supporting_evidence_ids=supporting,
            contradicting_evidence_ids=contradicting,
            required_features=previous.required_features,
            observed_required_features=observed_required,
            missing_required_features=missing_required,
            update_ids=tuple(previous.update_ids) + (update_id,),
        ))
    output.sort(key=lambda item: (-item.ranking_score, item.hypothesis_id))
    return tuple(output)


__all__ = ("update_hypothesis_states",)


def update_assessment_hypotheses(state, effects, scores, rankings, update_id, rejection_score=-2.0):
    """5.4 One net contribution per independent group, recomputed from S0."""
    from dataclasses import replace
    output = []
    for previous in state.hypotheses:
        own = [effect for effect in effects if effect.hypothesis_id == previous.hypothesis_id and effect.active]
        supporting = sorted({evidence_id for effect in own if effect.direction == 'support' and effect.contribution > 0
                             for evidence_id in effect.metadata.get('witness_evidence_ids', ())})
        opposing = sorted({evidence_id for effect in own if effect.direction == 'oppose' and effect.contribution < 0
                           for evidence_id in effect.metadata.get('witness_evidence_ids', ())})
        delta = scores[previous.hypothesis_id] - previous.evidence_score
        status = 'strengthened' if delta > 1e-12 else 'weakened' if delta < -1e-12 else 'uncertain' if scores[previous.hypothesis_id] == 0 else 'active'
        if scores[previous.hypothesis_id] <= rejection_score:
            status = 'rejected'
        output.append(replace(previous, evidence_score=scores[previous.hypothesis_id], ranking_score=rankings[previous.hypothesis_id],
                              status=status, supporting_evidence_ids=tuple(supporting), contradicting_evidence_ids=tuple(opposing),
                              update_ids=previous.update_ids + (update_id,)))
    return tuple(sorted(output, key=lambda item: (-item.ranking_score, item.hypothesis_id)))


def assessment_rankings(state, scores, softmax):
    """Scores determine rank; classifier priors break ties only."""
    ids = [hypothesis.hypothesis_id for hypothesis in state.hypotheses]
    if len(set(scores.values())) == 1:
        values = {key: state.hypothesis(key).prior_score for key in ids}
        tie_values = dict(values)
    else:
        values = dict(zip(ids, softmax([scores[key] for key in ids])))
        tie_values = scores
    gaps = [right - left for left, right in zip(sorted(set(values.values())), sorted(set(values.values()))[1:])]
    epsilon = min(1e-9, min(gaps) / (10 * len(ids))) if gaps else 1e-9
    candidate_order = {key: index for index, key in enumerate(state.candidate_hypothesis_ids)}
    groups = defaultdict(list)
    for key in ids:
        groups[tie_values[key]].append(key)
    for members in groups.values():
        if len(members) < 2:
            continue
        members.sort(key=lambda key: (-state.hypothesis(key).prior_score, candidate_order.get(key, len(ids)), key))
        for index, key in enumerate(members):
            values[key] += epsilon * (len(members) - index)
    denominator = sum(values.values())
    return {key: value / denominator for key, value in values.items()}
