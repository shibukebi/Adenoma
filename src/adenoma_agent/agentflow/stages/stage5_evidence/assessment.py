"""Evidence-based hypothesis assessment shared with the legacy control plane."""
from adenoma_agent.agentflow.contracts.domain import HypothesisAssessment
from .reducer import dysplasia_state_from_view


def _clamp(value):
    return max(0.0, min(1.0, float(value)))


def candidate_ids(state):
    """Return the immutable candidate boundary used by the current run.

    Older/replayed states do not have the field.  In that case the method
    preserves the historical seven-hypothesis behavior; available DSMIL
    states use their structured top-3 seeds.
    """
    explicit = tuple(getattr(state, "candidate_hypothesis_ids", ()) or ())
    if explicit:
        return explicit
    if str(getattr(state, "hypothesis_seed_status", "")) == "model_unavailable":
        # There is no defensible top-3 boundary without the external seed;
        # retain the seven hypotheses for audit, but do not plan a
        # morphology review against an arbitrary subset.
        return tuple()
    seeds = tuple(getattr(state, "hypothesis_seeds", ()) or ())
    if str(getattr(state, "hypothesis_seed_status", "")) == "available" and seeds:
        ordered = sorted(
            seeds,
            key=lambda item: (
                int(dict(item).get("rank", 99)),
                str(dict(item).get("hypothesis_id", "")),
            ),
        )
        ids = tuple(str(dict(item).get("hypothesis_id")) for item in ordered[:3])
        if all(ids):
            return ids
    return tuple(item.hypothesis_id for item in state.hypotheses)


def assess_state(knowledge_base, state, view):
    dysplasia_state = dysplasia_state_from_view(view)
    ids = candidate_ids(state)
    candidate_set = set(ids)
    candidate_items = [
        item
        for item in state.hypotheses
        if item.hypothesis_id in candidate_set and item.status != "rejected"
    ]
    candidate_total = sum(
        max(0.0, float(item.ranking_score))
        for item in candidate_items
    )
    output = []
    for item in candidate_items:
        template = knowledge_base.hypothesis(item.hypothesis_id)
        active_effects = [
            effect
            for effect in state.evidence_effects
            if effect.active and effect.hypothesis_id == item.hypothesis_id
        ]
        conflict_mass = sum(
            abs(effect.contribution)
            for effect in active_effects
            if effect.direction == "oppose"
        )
        total_mass = sum(abs(effect.contribution) for effect in active_effects)
        coverage = len(item.observed_required_features) / float(
            max(1, len(item.required_features))
        )
        required_supported = all(
            any(
                effect.feature_id == feature_id
                and effect.direction == "support"
                and effect.active
                for effect in active_effects
            )
            for feature_id in item.required_features
        )
        assessment_mode = getattr(state, 'evidence_processing_version', 'legacy_feature_v1') == 'assessment_v1'
        if assessment_mode:
            coverage = len(set(item.required_assessments).intersection(item.completed_assessments)) / float(max(1, len(item.required_assessments)))
            required_supported = state.diagnostic_readiness.get('hypotheses', {}).get(item.hypothesis_id, {}).get('evidence_sufficient', False)
        output.append(
            HypothesisAssessment(
                hypothesis_id=item.hypothesis_id,
                pathway=item.pathway,
                subtype=item.subtype,
                dysplasia_state=dysplasia_state,
                dysplasia_applicability=template.dysplasia_applicability,
                observed_supporting_evidence=item.supporting_evidence_ids,
                observed_conflict_evidence=item.contradicting_evidence_ids,
                missing_required_evidence=item.missing_required_assessments if assessment_mode else item.missing_required_features,
                plausibility_score=(
                    item.ranking_score / candidate_total
                    if candidate_total > 0.0
                    else 1.0 / float(max(1, len(ids)))
                ),
                required_evidence_coverage=_clamp(coverage),
                conflict_score=_clamp(conflict_mass / total_mass if total_mass else 0.0),
                decision_ready=(
                    bool(state.diagnostic_readiness.get('diagnostic_ready'))
                    and state.diagnostic_readiness.get('leading_hypothesis_id') == item.hypothesis_id
                    if state.decision_policy_version == 'two_condition_v1'
                    else required_supported and item.evidence_score > 0.0
                ),
            )
        )
    output.sort(key=lambda value: (-value.plausibility_score, value.hypothesis_id))
    return tuple(output)

