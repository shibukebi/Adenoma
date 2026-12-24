from adenoma_agent.agentflow.contracts.validation import L1ValidationError
"""Coordinate the five assessment-based Stage 5 operations."""
from dataclasses import replace

from adenoma_agent.agentflow.contracts.state import BeliefUpdate
from .aggregation import AssessmentAggregator
from .mapping import AssessmentEvidenceMapper
from .hypothesis_update import update_assessment_hypotheses, assessment_rankings
from .readiness import evaluate_readiness
from .normalization import stable_id
from .decision import evaluate_two_conditions
from .confidence import softmax as fusion_softmax
from .groups import partition_evidence, project_evidence_groups


def update_assessments(engine, state, snapshot, current_round, softmax):
    normalized = engine.normalizer.normalize(snapshot.records)                         # 5.1
    active, dysplasia = partition_evidence(normalized.records)
    subtype_ids = {record.evidence_id for record in partition_evidence(snapshot.records)[0]}
    relations = tuple(normalized.relations)
    excluded_ids = {row['evidence_id'] for row in normalized.excluded} | set(normalized.superseded_ids)
    sources, _ = partition_evidence(tuple(record for record in snapshot.records if record.evidence_id not in excluded_ids))
    aggregation_policy = engine.policy.get('assessment_aggregation', {})
    assessments = AssessmentAggregator(aggregation_policy).aggregate(active, relations, sources)  # 5.2
    assessments, effects = AssessmentEvidenceMapper(engine.knowledge_base).map(assessments)        # 5.3
    assessor = getattr(engine, 'chief_evidence_assessor', None)
    if assessor is not None:
        try:
            assessments, inferred = assessor.assess(state, normalized.records, assessments, engine.knowledge_base)
            effects = effects + inferred
        except L1ValidationError:raise
        except Exception as exc:
            assessor.last_result = {"assessment_status": "failed", "unresolved_questions": [str(exc)]}

    effects = tuple(replace(effect, metadata=dict(effect.metadata,
        evidence_policy_sha256=engine.policy_fingerprint)) for effect in effects)
    scores = {hypothesis.hypothesis_id: hypothesis.initial_evidence_score for hypothesis in state.hypotheses}
    groups = set()
    for effect in effects:
        key = (effect.hypothesis_id, effect.metadata['assessment_id'])
        if key in groups:
            raise ValueError('An assessment group contributed twice to one hypothesis')
        groups.add(key)
        scores[effect.hypothesis_id] += effect.contribution
    two_conditions = state.decision_policy_version == 'two_condition_v1'
    confidence = dict(state.diagnostic_confidence)
    if two_conditions:
        if any(hypothesis.initial_evidence_score != 0 for hypothesis in state.hypotheses):
            raise ValueError('Prior-guided fusion requires zero legacy initial evidence offsets')
        confidence = engine.decision_policy.evaluate(state, scores, engine.policy_fingerprint)
        fusion = confidence['fusion_scores']
        ranking = dict(zip(fusion, fusion_softmax(list(fusion.values())))) if fusion else assessment_rankings(state, scores, softmax)
        confidence['ranking_source'] = 'prior_guided_fusion' if fusion else 'uncalibrated_acquisition_fallback'
    else:
        ranking = assessment_rankings(state, scores, softmax)
    # An update confined to Pipeline B must not re-break subtype ties or
    # perturb the original ranking through an unrelated normalization pass.
    if (not (two_conditions and confidence.get('fusion_scores'))
            and effects == state.evidence_effects
            and all(scores[row.hypothesis_id] == row.evidence_score for row in state.hypotheses)):
        ranking = {row.hypothesis_id: row.ranking_score for row in state.hypotheses}
    update_id = stable_id('ASSESSMENT_UPDATE', (snapshot.snapshot_id, current_round))
    hypotheses = update_assessment_hypotheses(state, effects, scores, ranking, update_id,
                                             float('-inf') if two_conditions else engine.policy.get('rejection_score', -2.0))         # 5.4
    if two_conditions:
        hypotheses = tuple(replace(hypothesis,
            calibrated_prior=confidence.get('calibrated_prior', {}).get(hypothesis.hypothesis_id),
            fusion_score=confidence.get('fusion_scores', {}).get(hypothesis.hypothesis_id),
            diagnostic_confidence=confidence.get('probabilities', {}).get(hypothesis.hypothesis_id),
        ) for hypothesis in hypotheses)
    readiness = evaluate_readiness(state, hypotheses, assessments, effects, relations,
                                   aggregation_policy.get('minimum_assessment_quality', 0.5),
                                   engine.policy.get('evidence_margin_threshold', 0.5))            # 5.5
    hypotheses = tuple(replace(hypothesis,
        completed_assessments=tuple(readiness['hypotheses'][hypothesis.hypothesis_id]['completed_assessments']),
        missing_required_assessments=tuple(readiness['hypotheses'][hypothesis.hypothesis_id]['missing_required_assessments']),
        unsatisfied_required_assessments=tuple(readiness['hypotheses'][hypothesis.hypothesis_id]['unsatisfied_required_assessments']),
    ) for hypothesis in hypotheses)
    if two_conditions:
        coverage = readiness['hypotheses']
        decision_state = replace(state, hypotheses=hypotheses, assessment_results=assessments,
                                 evidence_relations=relations, ledger_snapshot_id=snapshot.snapshot_id,
                                 diagnostic_confidence=confidence)
        readiness = evaluate_two_conditions(decision_state, hypotheses, confidence, state.evidence_queue, engine.decision_policy)
        readiness['coverage_diagnostics'] = coverage
    discriminators = engine._discriminator_states(state.discriminators, active, relations)
    update = BeliefUpdate(
        update_id, current_round, snapshot.snapshot_id,
        evidence_score_before={item.hypothesis_id: item.evidence_score for item in state.hypotheses},
        evidence_score_after=scores, belief_before={item.hypothesis_id: item.ranking_score for item in state.hypotheses},
        belief_after=ranking, new_evidence_ids=tuple(record.evidence_id for record in snapshot.records if record.evidence_id not in state.evidence_history),
        active_evidence_ids=tuple(record.evidence_id for record in normalized.records), effects=effects, relations=relations,
        assessment_results=assessments,
        resolved_discriminator_ids=tuple(item.discriminator_id for item in discriminators if item.status == 'resolved'),
        remaining_discriminator_ids=tuple(item.discriminator_id for item in discriminators if item.status != 'resolved'),
    )
    readiness['policy_sha256'] = engine.policy_fingerprint
    if assessor is not None and assessor.last_result is not None:
        readiness['chief_evidence_assessment'] = dict(assessor.last_result)
        readiness['unresolved_questions'] = list(dict.fromkeys(
            list(readiness.get('unresolved_questions', ()))
            + list(assessor.last_result.get('unresolved_questions', ()))))
    if two_conditions:
        readiness['decision_policy_sha256'] = engine.decision_policy.fingerprint
    readiness['normalization'] = {
        'excluded': list(normalized.excluded), 'provenance': dict(normalized.audit),
        'superseded_evidence_ids': list(normalized.superseded_ids),
        'relations': [relation.to_dict() for relation in normalized.relations],
    }
    updated = replace(state,
        state_id='STATE_{0}_{1:06d}_ASSESSMENTS'.format(state.case_id, state.state_version + 1),
        previous_state_id=state.state_id, state_version=state.state_version + 1, round_id=current_round,
        ledger_snapshot_id=snapshot.snapshot_id, hypotheses=hypotheses, discriminators=discriminators,
        evidence_history=tuple(record.evidence_id for record in snapshot.records),
        observation_history=tuple(dict.fromkeys(state.observation_history + tuple(str(record.metadata['observation_id']) for record in active if record.metadata.get('observation_id')))),
        evidence_effects=effects, evidence_relations=relations, assessment_results=assessments,
        belief_history=state.belief_history + (update,), diagnostic_readiness=readiness,
        diagnostic_confidence=confidence,
        active_evidence_ids=tuple(record.evidence_id for record in normalized.records), superseded_evidence_ids=normalized.superseded_ids,
        contradictions=engine._contradiction_states(active, relations, current_round),
        diagnostic_scope_status=('out_of_scope_suspected' if state.diagnostic_scope_status == 'out_of_scope_suspected' else 'adequate' if (confidence.get('status') == 'calibrated' if two_conditions else readiness['evidence_sufficient']) else 'incomplete'),
        top3_coverage_status=engine._top3_coverage_status(state, hypotheses, relations),
    )
    return project_evidence_groups(updated, dysplasia)
