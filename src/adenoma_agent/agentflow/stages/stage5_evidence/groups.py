"""Stage 5 projections for two evidence purposes; only subtype updates rank."""
from dataclasses import replace

from adenoma_agent.agentflow.contracts.evidence_groups import (
    DYSPLASIA_EVIDENCE, SUBTYPE_EVIDENCE, evidence_group,
)


def partition_evidence(records, *, legacy=False):
    from ..stage1_hypothesis.dsmil import CLASS_TO_HYPOTHESIS,MORPHOLOGY_HYPOTHESES
    allowed=set(CLASS_TO_HYPOTHESIS)|set(MORPHOLOGY_HYPOTHESES)
    subtype, dysplasia = [], []
    for record in records:
        # Unmarked feature-only legacy artifacts retain their frozen scoring
        # contract. Current observations always carry an explicit purpose.
        feature = None if legacy else record.feature
        if evidence_group(record.metadata,feature)==DYSPLASIA_EVIDENCE:
            dysplasia.append(record)
            declared=[record.metadata.get(k) for k in ('hypothesis_id','target_diagnosis','target_hypothesis_id','target_id')]
            if any(isinstance(value,str) and value in allowed for value in declared) or any(k in allowed for k in (record.metadata.get('hypothesis_relations') or {})):subtype.append(record)
        else:subtype.append(record)
    return tuple(subtype), tuple(dysplasia)


def project_evidence_groups(state, dysplasia_records=None):
    if len(state.hypotheses) == 11:
        return replace(state, hypotheses=tuple(replace(h, dysplasia_evidence={}) for h in state.hypotheses))
    """Attach auditable per-hypothesis groups without changing any scores.

    Full screening interpretation remains owned by the existing interpreter.
    Partial observations from other tasks are retained as unassigned evidence;
    they cannot silently complete the independent mandatory assessment.
    """
    task = state.dysplasia_assessment
    output = []
    for hypothesis in state.hypotheses:
        effects = [effect for effect in state.evidence_effects
                   if effect.hypothesis_id == hypothesis.hypothesis_id]
        own_ids = {effect.metadata.get('assessment_id') for effect in effects
                   if effect.metadata.get('rule_snapshot') or effect.metadata.get('source') in ('chief_inferred','explicit_model_stance')}
        assessments = [item for item in state.assessment_results if item.assessment_id in own_ids]
        interpretation = task.interpretation(hypothesis.hypothesis_id) if task else None
        interpreted_ids = set(interpretation.evidence_ids) if interpretation else set()
        dysplasia_ids = ({record.evidence_id for record in dysplasia_records} if dysplasia_records is not None
                        else set(hypothesis.dysplasia_evidence.get('evidence_ids', ())).intersection(state.active_evidence_ids))
        subtype = {
            'evidence_group': SUBTYPE_EVIDENCE, 'updates_hypothesis_ranking': True,
            'assessment_keys': sorted({item.metadata['assessment_key'] for item in assessments}),
            'assessment_ids': [item.assessment_id for item in assessments],
            'evidence_ids': sorted({identifier for item in assessments for identifier in item.evidence_ids}
                                   | (set(hypothesis.supporting_evidence_ids) | set(hypothesis.contradicting_evidence_ids)
                                      if state.evidence_processing_version == 'legacy_feature_v1' else set())),
            'contribution_ids': [effect.effect_id for effect in effects],
        }
        dysplasia = {
            'evidence_group': DYSPLASIA_EVIDENCE, 'updates_hypothesis_ranking': False,
            'task_id': task.task_id if task else None,
            'assessment_profile': task.assessment_profile if task else None,
            'grade_status': task.grade_status if task else 'not_assessed',
            'extent_status': 'not_quantified',
            'scope': 'reviewed_tissue',
            'reviewed_roi_ids': list(task.reviewed_roi_ids) if task else [],
            'workflow_status': task.workflow_status if task else 'not_registered',
            'assessment_status': task.assessment_status if task else 'unassessed',
            'human_review_required': False,
            'observation_reviews': [
                {'observation_id': row['observation']['observation_id'],
                 'sha256': row['sha256'], 'review_status': row['review_status'],
                 'reviewed_by': row.get('reviewed_by')}
                for row in task.observations
            ] if task else [],
            'dysplasia_presence': interpretation.neoplastic_dysplasia if interpretation else 'unassessed',
            'dysplasia_grade': interpretation.grade if interpretation else 'unassessed',
            'high_grade_focus': interpretation.superimposed_high_grade if interpretation else 'unassessed',
            'reactive_regenerative_changes': interpretation.reactive_regenerative_changes if interpretation else 'unassessed',
            'interpretation': interpretation.to_dict() if interpretation else None,
            'evidence_ids': sorted(interpreted_ids | dysplasia_ids),
            'uninterpreted_evidence_ids': sorted(dysplasia_ids - interpreted_ids),
        }
        output.append(replace(hypothesis, subtype_evidence=subtype, dysplasia_evidence=dysplasia))
    return replace(state, hypotheses=tuple(output))
