"""Preserve composition measurements; no clinical threshold or feature projection."""
import hashlib
import json
import math

from adenoma_agent.agentflow.contracts.domain import EvidenceRecord
from adenoma_agent.agentflow.contracts.evidence_groups import SUBTYPE_EVIDENCE

# Historical import compatibility only. No default clinical cutpoint is applied.
VILLOUS_TUBULAR_THRESHOLD = None


def compositional_ratio_to_evidence(case_id, result, *, task_id=None, action_id=None,
                                    source_version='', threshold=None, quality=1.0,
                                    level0_bbox=(), assessment_key='conventional_architecture_composition',
                                    lesion_id=None, validity=None, specimen_type=None,
                                    patch_set_id=None, patch_index_id=None,
                                    sampling_coverage=None, measurement_basis='patch_count_fraction',
                                    clue_ids=(), correction_of_evidence_id=None, supersedes_evidence_ids=(),
                                    absence_significance=None, ratio_definition=None, hypotheses_mapping=None):
    if threshold is not None:
        raise ValueError('Composition thresholds belong to a scoped assessment rule, not feature projection')
    if not str(case_id).strip():
        raise ValueError('case_id is required')
    payload = result.to_dict() if hasattr(result, 'to_dict') else dict(result)
    if payload.get('assessment_type') != 'COMPOSITIONAL_RATIO':
        raise ValueError('Expected COMPOSITIONAL_RATIO result')
    hierarchical = payload.get('protocol_id') == 'conch_hierarchical_architecture_v1'
    if hierarchical:
        from ..stage4_description.conch_zero_shot_all_patches.hierarchical import validate_measurement
        validate_measurement(payload)
        assessment_key = 'hierarchical_architecture_composition_v1'
        if payload.get('measurement_status') == 'no_valid_measurement':
            return ()
    counts = dict(payload.get('counts') or {})
    if not counts or any(type(value) is not int or value < 0 for value in counts.values()):
        raise ValueError('Composition requires non-negative integer component counts')
    coverage = dict(payload.get('coverage') or {})
    total = coverage.get('classified_patch_count', sum(counts.values()))
    if type(total) is not int:
        raise ValueError('Composition patch denominator must be an integer')
    if total <= 0 or total < sum(counts.values()):
        raise ValueError('Invalid composition patch denominator')
    proportions = dict(payload.get('proportions_all_classified' if hierarchical else 'proportions') or {})
    if any(not math.isfinite(float(value)) or not 0 <= float(value) <= 1 for value in proportions.values()):
        raise ValueError('Composition proportions must be finite and in [0,1]')
    if not math.isfinite(float(quality)) or not 0 <= float(quality) <= 1:
        raise ValueError('Composition quality must be finite and in [0,1]')
    metadata = {
        'evidence_group': SUBTYPE_EVIDENCE,
        'pipeline_id': 'MORPHOLOGY', 'assessment_id': task_id,
        'task_id': task_id, 'reviewer_id': 'CONCHZeroShotAllPatch',
        'assessment_type': 'COMPOSITIONAL_RATIO', 'assessment_key': assessment_key,
        'assessment_task_id': task_id, 'clue_id': payload.get('clue_id'),
        'clue_ids': list(clue_ids or payload.get('clue_ids', [])), 'composition': payload,
        'lesion_id': lesion_id or payload.get('lesion_id'),
        'validity': dict(validity or payload.get('validity') or {}),
        'specimen_type': specimen_type or payload.get('specimen_type'),
        'patch_set_id': patch_set_id or payload.get('patch_set_id'),
        'patch_index_id': patch_index_id or payload.get('patch_index_id'),
        'sampling_coverage': dict(sampling_coverage or payload.get('sampling_coverage') or {}),
        'measurement_basis': measurement_basis,
        'scope': 'sampled_regions', 'review_status': payload.get('review_status', 'accepted'),
    }
    if absence_significance is not None:
        from .planning_context import absence_significance as read_significance
        metadata['absence_significance'] = read_significance(spec={'absence_significance': absence_significance})
    if ratio_definition:
        metadata['ratio_definition'] = ratio_definition
    if hypotheses_mapping:
        metadata['hypotheses_mapping'] = dict(hypotheses_mapping)
    if hierarchical:
        if set(counts) != {'serrated', 'tubular', 'villous'} or sum(counts.values()) != total:
            raise ValueError('Invalid hierarchical counts')
        if any(abs(proportions.get(k, -1) - v / total) > 1e-12 for k, v in counts.items()):
            raise ValueError('Invalid hierarchical proportions')
        metadata.update(protocol_id=payload['protocol_id'], schema_version=payload['schema_version'],
                        scalar_metric='villous_fraction_all_classified', scalar_denominator='all_classified_patches',
                        diagnostic_scoring_status='unmapped')
    digest = hashlib.sha256(json.dumps(
        [case_id, task_id, action_id, source_version, metadata, quality, list(level0_bbox), correction_of_evidence_id, list(supersedes_evidence_ids)],
        sort_keys=True, ensure_ascii=False, allow_nan=False,
    ).encode('utf-8')).hexdigest()[:24]
    return (EvidenceRecord(
        evidence_id='COMPOSITION_' + digest, case_id=case_id,
        evidence_type='conch_compositional_ratio', feature=assessment_key,
        status='measurement', value=counts['villous'] / total if hierarchical else counts.get('villous_architecture', 0) / total,
        confidence=1.0, quality=quality, feature_evaluability='adequate' if quality > 0 else 'not_evaluable',
        source='CONCHZeroShot', source_version=source_version or 'unreported',
        planner_action_id=action_id or task_id, level0_bbox=level0_bbox, metadata=metadata,
        correction_of_evidence_id=correction_of_evidence_id, supersedes_evidence_ids=tuple(supersedes_evidence_ids),
    ),)


__all__ = ('VILLOUS_TUBULAR_THRESHOLD', 'compositional_ratio_to_evidence')
