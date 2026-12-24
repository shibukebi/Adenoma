"""Linear exact source/target de-duplication; no spatial or dependency filtering."""
import hashlib
import math
import json
from dataclasses import dataclass, field
from typing import Mapping

from adenoma_agent.agentflow.contracts.domain import EvidenceRelation
from adenoma_agent.agentflow.contracts.evidence_groups import evidence_group


def stable_id(prefix, values):
    body = "\x1f".join(str(value) for value in values)
    return prefix + "_" + hashlib.sha256(body.encode('utf-8')).hexdigest()[:16]


def bbox_iou(first, second):
    first, second = tuple(first or ()), tuple(second or ())
    if len(first) != 4 or len(second) != 4:
        return 0.0
    intersection = max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(0, min(first[3], second[3]) - max(first[1], second[1]))
    union = max(0, first[2]-first[0])*max(0, first[3]-first[1]) + max(0, second[2]-second[0])*max(0, second[3]-second[1]) - intersection
    return intersection / union if union > 0 else 0.0


_stable_id = stable_id


@dataclass(frozen=True)
class NormalizationResult:
    records: tuple
    superseded_ids: tuple
    relations: tuple
    independence: Mapping
    excluded: tuple = ()
    audit: Mapping = field(default_factory=dict)


class EvidenceNormalizer:
    """Exact source/target de-duplication only; latest ledger entry wins."""
    def __init__(self, overlap_correlation_iou=0.5, minimum_correlated_independence=0.1):
        self.overlap_correlation_iou=overlap_correlation_iou
        self.minimum_correlated_independence=minimum_correlated_independence

    def normalize(self, records):
        from adenoma_agent.agentflow.contracts.validation import L1ValidationError
        records=tuple(records)
        if len({r.case_id for r in records})>1:raise L1ValidationError('Normalization cannot mix cases')
        latest={};identities={};images={};excluded=[]
        for index,record in enumerate(records):
            if record.evidence_id in identities and identities[record.evidence_id]!=record:raise L1ValidationError('Conflicting evidence identity')
            identities[record.evidence_id]=record
            if any(not math.isfinite(float(v)) for v in (record.confidence,record.quality) if v is not None) or record.value is not None and not math.isfinite(float(record.value)):raise L1ValidationError('Nonfinite evidence number')
            patch=record.patch_id or record.metadata.get('patch_id')
            image=record.metadata.get('image_sha256')
            if patch and image:
                if patch in images and images[patch]!=image:raise L1ValidationError('Patch bound to different images')
                images[patch]=image
            if record.evidence_type=='validation_audit':continue
            key=self._exact_key(record)
            latest[key]=(index,record)
        retained=tuple(r for _,r in sorted(latest.values(),key=lambda pair:pair[0]))
        active_ids={r.evidence_id for r in retained}
        superseded={r.evidence_id for r in records if r.evidence_id not in active_ids and r.evidence_type!='validation_audit'}
        excluded=[dict(evidence_id=eid,reason='exact_duplicate_replaced_by_latest') for eid in sorted(superseded)]
        return NormalizationResult(retained,tuple(sorted(superseded)),(),{r.evidence_id:1.0 for r in retained},tuple(excluded),
            {r.evidence_id:dict(patch_id=r.patch_id,target=self._exact_key(r)[-1],normalization='exact_latest_only') for r in retained})

    def _active_records(self,records):
        result=self.normalize(records)
        return result.records,set(result.superseded_ids),list(result.relations),dict(result.independence)

    @staticmethod
    def _record_independence(record):return 1.0

    @staticmethod
    def _exact_key(record):
        metadata=record.metadata
        patch=record.patch_id or metadata.get('patch_id')
        target=metadata.get('target_diagnosis') or metadata.get('hypothesis_id') or metadata.get('target_hypothesis_id') or metadata.get('target_id') or (tuple(sorted(metadata['hypothesis_relations'])) if isinstance(metadata.get('hypothesis_relations'),dict) else record.feature)
        return record.case_id,patch or record.evidence_id,target
