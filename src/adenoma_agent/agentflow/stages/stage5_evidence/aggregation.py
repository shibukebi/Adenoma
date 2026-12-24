"""Preserve each extracted assessment and its explicit target metadata."""
from adenoma_agent.agentflow.contracts.domain import AssessmentResult
from .normalization import stable_id

def _provenance(records):
    return {
        'source_evidence_ids': [record.evidence_id for record in records],
        'source_clue_ids': sorted({str(clue) for record in records
            for clue in tuple(record.metadata.get('clue_ids') or ()) + ((record.metadata['clue_id'],) if record.metadata.get('clue_id') else ())}),
        'observation_ids': sorted({str(record.metadata['observation_id']) for record in records if record.metadata.get('observation_id')}),
        'roi_ids': sorted({record.roi_id for record in records if record.roi_id}),
        'sources': sorted({record.source + ':' + record.source_version for record in records}),
    }

def is_assessment(record):
    """Raw preprocessing tiles and technical failures are not model assessments."""
    if record.status=='invocation_failure' or record.evidence_type=='validation_audit':return False
    return (record.evidence_type in ('reviewer_evidence','conch_compositional_ratio')
        or bool(record.metadata.get('assessment_type'))
        or record.metadata.get('relation') in ('support','conflict','not_observed')
        or any(record.metadata.get(key) for key in ('hypothesis_id','target_diagnosis','hypothesis_relations')))


class AssessmentAggregator:
    def __init__(self,policy=None):self.policy=policy or {}

    def aggregate(self,records,relations=(),source_records=None):
        output=[]
        for record in records:
            if not is_assessment(record):continue
            metadata=dict(record.metadata)
            kind=metadata.get('assessment_type','FOCAL_PRESENCE')
            measurement=dict(metadata.get('measurement') or {})
            if record.value is not None:measurement.setdefault(record.feature,record.value)
            composition=metadata.get('composition') or {}
            metadata.setdefault('confidence',record.confidence)
            metadata.setdefault('effect_strength',1.0)
            metadata.setdefault('assessment_key',record.feature)
            metadata.setdefault('lesion_id','unspecified')
            output.append(AssessmentResult(assessment_id=stable_id('ASSESSMENT',(record.evidence_id,)),assessment_type=kind,
                feature=record.feature,observation_count=1,positive_observations=int(record.status=='present'),
                negative_observations=int(record.status=='absent'),uncertain_observations=int(record.status not in ('present','absent')),
                aggregated_finding=metadata.get('relation',{'present':'present','absent':'not_identified'}.get(record.status,'uncertain')),
                assessment_status='measured' if kind=='COMPOSITIONAL_RATIO' else 'positive' if record.status=='present' else 'negative_in_sample' if record.status=='absent' else 'unresolved',
                scope=metadata.get('scope','sampled_regions'),quality=record.quality,coverage=1.0,
                measurement=measurement,components=composition,evidence_ids=(record.evidence_id,),
                provenance=_provenance((record,)),metadata=metadata))
        return tuple(output)


class FocalPresenceAggregator:
    """Compatibility API; no quality, coverage or spatial gating."""
    def __init__(self,*args,**kwargs):pass
    def aggregate(self,records,identity,relations=()):
        return AssessmentAggregator().aggregate(records,relations)[-1]

class CompositionalRatioAggregator(FocalPresenceAggregator):
    pass
