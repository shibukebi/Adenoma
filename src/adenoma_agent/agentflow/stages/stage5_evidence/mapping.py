"""Map explicit model diagnostic stances algebraically; no composition rule table."""
import math
from dataclasses import replace
from adenoma_agent.agentflow.contracts.domain import EvidenceEffect
from adenoma_agent.agentflow.contracts.validation import L1ValidationError
from ..stage1_hypothesis.dsmil import CLASS_TO_HYPOTHESIS, MORPHOLOGY_HYPOTHESES
from .normalization import stable_id


def target_relations(assessment):
    metadata=assessment.metadata
    relations=metadata.get('hypothesis_relations')
    if isinstance(relations,dict):return list(relations.items())
    target=metadata.get('target_diagnosis') or metadata.get('hypothesis_id') or metadata.get('target_hypothesis_id')
    if target is None and metadata.get('target_id') in set(CLASS_TO_HYPOTHESIS)|set(MORPHOLOGY_HYPOTHESES):target=metadata['target_id']
    if target is None and assessment.feature in set(CLASS_TO_HYPOTHESIS)|set(MORPHOLOGY_HYPOTHESES):target=assessment.feature
    if target is None:return []
    relation=metadata.get('relation') or metadata.get('stance') or assessment.aggregated_finding
    relation={'present':'support','not_identified':'not_observed','absent':'not_observed','uncertain':'not_observed','opposed':'conflict','oppose':'conflict'}.get(relation,relation)
    return [(target,relation)]


class AssessmentEvidenceMapper:
    def __init__(self,knowledge_base):self.knowledge_base=knowledge_base

    def map(self,assessments):
        interpreted=[];effects=[]
        for assessment in assessments:
            relations=target_relations(assessment)
            interpreted.append(replace(assessment,metadata=dict(assessment.metadata,
                diagnostic_mapping_status='explicit_model_target' if relations else 'forwarded_without_diagnostic_target')))
            totals={};origins={}
            for target,relation in relations:
                hypothesis=CLASS_TO_HYPOTHESIS.get(target,target)
                if hypothesis not in MORPHOLOGY_HYPOTHESES:raise ValueError('Unknown diagnostic target: '+str(target))
                if relation not in ('support','conflict','not_observed'):raise ValueError('Invalid model stance')
                weight=assessment.metadata.get('score_weight',1.0)
                if type(weight) not in (int,float) or not math.isfinite(weight) or weight<0:raise L1ValidationError('Invalid score weight')
                totals[hypothesis]=totals.get(hypothesis,0)+{'support':1,'conflict':-1,'not_observed':0}[relation]*weight
                origins.setdefault(hypothesis,[]).append(dict(target_diagnosis=target,relation=relation))
            for hypothesis,delta in totals.items():
                if not math.isfinite(delta):raise L1ValidationError('Nonfinite score increment')
                sign=1 if delta>0 else -1 if delta<0 else 0
                direction={1:'support',-1:'oppose',0:'neutral'}[sign]
                effects.append(EvidenceEffect(effect_id=stable_id('MODEL_STANCE',(assessment.assessment_id,hypothesis)),
                    evidence_id=assessment.assessment_id,hypothesis_id=hypothesis,feature_id=assessment.feature or hypothesis,
                    direction=direction,sign=sign,diagnostic_weight=abs(delta),confidence=1.0,quality=1.0,independence=1.0,
                    kb_rule_id='model_stance_math_v2',metadata=dict(assessment.metadata,assessment_id=assessment.assessment_id,
                        assessment_key=assessment.metadata.get('assessment_key',assessment.feature),assessment_type=assessment.assessment_type,
                        source='explicit_model_stance',source_evidence_ids=list(assessment.evidence_ids),target_relations=origins[hypothesis],
                        coefficient_policy='support=+weight, conflict=-weight, not_observed=0; no confidence claim')))
        return tuple(interpreted),tuple(effects)
