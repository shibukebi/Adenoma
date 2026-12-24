"""Grade observations are ordinary direct diagnostic evidence, without family gates."""
from dataclasses import replace
import pytest
from adenoma_agent.agentflow.contracts.evidence_groups import evidence_group,SUBTYPE_EVIDENCE,DYSPLASIA_EVIDENCE
from adenoma_agent.agentflow.stages.stage5_evidence.fusion_context import prepare_target_for_final_fusion
from adenoma_agent.agentflow.stages.stage5_evidence.groups import project_evidence_groups
from adenoma_agent.agentflow.stages.stage5_evidence.probability_fusion import normalize_scores
from adenoma_agent.agentflow.stages.stage1_hypothesis.service import HypothesisGenerationStage
from agentflow.test_direct_11class import direct_fixture


@pytest.mark.parametrize('feature',['high_grade_focus','dysplasia_presence','low_grade_dysplastic_morphology','reactive_regenerative_changes'])
def test_grade_keywords_never_create_separate_evidence_group(feature):
    assert evidence_group({},feature)==SUBTYPE_EVIDENCE


def test_explicit_historical_group_is_readable():
    assert evidence_group({'evidence_group':DYSPLASIA_EVIDENCE})==DYSPLASIA_EVIDENCE


@pytest.mark.parametrize('target',['dysplasia_presence','high_grade_focus','low_grade_dysplastic_morphology'])
def test_only_trusted_clue_polarity_is_bound(target):
    clue=dict(supports_if_present=['H_TA'],opposes_if_present=['H_HP','H_INFLAMMATORY'])
    bound=prepare_target_for_final_fusion(dict(target_id=target),clue,{})
    assert bound['supports_if_present']==['H_TA']
    assert bound['opposes_if_present']==['H_HP','H_INFLAMMATORY']
    assert bound['absence_significance']=='focal_ancillary'


def test_direct_projection_has_no_independent_assessment_placeholder():
    state=HypothesisGenerationStage().run('case',None,dsmil_result=direct_fixture()).state
    projected=project_evidence_groups(state)
    assert len(projected.hypotheses)==11
    assert all(h.dysplasia_evidence=={} for h in projected.hypotheses)
    assert projected.dysplasia_assessment is None
    assert [(h.hypothesis_id,h.ranking_score) for h in projected.hypotheses]==[(h.hypothesis_id,h.ranking_score) for h in state.hypotheses]


def test_fusion_does_not_preserve_predefined_family_mass():
    scores=dict(direct_fixture().dsmil_prediction)
    scores.update(TAD=.8,HP=.01,Inflammatory=.001)
    p,_=normalize_scores(scores)
    before=direct_fixture().dsmil_prediction
    assert p['TAD']+p['Tubular adenoma']!=pytest.approx(before['TAD']+before['Tubular adenoma'])
    assert p['HP']<before['HP']
