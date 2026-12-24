"""No keyword-based Pipeline B routing survives in dynamic morphology clues."""
import pytest
from adenoma_agent.agentflow.stages.stage3_retrieval.task_intent import TaskIntentClassifier,SUBTYPE_DIFFERENTIATION


@pytest.mark.parametrize('text',['Tubular architecture','Dysplasia assessment','High-grade dysplasia assessment','Reactive and regenerative atypia','Low-grade epithelial dysplasia'])
def test_all_visual_targets_use_common_routing(text):
    result=TaskIntentClassifier().classify(dict(clue_id='C01',feature_name=text))
    assert result.intent==SUBTYPE_DIFFERENTIATION
    assert result.pipeline=='Morphology'
    assert result.mandatory_task_role=='none'


def test_hgd_differential_polarity_is_not_rewritten():
    clue=dict(clue_id='C02',feature_name='High-grade epithelial atypia',supports_if_present=['H1'],opposes_if_present=['H2'])
    before=dict(clue)
    TaskIntentClassifier().classify(clue)
    assert clue==before


def test_missing_clue_identity_is_rejected():
    with pytest.raises(ValueError,match='clue_id'):TaskIntentClassifier().classify({})
