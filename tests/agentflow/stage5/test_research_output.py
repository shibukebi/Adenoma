from dataclasses import replace
import pytest
from adenoma_agent.agentflow.contracts.state import AgentState
from adenoma_agent.agentflow.stages.stage5_evidence.research import freeze_initial, prediction


def test_initial_boundary_and_no_contribution():
    import json
    from pathlib import Path
    source = Path('run/real_141750_650611001_20261118_presence_gpu03/state/snapshots.jsonl')
    if not source.exists(): pytest.skip('historical fixture unavailable')
    raw = json.loads(source.open().readline())['state']
    state = AgentState.from_dict(raw)
    initial = freeze_initial(state)
    ids = initial['initial_top3_order']
    outside = next(h.hypothesis_id for h in state.hypotheses if h.hypothesis_id not in ids)
    changed = replace(state, hypotheses=tuple(replace(h, ranking_score=1.0 if h.hypothesis_id == outside else 0.0) for h in state.hypotheses))
    result = prediction(changed, initial)
    assert result['hypothesis_id'] == ids[0]
    assert result['selection_source'] == 'initial_ranking'
    assert not result['ranking_changed'] and not result['top1_changed']
    with pytest.raises(ValueError): prediction(replace(changed, case_id='other'), initial)
    with pytest.raises(ValueError): freeze_initial(replace(state, candidate_hypothesis_ids=()))
    latest = json.loads(Path(str(source.parent / 'latest.json')).read_text())
    final = AgentState.from_dict(latest.get('state', latest))
    result = prediction(final, initial)
    assert set(result['current_ranked_top3_ids']) == set(ids)
    assert result['initial_top1'] == ids[0]
    assert result['top1_changed'] == (result['hypothesis_id'] != ids[0])
