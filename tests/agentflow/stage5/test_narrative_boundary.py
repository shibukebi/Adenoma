import json
from pathlib import Path
from types import SimpleNamespace as NS
from agentflow.fixtures import stage_case
from agentflow.stage4.test_narrative_structuring import extraction,Backend
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import PathoReasonerR1ReviewerBackend
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.narrative import TextStructurer
from adenoma_agent.agentflow.stages.stage5_evidence.engine import reviewer_observation_to_evidence


def test_descriptive_observation_never_gets_numeric_default_or_duplicate_score(tmp_path):
    backend=PathoReasonerR1ReviewerBackend('/unused/python','/unused/runner',observation_mode='narrative_then_structure_v1')
    backend.synthetic_stub=True
    runtime,state,ledger,_,_,retrieval=stage_case(tmp_path,backend=backend)
    runtime.stage4.output_dir=tmp_path/'run';runtime.stage5.output_dir=tmp_path/'run'
    req=runtime.stage4.prepare_request(retrieval.tasks[0]);value=extraction(req)
    raw=' '.join(r['assertion_quote'] for r in value['targets'])+' This image is adequate for assessment.'
    value['contradictions']=[value['targets'][0]['assertion_quote']]
    backend.text_structurer=TextStructurer(Backend(value))
    def call(request,prompt,artifact_dir):
        (artifact_dir/'model_output.txt').write_text(raw);return raw,{}
    backend._call=call
    descriptions=runtime.stage4.run(retrieval)
    assert descriptions.results[0].observation is not None,descriptions.results[0].failure
    obs=descriptions.results[0].observation
    assert obs.source_description['requires_review'] and obs.source_description['warnings']
    assert reviewer_observation_to_evidence(state.case_id,req,obs)==[]
    first=runtime.stage5.run(descriptions,state=state,ledger=ledger)
    second=runtime.stage5.run(descriptions,state=first.state,ledger=ledger)
    assert ledger.snapshot().records==() and not second.state.evidence_effects
    assert len(list((tmp_path/'run/stage5/descriptive_observations').glob('*.json')))==1
    assert second.state.review_history[-1]['evidence_ids']==[]
    assert second.state.review_history[-1]['status']=='descriptive_only'
