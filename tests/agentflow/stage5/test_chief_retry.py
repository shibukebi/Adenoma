"""Synthetic completions exercise retry; no model validation."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from agentflow.stage5.test_chief_evidence_assessment import ChiefAssessmentTest, Backend


def test_length_empty_then_valid_effect_and_feedback():
    with tempfile.TemporaryDirectory() as root:
        engine, ledger, state, backend = ChiefAssessmentTest().initial(root)
        original = backend.generate
        messages_seen = []
        def generate(messages, *args):
            messages_seen.append(messages)
            if len(messages_seen) == 1:
                return SimpleNamespace(answer=lambda: '', finish_reason='length', usage={'reasoning_tokens': 4000})
            return original(messages, *args)
        backend.generate = generate
        updated = engine.update(state, ledger.snapshot())
        assert updated.evidence_effects==()
        assert len(messages_seen)==1
        assert len(list(Path(root).rglob('completion.json')))==1


def test_two_length_failures_no_effect_and_failure_does_not_cache():
    with tempfile.TemporaryDirectory() as root:
        engine, ledger, state, backend = ChiefAssessmentTest().initial(root)
        original = backend.generate
        backend.generate = lambda *args: SimpleNamespace(answer=lambda: '', finish_reason='length')
        updated = engine.update(state, ledger.snapshot())
        assert not updated.evidence_effects
        assert not engine.chief_evidence_assessor.cache
        backend.generate = original
        recovered = engine.update(state, ledger.snapshot())
        assert recovered.evidence_effects
        assert len(list(Path(root).rglob('completion.json'))) == 2


def test_direct_without_root_handoff_records_budget_block_and_direct_stops():
    from agentflow.runtime.test_two_condition_runtime import runtime, run
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory)
        r=runtime(dysplasia_max_actions=0,task_registry={'dysplasia_screening':{'enabled':True}})
        result=run(r,root)
        assert r.last_dysplasia_assessment is None
        assert not (root/'run/dysplasia/unified_handoff.json').exists()
        assert not (root/'run/assessments/dysplasia/latest.json').exists()
        assert result.chief_decision.dysplasia_decision=={}
        assert result.chief_decision.research_prediction['status']=='available'
