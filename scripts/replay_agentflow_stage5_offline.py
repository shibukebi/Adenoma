#!/usr/bin/env python3
"""Read-only Stage 1–4 artifact replay using explicitly synthetic Chief output."""
import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from adenoma_agent.agentflow.contracts.state import AgentState
from adenoma_agent.agentflow.storage.ledger import EvidenceLedger
from adenoma_agent.agentflow.stages.stage5_evidence.engine import EvidenceEngine
from adenoma_agent.agentflow.stages.stage5_evidence.chief_assessment import ChiefEvidenceAssessor
from adenoma_agent.agentflow.stages.stage5_evidence.audit import build_contribution_audit, write_contribution_audit

class SyntheticInsufficientChief:
    synthetic_stub = True
    model = 'synthetic-insufficient-contract-check'
    def generate(self, messages, *args):
        payload = json.loads(messages[-1]['content'])
        rows = []
        for a in payload['assessment_context']:
            for hid in payload['candidate_hypotheses']:
                rows.append(dict(assessment_id=a['assessment_id'], evidence_ids=a['evidence_ids'],
                    hypothesis_id=hid, feature_id=a['feature'] or a['metadata']['assessment_key'],
                    direction='insufficient', strength='none', scope=a['scope'],
                    rationale='Synthetic offline contract check; no model interpretation.',
                    limitations=['Not real model validation']))
        result = dict(assessment_id=payload['input_id'], evidence_assessments=rows,
                      unresolved_questions=[], assessment_status='validated')
        return SimpleNamespace(answer=lambda: json.dumps(result), finish_reason='stop')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must be a new directory')
    sources = [p for p in args.source.rglob('*') if p.is_file()]
    def hashes():
        return {str(p.relative_to(args.source)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    before = hashes()
    args.output.mkdir(parents=True)
    raw = json.loads((args.source / 'state/latest.json').read_text())
    state = AgentState.from_dict(raw.get('state', raw))
    # Loading a ledger does not write it; avoid StateStore which rewrites latest.
    ledger = EvidenceLedger(state.case_id, jsonl_path=args.source / 'ledger/evidence.jsonl', replay=True)
    engine = EvidenceEngine()
    engine.chief_evidence_assessor = ChiefEvidenceAssessor(SyntheticInsufficientChief(), args.output)
    snapshot = replace(ledger.snapshot(), records=tuple(r for r in ledger.snapshot().records
        if r.evidence_type in ("reviewer_evidence", "conch_compositional_ratio")))
    first = engine.update(state, snapshot)
    second = engine.update(state, snapshot)
    assert first.evidence_effects == second.evidence_effects
    assert before == hashes(), 'source artifacts changed'
    (args.output / 'state.json').write_text(json.dumps(first.to_dict(), indent=2))
    write_contribution_audit(args.output, build_contribution_audit(first, snapshot))
    (args.output / 'summary.json').write_text(json.dumps(dict(
        synthetic=True, source=str(args.source), source_hashes=before,
        source_unchanged=True, effects=len(first.evidence_effects),
        deterministic_effect_replay=True, dysplasia_observations_created=0,
        limitations=['Synthetic insufficient Chief; no real model validation',
                     'No new Dysplasia evidence; historical observations reused only']), indent=2))

if __name__ == '__main__':
    main()
