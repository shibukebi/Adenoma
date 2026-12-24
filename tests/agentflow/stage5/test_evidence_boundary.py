import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from adenoma_agent.agentflow.contracts.stages import DescriptionBatch
from adenoma_agent.agentflow.contracts.tasks import payload_hash
from adenoma_agent.agentflow.stages.stage4_description import ScriptedReviewerBackend
from adenoma_agent.agentflow.stages.stage2_planning.context import build_planning_input
from agentflow.fixtures import stage_case


class EvidenceBoundaryTest(unittest.TestCase):
    def observed(self, root, origin='llm_plan'):
        backend = ScriptedReviewerBackend({'Q_SSL_HP_CRYPT_BASE': [{'default': 'present'}]})
        runtime, state, ledger, _, _, retrieval = stage_case(root, origin, backend)
        return runtime, state, ledger, runtime.stage4.run(retrieval)

    def test_ordinary_observation_is_accepted_and_scored_without_pending_review(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime, state, ledger, descriptions = self.observed(Path(directory))
            update = runtime.stage5.run(descriptions, state=state, ledger=ledger)
            self.assertTrue(ledger.snapshot().records)
            self.assertTrue(update.observation_ids)
            self.assertTrue(update.progress)
            self.assertTrue(any(h.evidence_score != 0 for h in update.state.hypotheses))
            projected = build_planning_input(update.state, update.snapshot)
            self.assertTrue(projected['observed_evidence'])
            self.assertTrue(all(row['review_status'] == 'accepted' for row in projected['observed_evidence']))
            self.assertTrue(projected['verified_observations'])

    def test_contract_validation_accepts_ordinary_observation_without_human_review(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime, state, ledger, descriptions = self.observed(Path(directory))
            update = runtime.stage5.run(descriptions, state=state, ledger=ledger)
            self.assertTrue(update.evidence)

    def test_replay_is_idempotent_for_ordinary_accepted_observation(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime, state, ledger, descriptions = self.observed(Path(directory))
            observation = descriptions.results[0].observation
            update = runtime.stage5.run(descriptions, state=state, ledger=ledger)
            self.assertTrue(update.evidence)
            snapshot_id = update.snapshot.snapshot_id
            replay = runtime.stage5.run(descriptions, state=update.state, ledger=ledger)
            self.assertEqual(replay.snapshot.snapshot_id, snapshot_id)
            self.assertEqual(len(replay.state.review_history), 1)
            self.assertFalse(replay.progress)

    def test_ordinary_observation_has_no_review_payload_requirement(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime, state, ledger, descriptions = self.observed(Path(directory))
            update = runtime.stage5.run(descriptions, state=state, ledger=ledger)
            self.assertTrue(update.evidence)

    def test_repeated_ordinary_observation_is_not_reingested(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime, state, ledger, descriptions = self.observed(Path(directory))
            first = runtime.stage5.run(descriptions, state=state, ledger=ledger)
            replayed = runtime.stage5.run(descriptions, state=first.state, ledger=ledger)
            self.assertFalse(replayed.progress)
