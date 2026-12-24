import unittest

from adenoma_agent.agentflow.contracts import EvidenceRecord, ROICandidate
from adenoma_agent.agentflow.evidence import EvidenceEngine
from adenoma_agent.agentflow.ledger import EvidenceLedger
from adenoma_agent.agentflow.planner import LegacyPlanningAgent as PlanningAgent


HYPOTHESIS_SCORES = {
    "H_SSL": 0.04,
    "H_HP": 0.03,
    "H_TSA": 0.03,
    "H_USA": 0.02,
    "H_TA": 0.52,
    "H_TVA": 0.31,
    "H_INFLAMMATORY": 0.05,
}


def _seed(seed_id, hypothesis_id, score, rank):
    return {
        "seed_id": seed_id,
        "source_model": "external_uni_dsmil",
        "model_version": "checkpoint-v2",
        "hypothesis_id": hypothesis_id,
        "score": score,
        "rank": rank,
        "dysplasia_candidate_score": 0.0,
        "evidence_ref": "dsmil://case_001",
        "calibration_status": "uncalibrated_ranking_only",
    }


def _generic_roi():
    return ROICandidate(
        roi_id="ROI_V2_GENERIC",
        slide_id="slide_001",
        level0_bbox=(0, 0, 2048, 2048),
        scale=5.0,
        roi_semantics="manifest_mucosa_candidate",
        candidate_features=(
            "serration_to_crypt_base",
            "basal_crypt_dilation",
            "ectopic_crypt_formation",
            "slit_like_serration",
            "villous_component_present",
            "tubular_villous_mixing",
            "villous_component_extent_estimate",
            "crowded_adenomatous_glands",
            "reactive_regenerative_change",
            "adenomatous_architecture_absent",
            "serrated_architecture_absent",
            "reviewable_mucosa",
        ),
        allowed_reviewers=(
            "SerratedArchitectureReviewer",
            "TSAReviewer",
            "ConventionalArchitectureReviewer",
            "InflammatoryReactiveReviewer",
            "QualityMucosaReviewer",
        ),
        suitability=0.9,
        spatial_coverage=0.8,
        estimated_cost=0.4,
    )


class AgentFlowV2StateTest(unittest.TestCase):
    def _initial_state(self):
        ledger = EvidenceLedger("case_001")
        seeds = (
            _seed("SEED_TA", "H_TA", 0.52, 1),
            _seed("SEED_TVA", "H_TVA", 0.31, 2),
            _seed("SEED_INFLAM", "H_INFLAMMATORY", 0.05, 3),
        )
        state = EvidenceEngine().initialize_state(
            "case_001",
            case_context={"diagnostic_scope_status": "incomplete"},
            hypothesis_seed_scores=HYPOTHESIS_SCORES,
            hypothesis_seeds=seeds,
            hypothesis_seed_status="available",
            ledger_snapshot_id=ledger.snapshot().snapshot_id,
            schema_version="agent_state_v2",
        )
        return ledger, state

    def test_dsmil_seed_orders_all_seven_without_becoming_evidence(self):
        ledger, state = self._initial_state()
        self.assertEqual(state.ledger_snapshot_id, ledger.snapshot().snapshot_id)
        self.assertEqual(state.schema_version, "agent_state_v2")
        self.assertEqual(state.hypothesis_seed_status, "available")
        self.assertEqual(len(state.hypotheses), 7)
        self.assertEqual(len(state.hypothesis_seeds), 3)
        self.assertTrue(all(item.evidence_score == 0.0 for item in state.hypotheses))
        ranked = sorted(state.hypotheses, key=lambda item: (-item.ranking_score, item.hypothesis_id))
        self.assertEqual([item.hypothesis_id for item in ranked[:3]], ["H_TA", "H_TVA", "H_INFLAMMATORY"])
        self.assertAlmostEqual(sum(item.ranking_score for item in state.hypotheses), 1.0)

    def test_seed_changes_initial_discriminator_but_reviewer_evidence_takes_over(self):
        ledger, state = self._initial_state()
        plan = PlanningAgent().plan(
            ledger.snapshot(),
            (_generic_roi(),),
            agent_state=state,
            round_index=0,
            max_actions=4,
        )
        self.assertEqual(plan.selected_question.question_id, "Q_CONVENTIONAL_VILLOUS")
        self.assertEqual(plan.priority_trace["reason"], "dsmil_seeded_discriminator")
        self.assertEqual(
            plan.priority_trace["initial_ranking_source"],
            "external_dsmil_hypothesis_seed",
        )

        ledger.append(
            EvidenceRecord(
                evidence_id="E_REVIEWER_SSL",
                case_id="case_001",
                evidence_type="reviewer_evidence",
                feature="basal_crypt_dilation",
                status="present",
                confidence=1.0,
                source="SerratedArchitectureReviewer",
                source_version="reviewer-v1",
                quality=1.0,
                feature_evaluability="adequate",
                roi_id="ROI_V2_GENERIC",
                scale=5.0,
                level0_bbox=(0, 0, 2048, 2048),
            )
        )
        updated = EvidenceEngine().update(state, ledger.snapshot(), round_id=1)
        ranked = sorted(updated.hypotheses, key=lambda item: (-item.ranking_score, item.hypothesis_id))
        self.assertEqual(ranked[0].hypothesis_id, "H_SSL")
        self.assertEqual(updated.hypothesis_seed_status, "available")
        self.assertEqual(updated.hypothesis_seeds, state.hypothesis_seeds)
        self.assertTrue(updated.belief_history)

    def test_model_unavailable_keeps_all_hypotheses_uniform_and_active(self):
        ledger = EvidenceLedger("case_unavailable")
        state = EvidenceEngine().initialize_state(
            "case_unavailable",
            hypothesis_seed_status="model_unavailable",
            ledger_snapshot_id=ledger.snapshot().snapshot_id,
            schema_version="agent_state_v2",
        )
        self.assertEqual(len(state.hypotheses), 7)
        self.assertEqual(state.hypothesis_seed_status, "model_unavailable")
        self.assertEqual(state.hypothesis_seeds, tuple())
        self.assertTrue(all(item.status == "uncertain" for item in state.hypotheses))
        self.assertEqual(len({round(item.ranking_score, 12) for item in state.hypotheses}), 1)


if __name__ == "__main__":
    unittest.main()
