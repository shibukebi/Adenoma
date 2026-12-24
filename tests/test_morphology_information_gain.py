import unittest
from dataclasses import replace

from adenoma_agent.agentflow.contracts import ROICandidate
from adenoma_agent.agentflow.evidence import EvidenceEngine
from adenoma_agent.agentflow.knowledge import default_knowledge_base
from adenoma_agent.agentflow.ledger import EvidenceLedger
from adenoma_agent.agentflow.planner import LegacyPlanningAgent as PlanningAgent


def _seed(hypothesis_id, score, rank):
    return {
        "seed_id": "SEED_" + hypothesis_id,
        "source_model": "fixture-dsmil",
        "model_version": "fixture-v1",
        "hypothesis_id": hypothesis_id,
        "score": score,
        "rank": rank,
        "dysplasia_candidate_score": 0.0,
        "evidence_ref": "fixture://case_001",
        "calibration_status": "uncalibrated_ranking_only",
    }


def _roi():
    return ROICandidate(
        roi_id="ROI_001",
        slide_id="slide_001",
        level0_bbox=(0, 0, 1024, 1024),
        scale=5.0,
        roi_semantics="manifest_mucosa_candidate",
        candidate_features=(
            "serration_to_crypt_base",
            "basal_crypt_dilation",
            "surface_limited_serration",
            "straight_crypt_bases",
            "ectopic_crypt_formation",
            "slit_like_serration",
            "villous_component_present",
            "tubular_villous_mixing",
            "reactive_regenerative_change",
            "adenomatous_architecture_absent",
            "serrated_architecture_absent",
        ),
        allowed_reviewers=(
            "SerratedArchitectureReviewer",
            "TSAReviewer",
            "ConventionalArchitectureReviewer",
            "InflammatoryReactiveReviewer",
        ),
        suitability=0.95,
        spatial_coverage=0.90,
        estimated_cost=0.20,
    )


class MorphologyInformationGainTest(unittest.TestCase):
    def _state(self):
        ledger = EvidenceLedger("case_001")
        scores = {
            "H_SSL": 0.45,
            "H_HP": 0.40,
            "H_TSA": 0.15,
            "H_USA": 0.0,
            "H_TA": 0.0,
            "H_TVA": 0.0,
            "H_INFLAMMATORY": 0.0,
        }
        seeds = (
            _seed("H_SSL", 0.45, 1),
            _seed("H_HP", 0.40, 2),
            _seed("H_TSA", 0.15, 3),
        )
        return EvidenceEngine().initialize_state(
            "case_001",
            hypothesis_seed_scores=scores,
            hypothesis_seeds=seeds,
            hypothesis_seed_status="available",
            ledger_snapshot_id=ledger.snapshot().snapshot_id,
            schema_version="agent_state_v2",
        ), ledger

    def test_candidate_boundary_is_fixed_to_initial_top3(self):
        state, _ = self._state()
        self.assertEqual(
            state.candidate_hypothesis_ids,
            ("H_SSL", "H_HP", "H_TSA"),
        )
        self.assertEqual(state.top3_coverage_status, "adequate")

    def test_planner_ranks_only_the_fixed_top3(self):
        state, ledger = self._state()
        plan = PlanningAgent().plan(
            ledger.snapshot(),
            (_roi(),),
            agent_state=state,
            round_index=0,
            max_actions=4,
        )
        self.assertEqual(
            {item.hypothesis_id for item in plan.ranked_hypotheses},
            {"H_SSL", "H_HP", "H_TSA"},
        )

    def test_crypt_base_question_has_positive_pairwise_gain(self):
        state, ledger = self._state()
        planner = PlanningAgent()
        view = planner.reducer.reduce(ledger.snapshot())
        ranked = planner._assess_state(state, view)
        question = next(
            item for item in planner.knowledge_base.questions
            if item.question_id == "Q_SSL_HP_CRYPT_BASE"
        )
        gain, trace = planner._morphology_information_gain(
            state, ranked, question, (_roi(),)
        )
        self.assertGreater(gain, 0.0)
        self.assertGreater(trace["pairwise_gain"], 0.0)
        self.assertEqual(
            set(trace["candidate_hypothesis_ids"]),
            {"H_SSL", "H_HP", "H_TSA"},
        )

    def test_slit_like_serration_separates_tsa_from_hp(self):
        state, ledger = self._state()
        planner = PlanningAgent()
        view = planner.reducer.reduce(ledger.snapshot())
        ranked = planner._assess_state(state, view)
        questions = {
            item.question_id: item for item in planner.knowledge_base.questions
        }
        crypt_gain, _ = planner._morphology_information_gain(
            state, ranked, questions["Q_SSL_HP_CRYPT_BASE"], (_roi(),)
        )
        tsa_gain, _ = planner._morphology_information_gain(
            state, ranked, questions["Q_TSA_SIGNATURE"], (_roi(),)
        )
        self.assertGreater(crypt_gain, 0.0)
        self.assertGreater(tsa_gain, 0.0)

    def test_missing_dsmil_does_not_create_an_arbitrary_candidate_set(self):
        ledger = EvidenceLedger("case_unavailable")
        state = EvidenceEngine().initialize_state(
            "case_unavailable",
            hypothesis_seed_status="model_unavailable",
            ledger_snapshot_id=ledger.snapshot().snapshot_id,
            schema_version="agent_state_v2",
        )
        plan = PlanningAgent().plan(
            ledger.snapshot(),
            (_roi(),),
            agent_state=state,
            round_index=0,
            max_actions=4,
        )
        self.assertTrue(plan.stop)
        self.assertEqual(plan.termination_status, "unresolved_stop")
        self.assertEqual(plan.stop_reason, "top3_unavailable")

    def test_rejected_candidate_is_removed_from_active_ranking(self):
        state, ledger = self._state()
        rejected = tuple(
            replace(item, status="rejected") if item.hypothesis_id == "H_HP" else item
            for item in state.hypotheses
        )
        state = replace(state, hypotheses=rejected)
        ranked = PlanningAgent()._assess_state(
            state,
            PlanningAgent().reducer.reduce(ledger.snapshot()),
        )
        self.assertNotIn("H_HP", {item.hypothesis_id for item in ranked})

    def test_all_rejected_top3_stops_without_expansion(self):
        state, ledger = self._state()
        rejected = tuple(
            replace(item, status="rejected")
            if item.hypothesis_id in {"H_SSL", "H_HP", "H_TSA"}
            else item
            for item in state.hypotheses
        )
        state = replace(
            state,
            hypotheses=rejected,
            top3_coverage_status="all_contradicted",
        )
        plan = PlanningAgent().plan(
            ledger.snapshot(),
            (_roi(),),
            agent_state=state,
            round_index=1,
            max_actions=4,
        )
        self.assertTrue(plan.stop)
        self.assertEqual(plan.stop_reason, "top3_coverage_insufficient")
        self.assertEqual(plan.termination_status, "unresolved_stop")


if __name__ == "__main__":
    unittest.main()
