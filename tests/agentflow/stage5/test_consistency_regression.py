"""Scope boundaries for disagreements and generated contradiction state."""
import unittest
from dataclasses import replace
from agentflow.stage5.test_assessment_pipeline import observation
from adenoma_agent.agentflow.stages.stage5_evidence.consistency import DiagnosticConsistencyChecker


class ConsistencyRegressionTest(unittest.TestCase):
    def setUp(self):
        self.checker = DiagnosticConsistencyChecker()
        self.positive = observation('POS', roi='SHARED', scale=10, level0_bbox=(0, 0, 100, 100))
        self.negative = replace(self.positive, evidence_id='NEG', status='absent', source='OtherReviewer')

    def relation(self, first, second):
        return self.checker.evidence_disagreement_relations((first, second), 0.5, 0.8)

    def test_same_view_morphology_has_true_contradiction_and_state(self):
        relations = self.relation(self.positive, self.negative)
        self.assertEqual(relations[0].relation_type, 'true_contradiction')
        states = self.checker.contradiction_states((self.positive, self.negative), relations, 3,
                                                  {'H_SSL': {self.positive.feature: None}})
        self.assertEqual(states[0].evidence_ids, ('POS', 'NEG'))
        self.assertEqual(states[0].affected_hypothesis_ids, ('H_SSL',))
        self.assertEqual(states[0].target_roi_ids, ('SHARED',))
        self.assertEqual(states[0].round_created, 3)

    def test_quality_disagreement_is_reserved_for_quality_features(self):
        relations = self.relation(replace(self.positive, feature='reviewable_mucosa'),
                                  replace(self.negative, feature='reviewable_mucosa'))
        self.assertEqual(relations[0].relation_type, 'quality_disagreement')

    def test_different_lesions_or_scales_are_not_same_view_contradiction(self):
        for first, second in (
            (replace(self.positive, metadata={'lesion_id': 'L1'}), replace(self.negative, metadata={'lesion_id': 'L2'})),
            (self.positive, replace(self.negative, scale=40)),
            (replace(self.positive, roi_id='A', level0_bbox=(0, 0, 50, 50)),
             replace(self.negative, roi_id='B', level0_bbox=(100, 100, 150, 150))),
        ):
            with self.subTest(first=first, second=second):
                self.assertEqual(self.relation(first, second)[0].relation_type, 'spatial_heterogeneity')

    def test_purposes_cannot_create_cross_group_conflict(self):
        first = replace(self.positive, metadata={'evidence_group': 'subtype_evidence'})
        second = replace(self.negative, metadata={'evidence_group': 'dysplasia_evidence'})
        self.assertFalse(self.relation(first, second))
