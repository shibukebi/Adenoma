"""Assessment scoring fixtures; numeric intervals here are synthetic test policy."""
import copy
import unittest
from dataclasses import replace
from types import SimpleNamespace

from adenoma_agent.agentflow.contracts import EvidenceRecord
from adenoma_agent.agentflow.contracts.state import AgentState
from adenoma_agent.agentflow.storage.ledger import EvidenceLedger
from adenoma_agent.agentflow.stages.stage5_evidence import EvidenceEngine
from adenoma_agent.agentflow.stages.stage5_evidence.compositional_ratio import compositional_ratio_to_evidence
from adenoma_agent.agentflow.stages.stage5_evidence.service import EvidenceUpdateStage
from test_agentflow_v2_state import HYPOTHESIS_SCORES, _seed


def observation(identifier, status='present', roi=None, quality=1.0, evaluability='adequate', metadata=None, **kwargs):
    return EvidenceRecord(identifier, 'case', 'reviewer_evidence', 'basal_crypt_dilation', status,
                          1.0, 'FixtureReviewer', 'fixture', roi_id=roi or identifier,
                          quality=quality, feature_evaluability=evaluability, metadata=metadata or {}, **kwargs)


def composition(clue='C01', patches=None):
    patches = patches or [('P' + str(index), 'villous_architecture' if index < 40 else 'tubular_architecture') for index in range(100)]
    counts = {component: sum(label == component for _, label in patches) for component in ('villous_architecture', 'tubular_architecture')}
    return {'clue_id': clue, 'assessment_type': 'COMPOSITIONAL_RATIO',
            'target_components': list(counts), 'counts': counts,
            'proportions': {key: value / len(patches) for key, value in counts.items()},
            'predictions': [{'patch_id': patch, 'label': label} for patch, label in patches],
            'coverage': {'classified_patch_count': len(patches), 'area_weighted': False}}


class AssessmentPipelineTest(unittest.TestCase):
    def initial(self, configured=False):
        engine = EvidenceEngine()
        if configured:
            rule = copy.deepcopy(engine.knowledge_base.assessment_rules['conventional_architecture_composition'])
            rule['classification_policy'] = {'standard': 'SYNTHETIC_TEST_POLICY', 'specimen_types': ['fixture'],
                'interpretations': {'below_tva_threshold': {'lower': 0, 'upper': 0.25},
                                    'within_tva_range': {'lower': 0.25, 'upper': 0.75}}}
            engine.knowledge_base.assessment_rules['conventional_architecture_composition'] = rule
        ledger = EvidenceLedger('case')
        state = engine.initialize_state('case', include_legacy_discriminators=False, decision_policy_version='assessment_readiness_v1',
            hypothesis_seed_scores=HYPOTHESIS_SCORES,
            hypothesis_seeds=(_seed('S1','H_TA',0.52,1),_seed('S2','H_TVA',0.31,2),_seed('S3','H_INFLAMMATORY',0.05,3)),
            hypothesis_seed_status='available', ledger_snapshot_id=ledger.snapshot().snapshot_id)
        return engine, ledger, state

    def test_explicit_model_target_reaches_scores_without_rule_table(self):
        engine,ledger,state=self.initial()
        ledger.append(observation('a',metadata=dict(hypothesis_id='H_SSL',relation='support',diagnostic_valid=False)))
        updated=engine.update(state,ledger.snapshot())
        self.assertEqual(updated.hypothesis('H_SSL').evidence_score,1)
        self.assertEqual(len(updated.assessment_results),1)
        self.assertEqual(updated.evidence_effects[0].contribution,1)

    def test_latest_same_patch_target_prevents_retry_double_count(self):
        engine,ledger,state=self.initial()
        ledger.append_many([observation('a',patch_id='p',metadata=dict(hypothesis_id='H_SSL',relation='support')),
            observation('b',patch_id='p',metadata=dict(hypothesis_id='H_SSL',relation='conflict'))])
        updated=engine.update(state,ledger.snapshot())
        self.assertEqual(updated.hypothesis('H_SSL').evidence_score,-1)
        self.assertEqual(updated.active_evidence_ids,('b',))
        self.assertEqual(updated.evidence_relations,())

    def test_recompute_does_not_accumulate_scores(self):
        engine,ledger,state=self.initial()
        ledger.append(observation('a',metadata=dict(hypothesis_id='H_SSL',relation='support')))
        first=engine.update(state,ledger.snapshot());second=engine.update(first,ledger.snapshot())
        self.assertEqual(first.hypothesis('H_SSL').evidence_score,second.hypothesis('H_SSL').evidence_score)

    def test_unmapped_morphology_is_retained_for_final_reasoning(self):
        engine,ledger,state=self.initial()
        ledger.append(observation('a',quality=0,metadata=dict(review_status='rejected',independence=0)))
        updated=engine.update(state,ledger.snapshot())
        self.assertEqual(updated.active_evidence_ids,('a',))
        self.assertEqual(updated.assessment_results[0].evidence_ids,('a',))

    def test_space_and_correction_graph_do_not_filter_records(self):
        engine,ledger,state=self.initial()
        ledger.append_many([observation('a',level0_bbox=(0,0,10,10)),observation('b',level0_bbox=(0,0,10,10),correction_of_evidence_id='missing')])
        updated=engine.update(state,ledger.snapshot())
        self.assertEqual(len(updated.assessment_results),2)
        self.assertEqual(updated.evidence_relations,())

    def test_cross_case_is_still_rejected(self):
        engine,ledger,state=self.initial()
        with self.assertRaises(ValueError):ledger.append(replace(observation('a'),case_id='foreign'))
