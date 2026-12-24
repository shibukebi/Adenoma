"""MIL-only hypothesis initialization; no observations, planning or diagnosis."""
from dataclasses import dataclass, fields
from typing import Any, Mapping, Optional

from adenoma_agent.agentflow.stages.stage1_hypothesis.dsmil import DSMILAdapterResult, DSMILHypothesisSeed, direct_11class_probabilities, deterministic_top3
from adenoma_agent.agentflow.knowledge import default_knowledge_base, HypothesisTemplate, direct_diagnosis_knowledge_base
from adenoma_agent.agentflow.stages.stage1_hypothesis.dsmil import MORPHOLOGY_HYPOTHESES
from adenoma_agent.agentflow.contracts.state import initialize_agent_state
from adenoma_agent.agentflow.contracts.state import AgentState




from adenoma_agent.agentflow.contracts.stages import HypothesisGenerationResult as HypothesisInitializationResult


class HypothesisInitializationError(ValueError):
    """A new agent case cannot start without valid MIL initialization."""


class StateInitializer:
    def __init__(self, knowledge_base=None, decision_policy_version="two_condition_v1"):
        self.knowledge_base = knowledge_base or direct_diagnosis_knowledge_base()
        self.decision_policy_version = decision_policy_version

    def initialize_state(self, case_id, *args, include_legacy_discriminators=False, **kwargs):
        decision_version = kwargs.pop('decision_policy_version', 'assessment_readiness_v1' if include_legacy_discriminators else self.decision_policy_version)
        return initialize_agent_state(
            case_id, *args, templates=direct_diagnosis_knowledge_base().hypotheses,
            questions=self.knowledge_base.questions if include_legacy_discriminators else (),
            evidence_processing_version='legacy_feature_v1' if include_legacy_discriminators else 'assessment_v1',
            decision_policy_version=decision_version, **kwargs,
        )


class HypothesisInitializer:
    def __init__(self, evidence_engine=None, legacy_discriminators=False):
        self.evidence_engine = evidence_engine or StateInitializer()
        self.legacy_discriminators = legacy_discriminators

    def initialize(self, case_id, dsmil_result):
        """Return a validated, evidence-free state, or failure without a ranking."""
        try:
            if not isinstance(case_id, str) or not case_id.strip():
                raise ValueError('case_id is required')
            payload = dsmil_result.to_dict() if hasattr(dsmil_result, 'to_dict') else dict(dsmil_result)
            if payload.get('case_id') != case_id:
                raise ValueError('DSMIL case_id does not match initialization case_id')
            allowed = {item.name for item in fields(DSMILAdapterResult)}
            values = {key: value for key, value in payload.items() if key in allowed}
            values['top3_morphology_hypotheses'] = tuple(
                DSMILHypothesisSeed(**dict(seed))
                for seed in payload.get('top3_morphology_hypotheses', ())
            )
            result = DSMILAdapterResult(**values)
            if result.status != 'available':
                raise ValueError(result.unavailable_reason)
            morphology = direct_11class_probabilities(result.dsmil_prediction)
            for key in morphology:
                if abs(morphology[key] - result.morphology_probabilities[key]) > 1e-6:
                    raise ValueError('DSMIL morphology scores disagree with 11-class probabilities')
            # Canonical tie order is fixed for initialization, including incoming JSON results.
            ranked = deterministic_top3(morphology)
            exemplar = result.seeds[0]
            seeds = [DSMILHypothesisSeed(
                seed_id=f'INITIAL_{case_id}_{hypothesis_id}',
                source_model=exemplar.source_model, model_version=exemplar.model_version,
                hypothesis_id=hypothesis_id, score=score, rank=rank,
                evidence_ref=exemplar.evidence_ref, calibration_status=result.calibration_status,
            ).to_dict() for rank, (hypothesis_id, score) in enumerate(ranked, 1)]
            # Preserve producer seed identities where the canonical ranking agrees.
            if [seed['hypothesis_id'] for seed in seeds] == [seed.hypothesis_id for seed in result.seeds]:
                seeds = [seed.to_dict() for seed in result.seeds]
            state = self.evidence_engine.initialize_state(
                case_id=case_id, hypothesis_seed_scores=morphology,
                hypothesis_seeds=seeds, hypothesis_seed_status='available',
                case_context={'dsmil_status': 'available',
                              'dsmil_model_version': result.checkpoint.get('model_version'),
                              'calibration_binding': {'checkpoint_sha256': result.checkpoint.get('sha256') or result.provenance.get('checkpoint_sha256')}},
                schema_version='agent_state_v2',
                include_legacy_discriminators=self.legacy_discriminators,
                global_morphology=tuple(dict(row) for row in payload.get('global_morphology', ())),
            )
            return HypothesisInitializationResult(
                case_id, 'initialized', state, result.to_dict(),
                global_morphology=tuple(dict(row) for row in payload.get('global_morphology', ())),
            )
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
            return HypothesisInitializationResult(str(case_id or ''), 'failed', failure_reason=str(exc))
