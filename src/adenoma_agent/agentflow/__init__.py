"""Current AgentFlow v2 control plane.

The package root intentionally avoids importing the legacy v1 Architecture
Classifier and Spatial Evaluator. Historical v1 modules remain available by
their explicit submodule paths for artifact inspection and rollback work.
"""

from adenoma_agent.agentflow.chief import RuleBasedChiefAgent
from adenoma_agent.agentflow.contracts.domain import ChiefDecision, ConflictObject, EvidenceEffect, EvidenceRecord, EvidenceRelation, LedgerSnapshot, PlanDecision, ReviewerObservation, ROICandidate, SpecimenInput
from adenoma_agent.agentflow.stages.stage1_hypothesis.dsmil import DSMILAdapterResult, DSMILHypothesisAdapter, DSMILHypothesisSeed, DSMILPluginError, DSMILValidationError, direct_11class_probabilities, deterministic_top3, validate_uni_feature_cache
from adenoma_agent.agentflow.stages.stage5_evidence.engine import EvidenceEngine, bbox_iou, softmax_uncalibrated
from adenoma_agent.agentflow.stages.stage5_evidence.compositional_ratio import VILLOUS_TUBULAR_THRESHOLD, compositional_ratio_to_evidence
from adenoma_agent.agentflow.contracts.tasks import MandatoryAssessmentTask, SubtypeDysplasiaInterpretation
from adenoma_agent.agentflow.storage.assessments import DysplasiaAssessmentStore
from adenoma_agent.agentflow.chief import DysplasiaLabelProjection
from adenoma_agent.agentflow.stages.stage1_hypothesis.initializer import HypothesisInitializer, HypothesisInitializationResult, HypothesisInitializationError
from adenoma_agent.agentflow.stages.stage1_hypothesis.base import HypothesisGenerator
from adenoma_agent.agentflow.knowledge import (
    FeatureProfile,
    FeatureRule,
    KnowledgeBase,
    default_knowledge_base,
)
from adenoma_agent.agentflow.storage.ledger import EvidenceLedger
from adenoma_agent.agentflow.runtime.inputs import MucosaEvidenceBridge
from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowOrchestratorV2, AgentFlowV2Orchestrator, AgentFlowV2Result, ExistingImageROICropper, VirtualROICropper, WSIROICropperV2
from adenoma_agent.agentflow.stages.stage2_planning.service import PlanningAgent, Stage2PlanningResult, build_planning_input
from adenoma_agent.agentflow.stages.stage3_retrieval.assessment_planner import ClueAssessmentSpec, ClueAssessmentTask, ClueAssessmentPlanner
from adenoma_agent.agentflow.legacy.planner import LegacyPlanningAgent
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer import HttpReviewerBackend, PathoReasonerR1ReviewerBackend, ReviewerRegistry, ScriptedReviewerBackend
from adenoma_agent.agentflow.stages.stage3_retrieval.candidates import ManifestROICandidateBuilder
from adenoma_agent.agentflow.stages.stage3_retrieval.compiler import MorphologyTaskCompiler, RetrievalStrategyCompiler, RetrievalPlanCompiler, RetrievalCompiler, UnsupportedAssessmentProtocol, compile_assessment
from adenoma_agent.agentflow.stages.stage3_retrieval.scheduler import RetrievalScheduler
from adenoma_agent.agentflow.stages.stage3_retrieval.tools import RetrievalToolRegistry, RetrievalToolSpec
from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.conch import ConchZeroShotAllPatchClient, ConchCompositionalRatioResult, aggregate_compositional_ratio, build_conch_patch_rows
from adenoma_agent.agentflow.stages.stage4_description.assessment import AssessmentDescriptionDispatcher, UnsupportedAssessmentRoute
from adenoma_agent.agentflow.stages.stage3_retrieval.mucosa import MucosaExtractorAdapter, MucosaAwareCandidatePoolBuilder
from adenoma_agent.agentflow.stages.stage3_retrieval.sampling import MucosaSpatialSampler
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.validation import ReviewerJsonSchemaValidator
from adenoma_agent.agentflow.contracts.state import AgentState, BeliefUpdate, ContradictionState, DiscriminatorState, HypothesisState, TerminationState
from adenoma_agent.agentflow.storage.state import AgentTraceStore, StateStore
from adenoma_agent.agentflow.stages.stage1_hypothesis.service import HypothesisGenerationStage
from adenoma_agent.agentflow.stages.stage2_planning.service import DifferentialPlanningStage
from adenoma_agent.agentflow.stages.stage3_retrieval.service import PatchRetrievalStage
from adenoma_agent.agentflow.stages.stage4_description.service import MorphologyDescriptionStage
from adenoma_agent.agentflow.stages.stage5_evidence.service import EvidenceUpdateStage
from adenoma_agent.agentflow.contracts.stages import ObservationTask, PreparedROI, RetrievalBatch, DescriptionBatch, EvidenceUpdateResult, HypothesisGenerationResult

__all__ = [
    "HypothesisGenerationStage", "DifferentialPlanningStage", "PatchRetrievalStage",
    "MorphologyDescriptionStage", "EvidenceUpdateStage", "HypothesisGenerationResult",
    "ObservationTask", "PreparedROI", "RetrievalBatch", "DescriptionBatch", "EvidenceUpdateResult",
    "AgentFlowOrchestratorV2",
    "AgentFlowV2Orchestrator",
    "AgentFlowV2Result",
    "AgentState",
    "AgentTraceStore",
    "BeliefUpdate",
    "ChiefDecision",
    "ConflictObject",
    "ContradictionState",
    "DSMILAdapterResult",
    "DSMILHypothesisAdapter",
    "DSMILHypothesisSeed",
    "DSMILPluginError",
    "DSMILValidationError",
    "DiscriminatorState",
    "MandatoryAssessmentTask",
    "SubtypeDysplasiaInterpretation",
    "DysplasiaAssessmentStore",
    "DysplasiaLabelProjection",
    "EvidenceEffect",
    "EvidenceEngine",
    "EvidenceLedger",
    "VILLOUS_TUBULAR_THRESHOLD",
    "compositional_ratio_to_evidence",
    "EvidenceRecord",
    "EvidenceRelation",
    "ExistingImageROICropper",
    "FeatureRule",
    "FeatureProfile",
    "HttpReviewerBackend",
    "PathoReasonerR1ReviewerBackend",
    "HypothesisState",
    "HypothesisInitializer",
    "HypothesisGenerator",
    "HypothesisInitializationResult",
    "HypothesisInitializationError",
    "KnowledgeBase",
    "LedgerSnapshot",
    "ManifestROICandidateBuilder",
    "MorphologyTaskCompiler",
    "RetrievalStrategyCompiler",
    "RetrievalPlanCompiler",
    "RetrievalCompiler",
    "UnsupportedAssessmentProtocol",
    "compile_assessment",
    "RetrievalScheduler",
    "RetrievalToolRegistry",
    "RetrievalToolSpec",
    "ConchZeroShotAllPatchClient",
    "ConchCompositionalRatioResult",
    "aggregate_compositional_ratio",
    "build_conch_patch_rows",
    "AssessmentDescriptionDispatcher",
    "UnsupportedAssessmentRoute",
    "MucosaExtractorAdapter",
    "MucosaAwareCandidatePoolBuilder",
    "MucosaSpatialSampler",
    "MucosaEvidenceBridge",
    "PlanDecision",
    "PlanningAgent",
    "LegacyPlanningAgent",
    "Stage2PlanningResult",
    "ClueAssessmentSpec",
    "ClueAssessmentTask",
    "ClueAssessmentPlanner",
    "build_planning_input",
    "ReviewerJsonSchemaValidator",
    "ReviewerObservation",
    "ReviewerRegistry",
    "ROICandidate",
    "RuleBasedChiefAgent",
    "ScriptedReviewerBackend",
    "StateStore",
    "SpecimenInput",
    "TerminationState",
    "VirtualROICropper",
    "WSIROICropperV2",
    "bbox_iou",
    "direct_11class_probabilities",
    "default_knowledge_base",
    "deterministic_top3",
    "softmax_uncalibrated",
    "validate_uni_feature_cache",
]
