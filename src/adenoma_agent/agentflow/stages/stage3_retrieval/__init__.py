"""stages stage3_retrieval implementation package."""
from .service import PatchRetrievalStage, MorphologyGuidedRetrievalStage, Stage3RetrievalService
from .candidates import ManifestROICandidateBuilder
from .cropper import ROIPreparer
from .requests import EvidenceRequestAdapter
from .compiler import (
    MorphologyTaskCompiler, RetrievalStrategyCompiler, RetrievalPlanCompiler, RetrievalCompiler, RawRetrievalCompletion,
    UnavailableRetrievalCompilerBackend, UnsupportedAssessmentProtocol, compile_assessment,
)
from .routing import UnsupportedAssessmentProtocol, compile_assessment
from .validation import RetrievalPlanValidator
from .scheduler import RetrievalScheduler
from .tools import RetrievalToolRegistry, RetrievalToolSpec, default_retrieval_tool_registry
from .conch import ConchPatchPrediction, ConchCompositionalRatioResult, ConchZeroShotAllPatchClient, aggregate_compositional_ratio, build_conch_patch_rows
from .assessment_planner import ClueAssessmentTask, ClueAssessmentSpec, ClueAssessmentPlanner
from .task_intent import (
    SUBTYPE_DIFFERENTIATION, DYSPLASIA_ASSESSMENT, SHARED_MORPHOLOGY,
    TASK_INTENTS, TaskIntentDecision, TaskIntentClassifier,
)
from .transport import HttpRetrievalCompilerBackend
from .mucosa import (
    MucosaArtifactError, MucosaExtractionResult, MucosaExtractorAdapter,
    MucosaCandidatePool, MucosaAwareCandidatePoolBuilder, ROIQualityReport, BasicROIQCPolicy,
)
from .sampling import RetrievalCandidates, MucosaSpatialSampler
