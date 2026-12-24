"""Public domain contracts; stage/task/state types have canonical submodules."""
from .domain import *

# Keep the package-level contract surface working on Python 3.6, where
# module-level ``__getattr__`` is unavailable.  These are imports only; the
# canonical definitions remain in their stage-specific modules.
from .tasks import MandatoryAssessmentTask, SubtypeDysplasiaInterpretation, SCREENING_FEATURES, REQUIREMENTS, payload_hash
from .pipeline import PIPELINE_MORPHOLOGY, PIPELINE_DYSPLASIA, PIPELINE_IDS, pipeline_id_for
from .stages import (
    ObservationTask, RetrievalBatch, DescriptionResult, DescriptionBatch,
    EvidenceUpdateResult, HypothesisGenerationResult, HypothesisInitializationResult,
    Stage2PlanningResult, AgentFlowV2Result, PlanningContext,
    MorphologyEvidenceRequest, RetrievalOperation, RetrievalPlan,
    RetrievalCompilationResult, RetrievalOperationResult, RetrievalExecutionBatch,
)
from .state import (
    AgentState, HypothesisState, DiscriminatorState, ContradictionState,
    BeliefUpdate, TerminationState,
)

def __getattr__(name):
    from importlib import import_module
    for module in ("tasks", "stages", "state"):
        target = import_module(__name__ + "." + module)
        if hasattr(target, name):
            return getattr(target, name)
    raise AttributeError(name)

from .decision import EvidenceQueueSnapshot
