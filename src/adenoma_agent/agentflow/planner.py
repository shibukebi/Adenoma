"""Compatibility re-exports; implementation lives in stage/runtime packages."""
from importlib import import_module
_TARGET = 'stages.stage2_planning.service'
_OVERRIDES = {'EvidenceReducer': 'stages.stage5_evidence.reducer', 'dysplasia_state_from_view': 'stages.stage5_evidence.reducer', 'StopPolicy': 'termination', 'BehavioralStopPolicy': 'termination', 'LegacyPlanningAgent': 'legacy.planner', 'QUESTION_FEATURE_BUNDLES': 'legacy.planner', 'HypothesisEngine': 'legacy.planner', 'DiscriminativeQuestionGenerator': 'legacy.planner', 'ActionBinder': 'legacy.planner', 'DEFAULT_FEATURE_STRENGTHS': 'legacy.planner'}

# Python 3.6 does not implement module-level ``__getattr__`` (PEP 562).
# Keep the compatibility surface importable on the project's supported runtime.
_planning = import_module('adenoma_agent.agentflow.' + _TARGET)
PlanningAgent = _planning.PlanningAgent
Stage2PlanningResult = _planning.Stage2PlanningResult
build_planning_input = _planning.build_planning_input
validate_morphology_plan = import_module('adenoma_agent.agentflow.stages.stage2_planning.validation').validate_morphology_plan
validate_planning_input = import_module('adenoma_agent.agentflow.stages.stage2_planning.context').validate_planning_input
_legacy = import_module('adenoma_agent.agentflow.legacy.planner')
LegacyPlanningAgent = _legacy.LegacyPlanningAgent
QUESTION_FEATURE_BUNDLES = _legacy.QUESTION_FEATURE_BUNDLES
EvidenceReducer = import_module('adenoma_agent.agentflow.stages.stage5_evidence.reducer').EvidenceReducer
HypothesisEngine = _legacy.HypothesisEngine
DiscriminativeQuestionGenerator = _legacy.DiscriminativeQuestionGenerator
ActionBinder = _legacy.ActionBinder
DEFAULT_FEATURE_STRENGTHS = _legacy.DEFAULT_FEATURE_STRENGTHS
StopPolicy = import_module('adenoma_agent.agentflow.termination').StopPolicy
BehavioralStopPolicy = import_module('adenoma_agent.agentflow.termination').BehavioralStopPolicy
dysplasia_state_from_view = import_module('adenoma_agent.agentflow.stages.stage5_evidence.reducer').dysplasia_state_from_view

def __getattr__(name):
    return getattr(import_module("adenoma_agent.agentflow." + _OVERRIDES.get(name, _TARGET)), name)
