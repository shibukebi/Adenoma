"""Compatibility re-exports; implementation lives in stage/runtime packages."""
from importlib import import_module
_TARGET = 'contracts.tasks'
_OVERRIDES = {'MandatoryAssessmentTask': 'contracts.tasks', 'SubtypeDysplasiaInterpretation': 'contracts.tasks', 'payload_hash': 'contracts.tasks', 'SCREENING_FEATURES': 'contracts.tasks', 'REQUIREMENTS': 'contracts.tasks', 'DysplasiaAssessmentStore': 'storage.assessments', 'DysplasiaLabelProjection': 'chief', 'run_mandatory_screening': 'runtime.tasks', 'validate_task_registry': 'runtime.tasks', 'TASK_POLICY': 'runtime.tasks', 'interpret_task': 'stages.stage5_evidence.dysplasia_interpreter', 'reviewer_observation_to_evidence': 'stages.stage5_evidence.engine'}

_tasks = import_module('adenoma_agent.agentflow.contracts.tasks')
MandatoryAssessmentTask = _tasks.MandatoryAssessmentTask
SubtypeDysplasiaInterpretation = _tasks.SubtypeDysplasiaInterpretation
DysplasiaAssessmentStore = import_module('adenoma_agent.agentflow.storage.assessments').DysplasiaAssessmentStore
SCREENING_FEATURES = _tasks.SCREENING_FEATURES
validate_task_registry = import_module('adenoma_agent.agentflow.runtime.tasks').validate_task_registry
DysplasiaLabelProjection = import_module('adenoma_agent.agentflow.chief').DysplasiaLabelProjection
run_mandatory_screening = import_module('adenoma_agent.agentflow.runtime.tasks').run_mandatory_screening
TASK_POLICY = import_module('adenoma_agent.agentflow.runtime.tasks').TASK_POLICY
interpret_task = import_module('adenoma_agent.agentflow.stages.stage5_evidence.dysplasia_interpreter').interpret_task
reviewer_observation_to_evidence = import_module('adenoma_agent.agentflow.stages.stage5_evidence.engine').reviewer_observation_to_evidence
payload_hash = _tasks.payload_hash
REQUIREMENTS = _tasks.REQUIREMENTS

def __getattr__(name):
    return getattr(import_module("adenoma_agent.agentflow." + _OVERRIDES.get(name, _TARGET)), name)
