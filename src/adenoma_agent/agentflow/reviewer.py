"""Compatibility re-exports; implementation lives in stage/runtime packages."""
from importlib import import_module
_TARGET = 'stages.stage4_description.reviewer'
_OVERRIDES = {'reviewer_observation_to_evidence': 'stages.stage5_evidence.engine', 'invocation_failure_evidence': 'stages.stage5_evidence.engine'}

_reviewer = import_module('adenoma_agent.agentflow.' + _TARGET)
ScriptedReviewerBackend = _reviewer.ScriptedReviewerBackend
HttpReviewerBackend = _reviewer.HttpReviewerBackend
ReviewerRegistry = _reviewer.ReviewerRegistry
ModelUnavailableError = _reviewer.ModelUnavailableError
ReviewerContractError = _reviewer.ReviewerContractError
UnavailableReviewerBackend = _reviewer.UnavailableReviewerBackend
build_reviewer_request = _reviewer.build_reviewer_request
default_reviewer_registry = _reviewer.default_reviewer_registry
PathoReasonerR1ReviewerBackend = _reviewer.PathoReasonerR1ReviewerBackend

def __getattr__(name):
    return getattr(import_module("adenoma_agent.agentflow." + _OVERRIDES.get(name, _TARGET)), name)
