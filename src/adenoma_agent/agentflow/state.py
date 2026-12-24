"""Compatibility re-exports; implementation lives in stage/runtime packages."""
from importlib import import_module
_TARGET = 'contracts.state'
_OVERRIDES = {'StateStore': 'storage.state', 'AgentTraceStore': 'storage.state'}

_state = import_module('adenoma_agent.agentflow.contracts.state')
for _name in ('HypothesisState', 'DiscriminatorState', 'ContradictionState', 'BeliefUpdate', 'TerminationState', 'AgentState'):
    globals()[_name] = getattr(_state, _name)
_storage = import_module('adenoma_agent.agentflow.storage.state')
StateStore = _storage.StateStore
AgentTraceStore = _storage.AgentTraceStore

def __getattr__(name):
    return getattr(import_module("adenoma_agent.agentflow." + _OVERRIDES.get(name, _TARGET)), name)
