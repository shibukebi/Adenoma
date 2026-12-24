"""Compatibility module alias; no duplicated implementation."""
import sys
from importlib import import_module
sys.modules[__name__] = import_module("adenoma_agent.agentflow.stages.stage4_description.validation")
