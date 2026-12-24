"""Compatibility module alias for Stage 4 Reviewer schema validation."""
import sys
from importlib import import_module
sys.modules[__name__] = import_module("adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.validation")
