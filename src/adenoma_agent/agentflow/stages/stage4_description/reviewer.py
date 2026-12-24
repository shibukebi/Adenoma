"""Compatibility module alias for the Stage 4 focal ROI Reviewer path."""
import sys
from importlib import import_module
sys.modules[__name__] = import_module("adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.reviewer")
