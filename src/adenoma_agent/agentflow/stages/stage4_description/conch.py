"""Compatibility module alias for the Stage 4 CONCH all-patch path."""
import sys
from importlib import import_module
sys.modules[__name__] = import_module("adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.conch")
