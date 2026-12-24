"""Compatibility import for the standalone Stage 5 dysplasia interpreter."""
from .dysplasia_interpreter import interpret_task
from adenoma_agent.agentflow.contracts.tasks import REQUIREMENTS, SCREENING_FEATURES, SubtypeDysplasiaInterpretation

__all__ = ("interpret_task", "REQUIREMENTS", "SCREENING_FEATURES", "SubtypeDysplasiaInterpretation")
