"""Reserved Stage 1 VLM implementation boundary.

The interface is intentionally present before a pathology VLM backend is
selected.  No fallback generation is performed here.
"""
from .base import HypothesisGenerator
from adenoma_agent.agentflow.contracts.domain import SpecimenInput


class PathologyVLMHypothesisGenerator(HypothesisGenerator):
    def generate(self, specimen):
        if not isinstance(specimen, SpecimenInput):
            raise TypeError("PathologyVLMHypothesisGenerator.generate expects SpecimenInput")
        raise NotImplementedError("Pathology VLM hypothesis generation is not configured")


__all__ = ("PathologyVLMHypothesisGenerator",)
