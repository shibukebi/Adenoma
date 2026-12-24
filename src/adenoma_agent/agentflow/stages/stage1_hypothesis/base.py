"""Common Stage 1 generator interface."""
from abc import ABCMeta, abstractmethod

from adenoma_agent.agentflow.contracts.domain import SpecimenInput
from adenoma_agent.agentflow.contracts.stages import HypothesisGenerationResult


class HypothesisGenerator(metaclass=ABCMeta):
    """Generate an initial hypothesis result from a specimen reference."""

    @abstractmethod
    def generate(self, specimen):
        if not isinstance(specimen, SpecimenInput):
            raise TypeError("HypothesisGenerator.generate expects SpecimenInput")
        raise NotImplementedError


__all__ = ("HypothesisGenerator",)
