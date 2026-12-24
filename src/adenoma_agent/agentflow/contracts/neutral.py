"""Versioned, separate contracts for joint neutral observation and text assessment."""
from dataclasses import dataclass
from typing import Mapping
from .domain import DictMixin

MODE = 'neutral_patch_group_chief_v1'
GROUP_VERSION = 'patch_group_v1'
DESCRIPTION_VERSION = 'neutral_description_v1'
ASSESSMENT_VERSION = 'chief_target_assessment_v1'
POLICY = 'neutral_group_source_identity_v1'
GROUP_POLICY = 'conch_top5_single_scale_v2'


@dataclass(frozen=True)
class PatchGroup(DictMixin):
    payload: Mapping

    def to_dict(self):
        return dict(self.payload)


@dataclass(frozen=True)
class NeutralDescription(DictMixin):
    payload: Mapping

    def to_dict(self):
        return dict(self.payload)


@dataclass(frozen=True)
class ChiefTargetAssessment(DictMixin):
    payload: Mapping

    def to_dict(self):
        return dict(self.payload)
