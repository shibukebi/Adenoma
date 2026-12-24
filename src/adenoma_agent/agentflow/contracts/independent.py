"""Independent, source-bound patch observation pipeline contracts."""
from dataclasses import dataclass
from typing import Mapping

MODE='independent_patch_classified_chief_v1'
SCALAR_POLICY='single_value_magnification_v2'
SET_VERSION='independent_patch_set_v1'
DESCRIPTION_VERSION='independent_patch_description_v1'
BUNDLE_VERSION='independent_patch_descriptions_v1'
CLASSIFICATION_VERSION='patch_text_classification_v1'
ASSESSMENT_VERSION='independent_chief_target_relations_v2'
VALIDATION_POLICY='independent_fragment_source_v1'
CLASSIFICATION_POLICY='complete_partition_unique_quote_v2'
CONSUMPTION_POLICY='localized_three_relation_consumption_v4'
CATEGORIES=('morphology_observation','quality_or_limitation','diagnostic_interpretation','recommendation','unverifiable_or_ambiguous','unclassified','other')


@dataclass(frozen=True)
class IndependentPatchDescriptions:
    payload: Mapping
    def to_dict(self):return dict(self.payload)


@dataclass(frozen=True)
class ClassifiedPatchDescription:
    payload: Mapping
    def to_dict(self):return dict(self.payload)


def scalar_magnification(value):
    if type(value) not in (int,float) or value not in (2.5,5,10,20):
        raise ValueError('magnification must be one numeric value: 2.5, 5, 10 or 20; arrays are not allowed')
    return float(value)


def primary_magnification(requirements):
    """Explicit scalar or legacy singleton contract; never coerce multiple choices."""
    if 'magnification' in requirements:
        if 'recommended_magnification' in requirements:raise ValueError('Ambiguous magnification contracts')
        return scalar_magnification(requirements['magnification'])
    from .magnification import single_primary_magnification
    return single_primary_magnification(requirements.get('recommended_magnification'))
