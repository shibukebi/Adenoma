"""Clue-level assessment protocols for Stage 2 planning.

Assessment specifications are an additive contract.  They reference an
existing morphology clue by ``clue_id`` and never rewrite the clue itself.
"""
import re
from dataclasses import InitVar, dataclass, field, replace
from typing import Any, Mapping, Optional, Sequence, Tuple

from adenoma_agent.agentflow.contracts.domain import DictMixin


ASSESSMENT_TYPES = ("FOCAL_PRESENCE", "COMPOSITIONAL_RATIO")
FOCAL_AGGREGATION = "any_adequate_positive"
RATIO_AGGREGATION = "representative_region_ratio"


@dataclass(frozen=True)
class ClueAssessmentTask(DictMixin):
    """A shared evidence-acquisition question over one or more clues."""

    task_id: str
    clue_ids: Tuple[str, ...]
    assessment_type: str
    assessment_question: str
    aggregation_policy: str
    minimum_regions: int
    representative_sampling: bool
    target_components: Tuple[str, ...]
    relationship: str = "independent"
    rationale: str = ""

    def __post_init__(self):
        if not str(self.task_id or "").strip() or not self.clue_ids:
            raise ValueError("ClueAssessmentTask requires task_id and clue_ids")
        if self.assessment_type not in ASSESSMENT_TYPES:
            raise ValueError("Unsupported clue assessment task type")
        if self.relationship not in ("independent", "complementary", "duplicate"):
            raise ValueError("Unsupported clue assessment relationship")
        object.__setattr__(self, "task_id", str(self.task_id).strip())
        object.__setattr__(self, "clue_ids", tuple(str(item).strip() for item in self.clue_ids))
        object.__setattr__(self, "target_components", tuple(str(item).strip() for item in self.target_components))
        object.__setattr__(self, "minimum_regions", int(self.minimum_regions))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]):
        return cls(**dict(payload))


@dataclass(frozen=True)
class ClueAssessmentSpec(DictMixin):
    """How a single Stage 2 clue must be observed and aggregated."""

    clue_id: str
    assessment_type: str
    assessment_question: str
    aggregation_policy: str
    minimum_regions: int
    representative_sampling: bool
    target_components: Tuple[str, ...] = field(default_factory=tuple)
    ratio_definition: Optional[str] = None
    assessment_task_id: Optional[str] = None
    clue_relationship: str = "independent"

    protocol_id: Optional[str] = None
    scope: Optional[Mapping[str, Any]] = None

    absence_significance: Optional[str] = None

    validation_mode: InitVar[str] = 'strict'

    def __post_init__(self,validation_mode):
        clue_id = str(self.clue_id or "").strip()
        question = str(self.assessment_question or "").strip()
        if not clue_id or not question:
            raise ValueError("ClueAssessmentSpec requires clue_id and assessment_question")
        if self.assessment_type not in ASSESSMENT_TYPES:
            raise ValueError("Unsupported clue assessment type: {0}".format(self.assessment_type))
        components = tuple(str(value).strip() for value in self.target_components)
        if not components or any(not value for value in components):
            raise ValueError("ClueAssessmentSpec.target_components must be nonempty")
        minimum_regions = int(self.minimum_regions)
        if minimum_regions < 1:
            raise ValueError("ClueAssessmentSpec.minimum_regions must be positive")
        if validation_mode=="research":
            pass
        elif self.assessment_type == "FOCAL_PRESENCE":
            if self.aggregation_policy != FOCAL_AGGREGATION:
                raise ValueError("FOCAL_PRESENCE requires any_adequate_positive aggregation")
            if self.representative_sampling:
                raise ValueError("FOCAL_PRESENCE does not use representative ratio sampling")
            if len(components) < 1:
                raise ValueError("FOCAL_PRESENCE requires at least one target component")
            if self.ratio_definition not in (None, ""):
                raise ValueError("FOCAL_PRESENCE cannot define a ratio")
        else:
            if self.aggregation_policy != RATIO_AGGREGATION:
                raise ValueError("COMPOSITIONAL_RATIO requires representative_region_ratio aggregation")
            if minimum_regions < 2 or not self.representative_sampling:
                raise ValueError("COMPOSITIONAL_RATIO requires representative multi-region sampling")
            if len(components) < 2:
                raise ValueError("COMPOSITIONAL_RATIO requires at least two target components")
            ratio_definition = str(self.ratio_definition or "").strip()
            if not ratio_definition:
                raise ValueError("COMPOSITIONAL_RATIO requires ratio_definition")
            object.__setattr__(self, "ratio_definition", ratio_definition)
        object.__setattr__(self, "clue_id", clue_id)
        object.__setattr__(self, "assessment_question", question)
        object.__setattr__(self, "minimum_regions", minimum_regions)
        object.__setattr__(self, "target_components", components)
        object.__setattr__(self, "representative_sampling", bool(self.representative_sampling))
        if self.assessment_task_id is not None:
            object.__setattr__(self, "assessment_task_id", str(self.assessment_task_id).strip())
        if self.clue_relationship not in ("independent", "complementary", "duplicate"):
            raise ValueError("Unsupported clue relationship")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any],validation_mode='strict'):
        data=dict(payload)
        if validation_mode=='research':
            data={k:v for k,v in data.items() if k in cls.__dataclass_fields__}
            if not data.get('assessment_question'):data['assessment_question']='Observe requested morphology'
            data.setdefault('assessment_type','FOCAL_PRESENCE')
            data.setdefault('aggregation_policy',FOCAL_AGGREGATION)
            data['minimum_regions']=data.get('minimum_regions') or 1;data.setdefault('representative_sampling',False)
            if data.get('clue_relationship') not in (None,'independent','complementary','duplicate'):data['clue_relationship']='independent'
            data['target_components']=data.get('target_components') or ('clue:'+str(data.get('clue_id')),)
            if isinstance(data['target_components'],str):data['target_components']=(data['target_components'],)
            if data.get('scope') is not None and not isinstance(data['scope'],Mapping):data['scope']=None
        return cls(**dict(data,validation_mode=validation_mode))


class ClueAssessmentPlanner(object):
    """Read-only Stage 2 assessment planner/normalizer.

    The LLM proposes the specs in the additive ``clue_assessment_specs``
    section.  This class validates their references and converts them to the
    typed contract without altering ``morphology_clues``.
    """

    def __init__(self,validation_mode='strict'):self.validation_mode=validation_mode

    def plan(self, parsed_plan: Mapping[str, Any], infer_missing: bool = True) -> Tuple[ClueAssessmentSpec, ...]:
        _tasks, specs = self.plan_with_tasks(parsed_plan, infer_missing=infer_missing)
        return specs

    def plan_with_tasks(self, parsed_plan: Mapping[str, Any], infer_missing: bool = True):
        clues = tuple(parsed_plan.get("morphology_clues") or ())
        clue_ids = {str(row.get("clue_id")) for row in clues if isinstance(row, Mapping)}
        specs = parsed_plan.get("clue_assessment_specs")
        by_clue = {str(c.get('clue_id')): c for c in clues if isinstance(c, Mapping)}
        def routed_payload(item):
            data = dict(item)
            scope = by_clue.get(str(data.get('clue_id')), {}).get('evaluation_scope')
            if scope == 'global':
                data.update(assessment_type='COMPOSITIONAL_RATIO', aggregation_policy=RATIO_AGGREGATION,
                    minimum_regions=max(2,int(data.get('minimum_regions') or 2)), representative_sampling=True,
                    absence_significance='defining')
            elif scope == 'partial':
                data.update(assessment_type='FOCAL_PRESENCE', aggregation_policy=FOCAL_AGGREGATION,
                    representative_sampling=False, ratio_definition=None)
            return data

        if specs in (None, ()):
            if not infer_missing:
                return tuple(), tuple()
            raw_specs = tuple(self._infer(clue) for clue in clues)
        else:
            if not isinstance(specs, Sequence) or isinstance(specs, (str, bytes)):
                raise ValueError("clue_assessment_specs must be an array")
            if self.validation_mode=='research':
                supplied={str(item.get('clue_id')):item for item in specs if isinstance(item,Mapping)}
                raw=[]
                for clue in clues:
                    item=supplied.get(str(clue.get('clue_id')))
                    try:raw.append(ClueAssessmentSpec.from_dict(routed_payload(item),validation_mode='research') if item else self._infer(clue))
                    except (ValueError,TypeError):
                        fallback=self._infer(clue)
                        raw.append(replace(fallback,scope=dict(fallback.scope or {},validation_warnings=[dict(code='auxiliary_spec_defaulted',original=item)])))
                raw_specs=tuple(raw)
            else:raw_specs = tuple(ClueAssessmentSpec.from_dict(routed_payload(item)) for item in specs)
        by_clue = {str(c.get('clue_id')): c for c in clues if isinstance(c, Mapping)}
        routed = []
        for spec in raw_specs:
            scope = by_clue.get(spec.clue_id, {}).get('evaluation_scope')
            if scope == 'global' and spec.assessment_type != 'COMPOSITIONAL_RATIO':
                spec = replace(spec, assessment_type='COMPOSITIONAL_RATIO', aggregation_policy=RATIO_AGGREGATION,
                    minimum_regions=max(2,spec.minimum_regions), representative_sampling=True, absence_significance='defining',
                    validation_mode=self.validation_mode)
            elif scope == 'partial' and spec.assessment_type != 'FOCAL_PRESENCE':
                spec = replace(spec, assessment_type='FOCAL_PRESENCE', aggregation_policy=FOCAL_AGGREGATION,
                    representative_sampling=False, ratio_definition=None, validation_mode=self.validation_mode)
            routed.append(spec)
        typed = tuple(routed)
        seen = set()
        for spec in typed:
            if spec.clue_id not in clue_ids:
                raise ValueError("Clue assessment references unknown clue_id: {0}".format(spec.clue_id))
            if spec.clue_id in seen:
                raise ValueError("Duplicate clue assessment spec for clue_id: {0}".format(spec.clue_id))
            seen.add(spec.clue_id)
        return self._group(typed)

    @staticmethod
    def _group(specs):
        """Group complementary/duplicate clues into shared assessment tasks."""
        groups = []
        for spec in specs:
            match = None
            for group in groups:
                if spec.scope != group[0].scope:
                    continue
                if spec.assessment_type != group[0].assessment_type:
                    continue
                group_components = set(component for item in group for component in item.target_components)
                spec_components = set(spec.target_components)
                dysplasia_words = ("dysplasia", "hyperchromasia", "stratification", "polarity", "reactive", "regenerative", "mitotic")
                if (any(any(word in component.casefold() for word in dysplasia_words) for component in group_components)
                        and any(any(word in component.casefold() for word in dysplasia_words) for component in spec_components)):
                    match = group
                    break
                shared_composition = (
                    bool(group_components & {"villous_architecture", "tubular_architecture"})
                    and bool(spec_components & {"villous_architecture", "tubular_architecture"})
                    and {"villous_architecture", "tubular_architecture"}.issubset(group_components | spec_components)
                )
                if shared_composition and spec.assessment_type == "COMPOSITIONAL_RATIO":
                    match = group
                    break
                if spec.assessment_type != group[0].assessment_type:
                    continue
                if spec.assessment_type == "COMPOSITIONAL_RATIO":
                    # Villous/tubular and similar component pairs are one
                    # composition question, even when the LLM emitted both
                    # "villous proportion" and "tubular predominance" clues.
                    if set(spec.target_components).intersection(group[0].target_components):
                        match = group
                        break
                elif set(spec.target_components).intersection(group[0].target_components):
                    match = group
                    break
            if match is None:
                groups.append([spec])
            else:
                match.append(spec)
        tasks = []
        updated = []
        for group in groups:
            clue_ids = tuple(item.clue_id for item in group)
            task_id = "ASSESS_" + "_".join(clue_ids)
            raw_components = set(component for item in group for component in item.target_components)
            assessment_type = group[0].assessment_type
            components = tuple(dict.fromkeys(component for item in group for component in item.target_components))
            relationship = "independent" if len(group) == 1 else (
                "complementary" if assessment_type == "COMPOSITIONAL_RATIO" else "duplicate"
            )
            question = group[0].assessment_question
            if len(group) > 1 and assessment_type == "COMPOSITIONAL_RATIO":
                question = "What is the relative composition of {0} across representative regions?".format(
                    " versus ".join(components)
                )
            task = ClueAssessmentTask(
                task_id=task_id,
                clue_ids=clue_ids,
                assessment_type=assessment_type,
                assessment_question=question,
                aggregation_policy=(RATIO_AGGREGATION if assessment_type == "COMPOSITIONAL_RATIO" else group[0].aggregation_policy),
                minimum_regions=(max(3, max(item.minimum_regions for item in group)) if assessment_type == "COMPOSITIONAL_RATIO" else max(item.minimum_regions for item in group)),
                representative_sampling=(True if assessment_type == "COMPOSITIONAL_RATIO" else any(item.representative_sampling for item in group)),
                target_components=components,
                relationship=relationship,
                rationale="Grouped {0} clue(s) because they share one evidence-acquisition question.".format(len(group)),
            )
            tasks.append(task)
            for item in group:
                ratio_definition = item.ratio_definition
                if assessment_type == "COMPOSITIONAL_RATIO" and len(group) > 1:
                    ratio_definition = ' '.join(dict.fromkeys(row.ratio_definition for row in group if row.ratio_definition))
                updated.append(ClueAssessmentSpec(
                    clue_id=item.clue_id,
                    assessment_type=assessment_type,
                    assessment_question=question,
                    aggregation_policy=task.aggregation_policy,
                    minimum_regions=task.minimum_regions,
                    representative_sampling=task.representative_sampling,
                    target_components=components,
                    ratio_definition=ratio_definition,
                    assessment_task_id=task_id,
                    clue_relationship=relationship, scope=item.scope, absence_significance=item.absence_significance,
                ))
        return tuple(tasks), tuple(updated)

    @staticmethod
    def _infer(clue: Mapping[str, Any]) -> ClueAssessmentSpec:
        clue_id = str(clue.get("clue_id") or "")
        text = " ".join(str(clue.get(key) or "") for key in ("feature_name", "morphological_definition", "retrieval_description")).casefold()
        compositional = bool(re.search(r"\b(?:ratios?|proportions?|composition|fractions?|percentages?)\b|组成|比例", text))
        if compositional:
            components = []
            if "villous" in text:
                components.append("villous_architecture")
            if "tubular" in text:
                components.append("tubular_architecture")
            if len(components) < 2:
                if "villous_architecture" in components:
                    components.append("tubular_architecture")
                elif "tubular_architecture" in components:
                    components.append("villous_architecture")
                else:
                    components = ["target_architecture", "alternative_architecture"]
            return ClueAssessmentSpec(
                clue_id=clue_id,
                assessment_type="COMPOSITIONAL_RATIO",
                assessment_question="How is this architectural component distributed relative to the competing component across representative regions?",
                aggregation_policy=RATIO_AGGREGATION,
                minimum_regions=3,
                representative_sampling=True,
                target_components=tuple(components),
                ratio_definition="Estimate the relative proportion of each target component across non-overlapping representative regions using the same architectural unit.",
            )
        component = "basal_crypt_dilation" if "basal" in text and "dilat" in text else (
            "ectopic_crypt_formation" if "ectopic" in text else str(clue.get("feature_name") or "target_morphology")
        )
        return ClueAssessmentSpec(
            clue_id=clue_id,
            assessment_type="FOCAL_PRESENCE",
            assessment_question="Is the specified focal morphology clearly present in an adequately evaluable local region?",
            aggregation_policy=FOCAL_AGGREGATION,
            minimum_regions=1,
            representative_sampling=False,
            target_components=(component,),
            ratio_definition=None,
        )


__all__ = (
    "ASSESSMENT_TYPES", "FOCAL_AGGREGATION", "RATIO_AGGREGATION",
    "ClueAssessmentTask", "ClueAssessmentSpec", "ClueAssessmentPlanner",
)
