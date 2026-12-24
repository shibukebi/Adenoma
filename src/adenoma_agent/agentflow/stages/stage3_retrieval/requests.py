from adenoma_agent.agentflow.contracts.independent import MODE as INDEPENDENT_MODE, primary_magnification
"""Adapt Stage 2 and mandatory work into immutable Stage 3 requests."""
from copy import deepcopy
from adenoma_agent.agentflow.contracts.magnification import single_primary_magnification

from adenoma_agent.agentflow.contracts.stages import MorphologyEvidenceRequest
from adenoma_agent.agentflow.contracts.evidence_groups import SUBTYPE_EVIDENCE, DYSPLASIA_EVIDENCE
from .assessment_planner import ClueAssessmentPlanner


class EvidenceRequestAdapter(object):
    """Create retrieval requests without changing source plans or task state."""

    def from_stage2(self, result):
        if result.status != "ready_for_retrieval" or not result.parsed_plan:
            return tuple()
        clues = result.parsed_plan.get("morphology_clues", ())
        planner_tasks, planner_specs = ClueAssessmentPlanner().plan_with_tasks(result.parsed_plan, infer_missing=True)
        assessment_specs = {
            str(row.get("clue_id")): row
            for row in ([spec.to_dict() for spec in planner_specs] or getattr(result, "clue_assessment_specs", ()) or result.parsed_plan.get("clue_assessment_specs") or ())
            if isinstance(row, dict) and row.get("clue_id")
        }
        from adenoma_agent.architecture_baselines.hierarchical import is_compatible_ratio_components, HIERARCHICAL_VERSION
        for row in assessment_specs.values():
            if row.get('assessment_type') == 'COMPOSITIONAL_RATIO':
                if is_compatible_ratio_components(row.get('target_components', ())):
                    row['protocol_id'] = HIERARCHICAL_VERSION
        assessment_tasks = {
            str(row.get("task_id")): row
            for row in ([task.to_dict() for task in planner_tasks] or getattr(result, "clue_assessment_tasks", ()) or ())
            if isinstance(row, dict) and row.get("task_id")
        }
        mapping = getattr(result, "hypothesis_mapping", {}) or {}

        def stable_ids(values):
            return tuple(
                mapping.get(value, {}).get("stable_hypothesis_id", value)
                if isinstance(mapping.get(value, {}), dict) else value
                for value in values
            )

        output = []
        for index, clue in enumerate(clues):
            primary_magnification(clue.get('observation_requirements') or {})
            output.append(MorphologyEvidenceRequest(
                request_id="REQ_STAGE3_{0}_{1}".format(result.invocation_id, clue["clue_id"]),
                case_id=result.case_id,
                origin="stage2_clue",
                objective=str(clue["morphological_definition"]),
                source_pointer="/morphology_clues/{0}".format(index),
                clue_id=str(clue["clue_id"]),
                feature_name=str(clue["feature_name"]),
                retrieval_description=str(clue["retrieval_description"]),
                supports_if_present=stable_ids(clue.get("supports_if_present", ())),
                opposes_if_present=stable_ids(clue.get("opposes_if_present", ())),
                observation_requirements=deepcopy(clue.get("observation_requirements", {})),
                assessment_spec=deepcopy(assessment_specs.get(str(clue["clue_id"]))),
                priority=clue.get("priority"),
                metadata={
                    "evaluation_scope": clue.get("evaluation_scope"),
                    "absence_significance": clue.get("absence_significance"),
                    "scope_rationale": clue.get("scope_rationale"),
                    "visual_options": deepcopy(clue.get("visual_options")),
                    "evidence_group": SUBTYPE_EVIDENCE,
                    "pipeline_id": "MORPHOLOGY",
                    "assessment_id": (
                        assessment_specs.get(str(clue["clue_id"]), {}).get("assessment_task_id")
                        if isinstance(assessment_specs.get(str(clue["clue_id"])), dict) else None
                    ),
                    "planning_invocation_id": result.invocation_id,
                    "assessment_task": next(
                        (task for task in assessment_tasks.values() if str(clue["clue_id"]) in task.get("clue_ids", [])),
                        None,
                    ),
                    "assessment_type": (
                        assessment_specs.get(str(clue["clue_id"]), {}).get("assessment_type")
                        if isinstance(assessment_specs.get(str(clue["clue_id"])), dict) else None
                    ),
                    "retrieval_strategy": (
                        "conch_zero_shot_all_patches"
                        if isinstance(assessment_specs.get(str(clue["clue_id"])), dict)
                        and assessment_specs.get(str(clue["clue_id"]), {}).get("assessment_type") == "COMPOSITIONAL_RATIO"
                        else "roi_retrieval_vlm"
                    ),
                },
            ))
        return tuple(output)

    def from_mandatory(self, task):
        get = task.get if isinstance(task, dict) else lambda key, default=None: getattr(task, key, default)
        task_id, case_id = get("task_id"), get("case_id")
        return (MorphologyEvidenceRequest(
            request_id="REQ_MANDATORY_{0}".format(task_id),
            case_id=case_id,
            origin="system_mandatory",
            objective="Assess the mandatory dysplasia screening task on actual reviewed tissue.",
            source_pointer="/mandatory_tasks/{0}".format(task_id),
            task_id=task_id,
            feature_name="mandatory_dysplasia_screening",
            observation_requirements={
                "required_anatomical_context": "reviewable epithelial tissue",
                "requires_intact_architecture": True,
                "local_roi_assessability": "assessable",
            },
            metadata={"task_type": get("task_type", "dysplasia_screening"),
                      "evidence_group": DYSPLASIA_EVIDENCE,
                      "pipeline_id": "DYSPLASIA",
                      "assessment_id": task_id,
                      "primary_magnification": 20, "parent_context_magnification": 10},
            pipeline_id="DYSPLASIA", assessment_id=task_id,
        ),)

    def adapt(self, *, planning_result=None, mandatory_task=None):
        requests = []
        if planning_result is not None:
            requests.extend(self.from_stage2(planning_result))
        if mandatory_task is not None:
            requests.extend(self.from_mandatory(mandatory_task))
        return tuple(requests)


__all__ = ("EvidenceRequestAdapter",)
