from adenoma_agent.agentflow.contracts.validation import validation_mode as check_mode

def adapt_magnification(requested, available, *, validation_mode='strict', max_ratio=2.0):
    """Use the closest available legal magnification."""
    check_mode(validation_mode)
    legal=sorted({float(x) for x in available if float(x) in (2.5,5,10,20)})
    if requested in legal:return requested,None
    if not legal:raise ValueError('No legal magnification available')
    chosen=min(legal,key=lambda x:(abs(x-requested),x))
    return chosen,dict(code='magnification_fallback',magnification_adapted=True,
        requested_magnification=requested,actual_magnification=chosen,available_magnifications=legal)

"""Deterministic validation for LLM-produced retrieval plans."""
from adenoma_agent.agentflow.contracts.stages import RetrievalPlan
from adenoma_agent.agentflow.contracts.independent import primary_magnification
from .routing import UnsupportedAssessmentProtocol, compile_assessment
from adenoma_agent.agentflow.contracts.magnification import single_primary_magnification


class RetrievalPlanValidator(object):
    def __init__(self, registry, validation_mode='strict'):
        self.validation_mode=check_mode(validation_mode)
        self.registry = registry

    def validate(self, plan, requests, *, available_request_ids=None, available_magnifications=None):
        errors = []
        warnings=[]
        if not isinstance(plan, RetrievalPlan):
            try:
                plan = RetrievalPlan(**dict(plan))
            except Exception as exc:
                return {"valid": False, "errors": [str(exc)], "plan": None}
        request_map = {item.request_id: item for item in requests}
        allowed_request_ids = set(available_request_ids or request_map)
        if set(plan.request_ids) - allowed_request_ids:
            errors.append("Retrieval plan references unknown evidence requests")
        operation_ids = set()
        primary_scales = {}
        for operation in plan.operations:
            if operation.operation_id in operation_ids:
                errors.append("Duplicate retrieval operation ID: {0}".format(operation.operation_id))
            operation_ids.add(operation.operation_id)
            if operation.request_id not in allowed_request_ids:
                errors.append("Operation {0} references unknown request".format(operation.operation_id))
            try:
                self.registry.validate_operation(operation)
            except ValueError as exc:
                errors.append(str(exc))
            request = request_map.get(operation.request_id)
            assessment = getattr(request, "assessment_spec", None) if request is not None else None
            assessment_type = assessment.get("assessment_type") if isinstance(assessment, dict) else None
            if operation.tool_name in ('candidate_roi_search','mucosa_aware_roi_sampling','conch_text_image_search') and assessment_type!='COMPOSITIONAL_RATIO':
                try:
                    actual=single_primary_magnification(operation.parameters.get('scales'))
                    requirements=(request.observation_requirements or {}) if request else {}
                    requested=primary_magnification(requirements) if ('magnification' in requirements or 'recommended_magnification' in requirements) else None
                    if requested is not None and actual!=requested:
                        chosen,warning=adapt_magnification(requested,available_magnifications or [requested],validation_mode=self.validation_mode)
                        if chosen!=actual:raise ValueError('Retrieval magnification differs from allowed fallback')
                        if warning:warnings.append(dict(warning,operation_id=operation.operation_id))
                    previous=primary_scales.setdefault(operation.request_id,actual)
                    if actual!=previous:raise ValueError('One request cannot retrieve at different primary magnifications')
                except ValueError as exc:
                    errors.append(operation.operation_id+': '+str(exc))
            if any(dep == operation.operation_id for dep in operation.depends_on):
                errors.append("Operation cannot depend on itself: {0}".format(operation.operation_id))
            if any(dep not in operation_ids for dep in operation.depends_on):
                errors.append("Operation dependencies must reference earlier operations: {0}".format(operation.operation_id))
        if plan.status == "ready_for_execution" and not plan.operations:
            errors.append("A ready retrieval plan must contain at least one operation")
        return {"valid": not errors, "errors": errors, "warnings": warnings, "plan": plan}


__all__ = ("RetrievalPlanValidator",)
