"""Stage 4 assessment dispatch between Reviewer and CONCH execution."""
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional

from .conch_zero_shot_all_patches.hierarchical import IDENTITY, HierarchicalResult, resolve_protocol, validate_measurement

from .conch_zero_shot_all_patches.conch import (
    ConchPatchPrediction, ConchZeroShotAllPatchClient, aggregate_compositional_ratio,
)


def _inference_key(task, patches, labels, client):
    """Bind reuse to actual model inputs, independent of round/clue/anchor."""
    case_id = getattr(task, "case_id", None)
    if not case_id or not patches:
        return None
    inputs = []
    for patch in patches:
        row = dict(patch)
        if row.get("preparation_failure"):
            return None
        path = Path(row["image_path"])
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            row["image_sha256"] = digest.hexdigest()
        elif row.get("image_hash_scope") != "reference_only_synthetic" or not row.get("image_sha256"):
            # An unverified reference cannot establish identical model inputs.
            return None
        inputs.append(row)
    payload = {
        "version": "conch_composition_inputs_v4", "protocol": IDENTITY, "case_id": case_id,
        "scope": composition_scope(task),
        "task": "compositional_ratio", "patches": inputs, "labels": ["serrated", "tubular", "villous"],
        "client": type(client).__module__ + "." + type(client).__qualname__,
        "execution_backend": "local_frozen_conch",
        "device": getattr(client, "hierarchical_device", None),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def composition_scope(task):
    spec = getattr(task, 'assessment_spec', None) or {}
    explicit = spec.get('scope')
    if explicit is not None:
        return dict(explicit)
    lesion = getattr(getattr(task, 'primary_roi', None), 'metadata', {}).get('lesion_id')
    return {'kind': 'lesion', 'lesion_id': lesion} if lesion else {'kind': 'case'}


class UnsupportedAssessmentRoute(ValueError):
    pass


class AssessmentDescriptionDispatcher(object):
    """Execute the protocol selected by Stage 3.

    Stage 3 only selects the route and prepares task/provenance. Stage 4 owns
    model invocation: focal tasks use the existing Reviewer stage, while ratio
    tasks use CONCH over the supplied all-patch set.
    """

    def __init__(self, reviewer_stage, conch_client: Optional[ConchZeroShotAllPatchClient] = None):
        self.reviewer_stage = reviewer_stage
        self.conch_client = conch_client

    def run(self, task, **kwargs):
        from adenoma_agent.agentflow.contracts.validation import L1ValidationError
        try:
            result=self._run(task,**kwargs)
            if hasattr(result,'to_dict') and result.to_dict().get('case_id',task.case_id)!=task.case_id:raise L1ValidationError('Auxiliary result case mismatch')
            if task.assessment_route=='conch_zero_shot_all_patches' and kwargs.get('conch_patches') is not None:
                expected={(p.get('slide_id'),p['patch_id']) for p in kwargs['conch_patches']}
                for row in result.to_dict().get('predictions',[]):
                    if (row.get('slide_id'),row.get('patch_id')) not in expected:raise L1ValidationError('Auxiliary prediction source binding mismatch')
            return result
        except (L1ValidationError,OSError):raise
        except (ValueError,KeyError,RuntimeError,TypeError) as exc:
            if getattr(self.reviewer_stage,'validation_mode','strict')!='research' or task.assessment_route!='conch_zero_shot_all_patches':raise
            from .conch_zero_shot_all_patches.hierarchical import measure
            result=measure([],None,clue_id=task.task_id)
            result.payload['validation_warnings']=[dict(code='auxiliary_skipped',reason=str(exc))]
            return result

    def _run(self, task, *, retrieval=None, request=None, conch_patches=None, previous_results=()):
        route = str(getattr(task, "assessment_route", None) or task.provenance.get("assessment_route", "roi_retrieval_vlm"))
        if route == "roi_retrieval_vlm":
            return self.reviewer_stage.run(retrieval, requests={task.action.action_id: request} if request else {})
        if route != "conch_zero_shot_all_patches":
            raise UnsupportedAssessmentRoute("Unsupported Stage 4 assessment route: {0}".format(route))
        if self.conch_client is None:
            raise RuntimeError("COMPOSITIONAL_RATIO requires a Stage 4 CONCH client")
        spec = getattr(task, "assessment_spec", None) or task.provenance.get("assessment_spec") or {}
        patches = conch_patches if conch_patches is not None else task.provenance.get("conch_patches", ())
        labels = tuple(spec.get("target_components", ()))
        inference_key = _inference_key(task, patches, labels, self.conch_client)
        previous = next((value for value in previous_results if inference_key and
                         value.get("provenance", {}).get("inference_key") == inference_key
                         and value.get('coverage', {}).get('status') == 'complete'), None)
        protocol_id = resolve_protocol(labels)
        if spec.get('protocol_id') not in (None, protocol_id):
            raise ValueError('Unsupported ratio protocol_id')
        provenance = dict(assessment_route=route, task_id=task.task_id,
                          inference_key=inference_key, inference_task_id=task.task_id,
                          model_invoked=previous is None, scope=composition_scope(task))
        if previous is not None:
            validate_measurement(previous,validation_mode=getattr(self.reviewer_stage,'validation_mode','strict'))
            payload = dict(previous, clue_id=str(spec.get("clue_id") or task.task_id))
            payload["provenance"] = dict(previous["provenance"], model_invoked=False)
            return HierarchicalResult(payload)
        return self.conch_client.measure_hierarchical(patches, clue_id=str(spec.get("clue_id") or task.task_id), provenance=provenance)

def execute_conch_ratio_tool(operation, context, output_dir=None):
    """Execute the explicit all-patch CONCH route when dependencies are injected.

    The runtime supplies ``conch_client`` and materialized ``conch_patches``;
    the registry itself never invents image paths or silently falls back to a
    Reviewer ROI.  A missing dependency is an explicit retrieval failure.
    """
    from .conch_zero_shot_all_patches.conch import aggregate_compositional_ratio

    if operation.parameters.get("assessment_type") != "COMPOSITIONAL_RATIO":
        raise ValueError("conch_zero_shot_all_patches is only valid for COMPOSITIONAL_RATIO")
    client = context.get("conch_client")
    patches = context.get("conch_patches")
    if client is None or patches is None:
        raise ValueError("CONCH all-patch route requires conch_client and conch_patches in execution context")
    labels = tuple(str(item) for item in operation.parameters.get("labels", ()))
    resolve_protocol(labels)
    result = client.measure_hierarchical(patches,
        clue_id=str(context.get("clue_id") or operation.parameters.get("request_id")),
        provenance={"tool_name": "conch_zero_shot_all_patches", "operation_id": operation.operation_id})
    payload = result.to_dict()
    if output_dir is not None:
        import json
        from pathlib import Path
        path = Path(output_dir) / "conch_ratio" / (operation.operation_id + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        payload["artifact_ref"] = str(path)
    return {"conch_compositional_ratio": payload}


__all__ = ("UnsupportedAssessmentRoute", "AssessmentDescriptionDispatcher", "execute_conch_ratio_tool")
