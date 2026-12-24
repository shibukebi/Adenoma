"""Capability registry and execution adapters for Stage 3 retrieval."""
from dataclasses import dataclass
from typing import Any, Mapping


class RetrievalToolError(RuntimeError):
    pass


@dataclass(frozen=True)
class RetrievalToolSpec(object):
    name: str
    required_parameters: tuple = ()
    optional_parameters: tuple = ()
    handler: Any = None
    description: str = ""


class RetrievalToolRegistry(object):
    """Only registered tools can be selected or executed by Stage 3."""

    def __init__(self, tools=()):
        self._tools = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool):
        if not isinstance(tool, RetrievalToolSpec) or not tool.name:
            raise ValueError("A retrieval tool must have a name")
        if tool.name in self._tools:
            raise ValueError("Duplicate retrieval tool: {0}".format(tool.name))
        self._tools[tool.name] = tool
        return tool

    def get(self, name):
        return self._tools.get(str(name))

    def resolve(self, name):
        """Resolve a declared capability or fail explicitly."""
        spec = self.get(name)
        if spec is None:
            raise RetrievalToolError("Unknown retrieval capability: {0}".format(name))
        return spec

    def names(self):
        return tuple(sorted(self._tools))

    def capabilities(self):
        return tuple({
            "name": spec.name,
            "required_parameters": list(spec.required_parameters),
            "optional_parameters": list(spec.optional_parameters),
            "description": spec.description,
        } for spec in self._tools.values())

    def validate_operation(self, operation):
        spec = self.get(operation.tool_name)
        if spec is None:
            raise ValueError("Unknown retrieval tool: {0}".format(operation.tool_name))
        parameters = dict(operation.parameters or {})
        missing = [key for key in spec.required_parameters if key not in parameters]
        if missing:
            raise ValueError("Retrieval operation {0} is missing parameters: {1}".format(
                operation.operation_id, ", ".join(missing)))
        allowed = set(spec.required_parameters) | set(spec.optional_parameters)
        unknown = set(parameters) - allowed
        if unknown:
            raise ValueError("Retrieval operation {0} has unknown parameters: {1}".format(
                operation.operation_id, ", ".join(sorted(unknown))))
        return spec


def default_retrieval_tool_registry(*, conch_handler=None, crop_handler=None, roi_handler=None):
    """Return capabilities only; handlers are explicit dependency injection."""
    def spatial_sampling_handler(operation, context, output_dir=None):
        pool = context.get("candidate_pool")
        if pool is None:
            raise RetrievalToolError("mucosa_spatial_sampling requires candidate_pool in execution context")
        from .sampling import MucosaSpatialSampler
        result = MucosaSpatialSampler().sample(
            pool,
            budget=int(operation.parameters.get("budget", 8)),
            seed=int(operation.parameters.get("seed", 17)),
            overlap_fraction=float(operation.parameters.get("overlap_fraction", 0.80)),
        )
        return {"retrieval_result": result.to_dict()}

    return RetrievalToolRegistry((
        RetrievalToolSpec(
            "mucosa_spatial_sampling", ("candidate_pool_ref",),
            ("budget", "seed", "overlap_fraction"), spatial_sampling_handler,
            "Deterministic spatial sampling over a validated MucosaCandidatePool.",
        ),
        RetrievalToolSpec(
            "candidate_roi_search", ("request_id",), ("scales", "coverage"),
            roi_handler, "Search the registered ROI candidate pool.",
        ),
        RetrievalToolSpec(
            "mucosa_aware_roi_sampling", ("request_id",), ("scales", "coverage", "assessment_type"),
            roi_handler, "Select morphology-neutral Mucosa-aware ROI candidates for FOCAL_PRESENCE review.",
        ),
        RetrievalToolSpec(
            "conch_text_image_search", ("query", "top_k"), ("scales", "case_id"),
            conch_handler, "Retrieve case image regions using a morphology text query.",
        ),
        RetrievalToolSpec(
            "conch_zero_shot_all_patches",
            ("request_id", "labels", "assessment_type"),
            ("case_id", "batch_size", "source_magnification", "min_mucosa_coverage"),
            conch_handler,
            "Classify every eligible Mucosa patch with custom CONCH zero-shot morphology labels for COMPOSITIONAL_RATIO evidence.",
        ),
        RetrievalToolSpec(
            "roi_crop", ("roi_id", "scale"), ("context_roi_id",),
            crop_handler, "Materialize a selected ROI and optional context ROI.",
        ),
    ))



__all__ = (
    "RetrievalToolError", "RetrievalToolSpec", "RetrievalToolRegistry",
    "default_retrieval_tool_registry",
)
