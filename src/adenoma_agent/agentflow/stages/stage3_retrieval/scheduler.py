from adenoma_agent.agentflow.contracts.validation import L1ValidationError
"""Budgeted execution of validated Stage 3 retrieval operations."""
from datetime import datetime, timezone
import json
from pathlib import Path

from adenoma_agent.agentflow.contracts.stages import RetrievalExecutionBatch, RetrievalOperationResult


class RetrievalScheduler(object):
    def __init__(self, registry, *, max_operations=8):
        self.registry = registry
        self.max_operations = int(max_operations)
        if self.max_operations < 0:
            raise ValueError("max_operations must be non-negative")

    def execute(self, plan, *, context=None, output_dir=None, max_operations=None):
        budget = self.max_operations if max_operations is None else int(max_operations)
        results = []
        completed = set()
        blocked = False
        for operation in plan.operations:
            if len(results) >= budget:
                blocked = True
                break
            if any(dependency not in completed for dependency in operation.depends_on):
                results.append(RetrievalOperationResult(
                    operation.operation_id, operation.tool_name, operation.request_id,
                    "blocked", error="dependency_not_completed",
                ))
                blocked = True
                continue
            started = datetime.now(timezone.utc).isoformat()
            spec = self.registry.get(operation.tool_name)
            try:
                if spec.handler is None:
                    raise RuntimeError("Retrieval tool is registered without an executor")
                artifacts = spec.handler(
                    operation=operation, context=dict(context or {}), output_dir=output_dir,
                )
                if artifacts is None:
                    artifacts = ()
                elif isinstance(artifacts, dict):
                    artifacts = (artifacts,)
                completed.add(operation.operation_id)
                results.append(RetrievalOperationResult(
                    operation.operation_id, operation.tool_name, operation.request_id,
                    "completed", tuple(dict(item) for item in artifacts),
                    started_at=started, finished_at=datetime.now(timezone.utc).isoformat(),
                ))
            except L1ValidationError:raise
            except Exception as exc:
                results.append(RetrievalOperationResult(
                    operation.operation_id, operation.tool_name, operation.request_id,
                    "failed", error=str(exc), started_at=started,
                    finished_at=datetime.now(timezone.utc).isoformat(),
                ))
                blocked = True
        status = "completed" if results and not blocked and len(results) == len(plan.operations) else (
            "partial" if results else "blocked"
        )
        trace_ref = None
        if output_dir is not None:
            trace_path = Path(output_dir) / "retrieval" / "execution" / (plan.plan_id + ".json")
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace_path.write_text(json.dumps({
                "schema_version": "retrieval_execution_trace_v1",
                "plan_id": plan.plan_id,
                "status": status,
                "results": [item.to_dict() for item in results],
            }, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            trace_ref = str(trace_path)
        return RetrievalExecutionBatch(
            plan.plan_id, status, tuple(results),
            {"max_operations": budget, "operations_used": len(results),
             "operations_remaining": max(0, budget - len(results))}, trace_ref,
        )


__all__ = ("RetrievalScheduler",)
