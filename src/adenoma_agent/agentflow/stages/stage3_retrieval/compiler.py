"""LLM-assisted Stage 3 retrieval-plan compilation."""
import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from adenoma_agent.agentflow.contracts.stages import RetrievalCompilationResult, RetrievalPlan
from .requests import EvidenceRequestAdapter
from .tools import RetrievalToolRegistry, default_retrieval_tool_registry
from .validation import RetrievalPlanValidator
from .routing import UnsupportedAssessmentProtocol, compile_assessment


class RetrievalCompilationError(RuntimeError):
    pass


class RawRetrievalCompletion(object):
    def __init__(self, raw_text, model_id=None, model_version=None, finish_reason=None, metadata=None):
        if not isinstance(raw_text, str):
            raise TypeError("Retrieval compiler raw output must be text")
        self.raw_text = raw_text
        self.model_id = model_id
        self.model_version = model_version
        self.finish_reason = finish_reason
        self.metadata = dict(metadata or {})


class UnavailableRetrievalCompilerBackend(object):
    def generate(self, messages, request_id, artifact_dir, generation_config):
        raise RetrievalCompilationError("Stage 3 retrieval compiler backend is not configured")


class MorphologyTaskCompiler(object):
    """Compile retrieval strategy without morphology keyword rules or fallback."""

    def __init__(self, backend=None, registry=None, prompt_path=None, max_attempts=2, max_new_tokens=4096):
        self.backend = backend or UnavailableRetrievalCompilerBackend()
        self.registry = registry or default_retrieval_tool_registry()
        self.prompt_path = Path(prompt_path) if prompt_path else (
            Path(__file__).resolve().parents[5] / "projects/agentflow/prompts/retrieval_strategy_compiler.md"
        )
        if type(max_attempts) is not int or max_attempts not in (1, 2):
            raise ValueError("Retrieval compilation permits one attempt plus at most one retry")
        self.max_attempts = max_attempts
        self.max_new_tokens = int(max_new_tokens)

    def compile_assessment(self, task):
        return compile_assessment(task, self.registry)

    def compile(self, requests, *, case_id, round_id=0, output_dir=None,
                source_plan_ref=None, previous_failures=(), budget=None):
        if output_dir is None:
            raise ValueError("Stage 3 compilation requires output_dir to preserve raw output")
        requests = tuple(requests)
        invocation_id = uuid.uuid4().hex
        prompt_bytes = self.prompt_path.read_bytes()
        payload = {
            "case_id": case_id,
            "round_id": int(round_id),
            "evidence_requests": [item.to_dict() for item in requests],
            "available_tools": list(self.registry.capabilities()),
            "previous_failures": [dict(item) for item in previous_failures],
            "budget": dict(budget or {}),
            "source_plan_ref": source_plan_ref,
        }
        messages = [
            {"role": "system", "content": prompt_bytes.decode("utf-8")},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, allow_nan=False)},
        ]
        root = Path(output_dir) / "retrieval" / "compilation" / "round_{0:03d}".format(round_id)
        invocation_dir = root / ("invocation_" + invocation_id)
        invocation_dir.mkdir(parents=True, exist_ok=False)
        attempts = []
        report = {"valid": False, "errors": ["No generation returned"]}
        parsed = None
        final_plan = RetrievalPlan(
            "RETRIEVAL_PLAN_{0}".format(invocation_id), case_id, round_id, "unavailable",
            tuple(item.request_id for item in requests), tuple(), invocation_id, source_plan_ref,
            limitations=("No validated retrieval plan was produced.",),
        )

        def reject_duplicates(pairs):
            output = {}
            for key, value in pairs:
                if key in output:
                    raise ValueError("Duplicate JSON key: {0}".format(key))
                output[key] = value
            return output

        for number in range(1, self.max_attempts + 1):
            attempt_dir = invocation_dir / "attempt_{0:02d}".format(number)
            attempt_dir.mkdir(exist_ok=False)
            request_id = str(uuid.uuid4())
            metadata = {
                "case_id": case_id, "round_id": round_id, "invocation_id": invocation_id,
                "attempt": number, "request_id": request_id,
                "prompt_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
                "started_at": datetime.now(timezone.utc).isoformat(),
                "status": "started", "generation_config": {"max_new_tokens": self.max_new_tokens},
            }
            self._write(attempt_dir / "request.json", {"messages": messages, "input": payload,
                                                         "request_id": request_id})
            started = time.monotonic()
            try:
                completion = self.backend.generate(
                    messages=json.loads(json.dumps(messages)), request_id=request_id,
                    artifact_dir=attempt_dir, generation_config=dict(metadata["generation_config"]),
                )
                if not isinstance(completion, RawRetrievalCompletion):
                    raise TypeError("Retrieval compiler backend must return raw text")
                raw_path = attempt_dir / "model_output.txt"
                raw_bytes = completion.raw_text.encode("utf-8")
                if raw_path.exists():
                    if raw_path.read_bytes() != raw_bytes:
                        raise OSError("Saved retrieval compiler output differs from backend text")
                else:
                    raw_path.write_bytes(raw_bytes)
                metadata.update(model_id=completion.model_id, model_version=completion.model_version,
                                finish_reason=completion.finish_reason, response_metadata=completion.metadata)
                if completion.finish_reason in ("length", "error", "content_filter"):
                    raise ValueError("Model generation did not finish normally: {0}".format(completion.finish_reason))
                parsed = json.loads(completion.raw_text, object_pairs_hook=reject_duplicates)
                candidate = self._plan_from_payload(parsed, case_id, round_id, invocation_id, source_plan_ref, requests)
                report = RetrievalPlanValidator(self.registry).validate(candidate, requests)
                if report["valid"]:
                    final_plan = candidate
                    metadata["status"] = "ready_for_execution"
                else:
                    metadata["status"] = "contract_failed"
            except OSError:
                metadata["status"] = "persistence_failed"
                raise
            except Exception as exc:
                report = {"valid": False, "errors": [str(exc)]}
                metadata["status"] = "compile_failed"
            metadata.update(finished_at=datetime.now(timezone.utc).isoformat(),
                            latency_ms=int((time.monotonic() - started) * 1000))
            self._write(attempt_dir / "metadata.json", metadata)
            validation_artifact = dict(report)
            if isinstance(validation_artifact.get("plan"), RetrievalPlan):
                validation_artifact["plan"] = validation_artifact["plan"].to_dict()
            self._write(attempt_dir / "validation.json", validation_artifact)
            attempts.append({"attempt": number, "artifact_dir": str(attempt_dir), "status": metadata["status"]})
            if report.get("valid"):
                break
        if not report.get("valid"):
            final_plan = RetrievalPlan(
                "RETRIEVAL_PLAN_{0}".format(invocation_id), case_id, round_id, "failed",
                tuple(item.request_id for item in requests), tuple(), invocation_id, source_plan_ref,
                limitations=tuple(report.get("errors", ())),
            )
        result = RetrievalCompilationResult(final_plan, tuple(attempts), str(invocation_dir), report)
        self._write(invocation_dir / "result.json", result.to_dict())
        return result

    @staticmethod
    def _plan_from_payload(payload, case_id, round_id, invocation_id, source_plan_ref, requests):
        if not isinstance(payload, Mapping):
            raise ValueError("Retrieval compiler output must be an object")
        allowed = {"plan_id", "status", "request_ids", "operations", "rationale", "limitations"}
        if set(payload) - allowed:
            raise ValueError("Retrieval plan has unknown fields")
        operations = payload.get("operations")
        if not isinstance(operations, list):
            raise ValueError("Retrieval plan operations must be an array")
        return RetrievalPlan(
            str(payload.get("plan_id") or "RETRIEVAL_PLAN_" + invocation_id), case_id, round_id,
            str(payload.get("status") or "ready_for_execution"),
            tuple(payload.get("request_ids") or [item.request_id for item in requests]),
            tuple(operations), invocation_id, source_plan_ref,
            payload.get("rationale"), tuple(payload.get("limitations") or ()),
        )

    @staticmethod
    def _write(path, payload):
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


RetrievalStrategyCompiler = MorphologyTaskCompiler
RetrievalPlanCompiler = MorphologyTaskCompiler
RetrievalCompiler = MorphologyTaskCompiler


__all__ = (
    "RetrievalCompilationError", "RawRetrievalCompletion",
    "UnsupportedAssessmentProtocol", "compile_assessment",
    "UnavailableRetrievalCompilerBackend", "MorphologyTaskCompiler",
    "RetrievalStrategyCompiler",
    "RetrievalPlanCompiler",
    "RetrievalCompiler",
)
