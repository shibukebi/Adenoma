"""Resident HTTP control plane for AgentFlow v2.

The service owns job lifecycle and output directories.  It does not replace
the stage contracts or model servers: each job uses the same Runtime
orchestrator, configuration and raw model backends as the CLI.
"""

import argparse
import json
import re
import uuid
from contextlib import asynccontextmanager
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Literal, Any, Dict, List, Mapping, Optional

from .factory import REPO_ROOT, build_runtime, read_runtime_config, repository_path
from .inputs import MucosaEvidenceBridge
from ..stages.stage2_planning.transport import (
    DeepSeekAPIPlanningBackend,
    HttpPlanningBackend,
)

try:
    from fastapi import FastAPI, HTTPException, status
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, validator
except ImportError as exc:  # pragma: no cover - exercised by installation docs
    raise ImportError(
        "AgentFlow service requires the optional dependencies: pip install -e '.[service]'"
    ) from exc


_CASE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_STATUSES = ("queued", "running", "succeeded", "failed", "cancelled")


class AgentFlowRunRequest(BaseModel):
    """Input contract for one AgentFlow v2 case run.

    Paths refer to files visible to the service process.  The service never
    accepts shell fragments and passes these values through typed Python
    interfaces, so paths containing spaces remain safe.
    """

    case_id: str
    specimen_site: Optional[str] = None
    downstream_task: Optional[str] = None
    observation_metadata_source: Optional[str] = None
    five_x_manifest: Optional[str] = None
    mucosa_output_dir: Optional[str] = None
    dsmil_predictions_jsonl: Optional[str] = None
    uni_feature_cache: Optional[str] = None
    dsmil_checkpoint: Optional[str] = None
    dsmil_manifest: Optional[str] = None
    dsmil_features: Optional[str] = None
    dsmil_feature_magnification: Optional[str] = None
    validation_mode: Literal["strict", "research"] = "strict"
    dsmil_config: Optional[str] = None
    dsmil_plugin: Optional[str] = None
    wsi: Optional[str] = None
    base_magnification: Optional[float] = None
    mpp_x: Optional[float] = None
    mpp_y: Optional[float] = None
    slide_width: Optional[int] = None
    slide_height: Optional[int] = None
    reviewer_backend: str = "auto"
    reviewer_endpoint: Optional[str] = None
    reviewer_script_json: Optional[str] = None
    reviewer_model_id: str = "shared_reviewer_http"
    reviewer_model_version: str = "unreported"
    reviewer_timeout_seconds: float = 120.0
    planning_backend: Optional[str] = None
    planning_endpoint: Optional[str] = None
    planning_api_key_file: Optional[str] = None
    planning_model: Optional[str] = None
    planning_thinking_type: Optional[str] = None
    planning_reasoning_effort: Optional[str] = None
    max_actions: Optional[int] = None
    conch_endpoint: Optional[str] = None
    conch_timeout_seconds: Optional[float] = None
    conch_batch_size: Optional[int] = None
    conch_source_magnification: Optional[float] = None
    allow_synthetic_stub: bool = False

    @validator("case_id")
    def _valid_case_id(cls, value):
        value = str(value).strip()
        if not _CASE_ID.fullmatch(value):
            raise ValueError("case_id must contain only letters, numbers, '.', '_' or '-' (max 128)")
        return value

    @validator("five_x_manifest", "mucosa_output_dir")
    def _non_empty_path(cls, value):
        if value is None:
            return value
        value = str(value).strip()
        return value or None

    @validator("dsmil_feature_magnification")
    def _valid_feature_magnification(cls, value):
        if value is not None and value not in ("5x", "10x"):
            raise ValueError("dsmil_feature_magnification must be 5x or 10x")
        return value

    @validator("reviewer_backend")
    def _valid_reviewer_backend(cls, value):
        if value not in ("auto", "pathoreasoner_r1", "patho_r1_3b", "http", "scripted", "unavailable"):
            raise ValueError("unsupported reviewer_backend")
        return value

    @validator("planning_backend")
    def _valid_planning_backend(cls, value):
        if value is not None and value not in ("deepseek_api", "http"):
            raise ValueError("planning_backend must be deepseek_api or http")
        return value

    @validator("planning_thinking_type")
    def _valid_thinking_type(cls, value):
        if value is not None and value not in ("disabled", "enabled"):
            raise ValueError("AgentFlow planning_thinking_type must be enabled or disabled")
        return value

    @validator("planning_reasoning_effort")
    def _valid_reasoning_effort(cls, value):
        if value is not None and value not in ("low", "high", "max"):
            raise ValueError("unsupported planning_reasoning_effort")
        return value

    @validator("max_actions")
    def _valid_max_actions(cls, value):
        if value is not None and int(value) < 0:
            raise ValueError("max_actions must be non-negative")
        return value

    @validator("mpp_x", "mpp_y")
    def _valid_mpp(cls, value):
        if value is not None and float(value) <= 0:
            raise ValueError("mpp values must be positive")
        return value

    def validate_sources(self):
        if not (self.validation_mode=='research' and self.five_x_manifest and self.mucosa_output_dir) and bool(self.five_x_manifest) == bool(self.mucosa_output_dir):
            raise ValueError("provide exactly one of five_x_manifest or mucosa_output_dir")
        if self.validation_mode!='research' and (self.mpp_x is None) != (self.mpp_y is None):
            raise ValueError("mpp_x and mpp_y must be provided together")
        if self.reviewer_backend == "http" and not self.reviewer_endpoint:
            raise ValueError("reviewer_endpoint is required for reviewer_backend=http")
        if self.reviewer_backend == "scripted" and not self.reviewer_script_json:
            raise ValueError("reviewer_script_json is required for reviewer_backend=scripted")


class AgentFlowRunResponse(BaseModel):
    run_id: str
    case_id: str
    status: str
    created_at: str
    updated_at: str
    output_dir: str
    result: Optional[Mapping[str, Any]] = None
    error: Optional[str] = None


class PlanningServiceRequest(BaseModel):
    request_id: str
    messages: List[Mapping[str, Any]]
    max_new_tokens: int = 12000

    @validator("request_id")
    def _valid_request_id(cls, value):
        value = str(value).strip()
        if not value:
            raise ValueError("request_id is required")
        return value

    @validator("messages")
    def _valid_messages(cls, value):
        if not isinstance(value, list) or not value:
            raise ValueError("messages must be a non-empty list")
        for item in value:
            if not isinstance(item, Mapping) or not item.get("role") or "content" not in item:
                raise ValueError("each message requires role and content")
        return value

    @validator("max_new_tokens")
    def _valid_token_budget(cls, value):
        if int(value) <= 0:
            raise ValueError("max_new_tokens must be positive")
        return int(value)


@dataclass
class _Job:
    run_id: str
    request: AgentFlowRunRequest
    output_dir: Path
    status: str = "queued"
    created_at: str = field(default_factory=lambda: _now())
    updated_at: str = field(default_factory=lambda: _now())
    result: Optional[Mapping[str, Any]] = None
    error: Optional[str] = None
    future: Optional[Future] = None

    def public(self):
        return AgentFlowRunResponse(
            run_id=self.run_id,
            case_id=self.request.case_id,
            status=self.status,
            created_at=self.created_at,
            updated_at=self.updated_at,
            output_dir=str(self.output_dir),
            result=self.result,
            error=self.error,
        ).dict()


def _now():
    return datetime.now(timezone.utc).isoformat()


class AgentFlowService:
    """Threaded, bounded job manager for the synchronous Runtime."""

    def __init__(self, config_path=None, output_root=None, max_workers=1, planning_backend=None):
        self.config_path = (repository_path(config_path) or REPO_ROOT / "configs/agentflow/runtime_v2.yaml").resolve()
        self.output_root = (repository_path(output_root) or REPO_ROOT / "run/agentflow_service").resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.runtime_config = read_runtime_config(self.config_path)
        self.executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="agentflow")
        self._lock = RLock()
        self._jobs: Dict[str, _Job] = {}
        self._planning_backend = planning_backend
        self._planning_lock = RLock()

    def close(self):
        try:
            self.executor.shutdown(wait=False, cancel_futures=True)
        except TypeError:  # Python 3.8 compatibility
            self.executor.shutdown(wait=False)

    def _get_planning_backend(self):
        with self._planning_lock:
            if self._planning_backend is not None:
                return self._planning_backend
            planner_config = self.runtime_config.get("planner", {}) or {}
            backend_name = str(planner_config.get("backend", "deepseek_api"))
            endpoint = str(planner_config.get("endpoint", "https://api.deepseek.com/chat/completions"))
            if backend_name == "deepseek_api":
                key_path = repository_path(planner_config.get("api_key_file"))
                self._planning_backend = DeepSeekAPIPlanningBackend(
                    api_key_file=str(key_path.resolve()) if key_path else None,
                    endpoint=endpoint,
                    model=str(planner_config.get("model", "deepseek-flash")),
                    timeout_seconds=float(planner_config.get("timeout_seconds", 180)),
                    temperature=float(planner_config.get("temperature", 0.0)),
                    json_mode=bool(planner_config.get("json_mode", True)),
                    thinking_type=planner_config.get("thinking_type", "enabled"),
                    reasoning_effort=planner_config.get("reasoning_effort"),
                )
            elif backend_name == "http":
                self._planning_backend = HttpPlanningBackend(
                    endpoint, timeout_seconds=float(planner_config.get("timeout_seconds", 180))
                )
            else:
                raise ValueError("planner.backend must be deepseek_api or http")
            return self._planning_backend

    def planning(self, request: PlanningServiceRequest):
        """Run the raw-only planning transport contract used by Stage 2."""
        if not isinstance(request, PlanningServiceRequest):
            request = PlanningServiceRequest(**dict(request))
        artifact_id = uuid.uuid4().hex
        artifact_dir = self.output_root / "planning" / artifact_id
        artifact_dir.mkdir(parents=True, exist_ok=False)
        max_allowed = int((self.runtime_config.get("planner", {}) or {}).get("max_new_tokens", 12000))
        if request.max_new_tokens > max_allowed:
            raise ValueError("max_new_tokens exceeds the configured service limit")
        try:
            with self._planning_lock:
                completion = self._get_planning_backend().generate(
                    [dict(message) for message in request.messages],
                    request.request_id,
                    artifact_dir,
                    {"max_new_tokens": request.max_new_tokens},
                )
            (artifact_dir / "model_output.txt").write_bytes(completion.raw_text.encode("utf-8"))
            answer_span = list(completion.answer_span) if completion.answer_span is not None else None
            answer_text = completion.answer()
            payload = {
                "service_contract": "planning_raw_v1",
                "raw_text": completion.raw_text,
                "answer_span": answer_span,
                "answer_text": answer_text,
                "answer_derivation": (completion.metadata or {}).get("answer_derivation"),
                "normalization_applied": False,
                "fallback_used": False,
                "generation_error": None,
                "finish_reason": completion.finish_reason,
                "usage": completion.usage,
                "model_id": completion.model_id,
                "model_version": completion.model_version,
                "server_artifact_id": artifact_id,
            }
            (artifact_dir / "response.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return payload
        except Exception as exc:
            raw_text = ""
            raw_path = artifact_dir / "model_output.txt"
            if raw_path.exists():
                raw_text = raw_path.read_text(encoding="utf-8")
            payload = {
                "service_contract": "planning_raw_v1",
                "raw_text": raw_text,
                "answer_span": None,
                "answer_text": None,
                "normalization_applied": False,
                "fallback_used": False,
                "generation_error": str(exc),
                "server_artifact_id": artifact_id,
            }
            (artifact_dir / "response.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return payload

    def submit(self, request: AgentFlowRunRequest) -> _Job:
        if not isinstance(request, AgentFlowRunRequest):
            request = AgentFlowRunRequest(**dict(request))
        request.validate_sources()
        run_id = uuid.uuid4().hex
        job = _Job(run_id=run_id, request=request, output_dir=self.output_root / request.case_id / run_id)
        with self._lock:
            self._jobs[run_id] = job
            job.future = self.executor.submit(self._execute, job)
        return job

    def get(self, run_id):
        with self._lock:
            return self._jobs.get(str(run_id))

    def list(self):
        with self._lock:
            return list(self._jobs.values())

    def cancel(self, run_id):
        with self._lock:
            job = self._jobs.get(str(run_id))
            if job is None:
                return None
            if job.future and job.future.cancel():
                job.status = "cancelled"
                job.updated_at = _now()
            return job

    def _set_status(self, job, status_value, **fields):
        with self._lock:
            job.status = status_value
            job.updated_at = _now()
            for key, value in fields.items():
                setattr(job, key, value)

    def _execute(self, job):
        request = job.request
        self._set_status(job, "running")
        cropper = None
        try:
            job.output_dir.mkdir(parents=True, exist_ok=False)
            reviewer_script = None
            if request.reviewer_script_json:
                reviewer_script_path = repository_path(request.reviewer_script_json)
                reviewer_script = json.loads(reviewer_script_path.read_text(encoding="utf-8"))
            runtime, cropper = build_runtime(
                self.runtime_config,
                case_id=request.case_id,
                validation_mode=request.validation_mode,
                wsi_path=request.wsi,
                reviewer_backend=("" if request.reviewer_backend == "auto" else request.reviewer_backend),
                reviewer_endpoint=request.reviewer_endpoint or "",
                reviewer_script=reviewer_script,
                reviewer_model_id=request.reviewer_model_id,
                reviewer_model_version=request.reviewer_model_version,
                reviewer_timeout_seconds=request.reviewer_timeout_seconds,
                planning_backend=request.planning_backend or "",
                planning_endpoint=request.planning_endpoint or "",
                planning_api_key_file=request.planning_api_key_file or "",
                planning_model=request.planning_model or "",
                planning_thinking_type=request.planning_thinking_type or "",
                planning_reasoning_effort=request.planning_reasoning_effort or "",
                max_actions=request.max_actions,
                slide_dimensions=(request.slide_width, request.slide_height)
                if request.slide_width and request.slide_height else None,
                base_magnification=request.base_magnification,
                mpp=(request.mpp_x, request.mpp_y) if request.mpp_x and request.mpp_y else None,
                allow_synthetic_stub=request.allow_synthetic_stub,
                dsmil_config_path=request.dsmil_config,
                conch_endpoint=request.conch_endpoint or "",
                conch_timeout_seconds=request.conch_timeout_seconds,
                conch_batch_size=request.conch_batch_size,
                conch_source_magnification=request.conch_source_magnification,
            )
            manifest_path = request.five_x_manifest
            initial_evidence = ()
            if request.mucosa_output_dir:
                bridge = MucosaEvidenceBridge().load(
                    request.case_id, repository_path(request.mucosa_output_dir)
                )
                manifest_path = manifest_path or bridge["five_x_manifest_path"]
                initial_evidence = tuple(bridge["evidence_records"])
            if not manifest_path:
                raise ValueError("five_x_manifest could not be resolved")
            dsmil_config = self.runtime_config.get("dsmil", {}) or {}
            def configured_input(key, override):
                return repository_path(override if override not in (None, "") else dsmil_config.get(key))
            result = runtime.run(
                case_id=request.case_id,
                case_context={k:getattr(request,k) for k in ('specimen_site','downstream_task','observation_metadata_source') if getattr(request,k) is not None},
                five_x_manifest_path=repository_path(manifest_path),
                initial_evidence=initial_evidence,
                output_dir=job.output_dir,
                dsmil_prediction_jsonl_path=configured_input("prediction_jsonl", request.dsmil_predictions_jsonl),
                uni_cache_dir=configured_input("uni_feature_cache", request.uni_feature_cache),
                dsmil_checkpoint_path=configured_input("checkpoint", request.dsmil_checkpoint),
                dsmil_manifest_path=repository_path(request.dsmil_manifest),
                dsmil_features_path=repository_path(request.dsmil_features),
                dsmil_feature_magnification=request.dsmil_feature_magnification,
                dsmil_plugin_path=configured_input("plugin", request.dsmil_plugin),
                slide_dimensions=(request.slide_width, request.slide_height)
                if request.slide_width and request.slide_height else None,
            )
            self._set_status(job, "succeeded", result=result.to_dict())
        except Exception as exc:
            self._set_status(job, "failed", error="{0}: {1}".format(type(exc).__name__, exc))
        finally:
            close = getattr(cropper, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass


def create_app(config_path=None, output_root=None, max_workers=1, service=None):
    owns_manager = service is None
    manager = service or AgentFlowService(config_path=config_path, output_root=output_root, max_workers=max_workers)
    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            if owns_manager:
                manager.close()
    app = FastAPI(
        title="AgentFlow Runtime Service",
        version="agentflow_service_v1",
        description="Async control plane for the current non-clinical AgentFlow v2 runtime.",
        lifespan=lifespan,
    )
    app.state.agentflow_service = manager

    @app.get("/healthz")
    @app.get("/v1/healthz")
    def healthz():
        jobs = manager.list()
        return {
            "status": "ok",
            "service_contract": "agentflow_runtime_service_v1",
            "runtime_config": str(manager.config_path),
            "output_root": str(manager.output_root),
            "max_workers": getattr(manager.executor, "_max_workers", None),
            "jobs": {state: sum(job.status == state for job in jobs) for state in _STATUSES},
        }

    @app.get("/capabilities")
    @app.get("/v1/capabilities")
    def capabilities():
        planner = manager.runtime_config.get("planner", {}) or {}
        return {
            "service_contract": "agentflow_runtime_service_v1",
            "runtime_version": "agentflow_stages_v3_two_conditions",
            "non_clinical": bool(manager.runtime_config.get("non_clinical", True)),
            "endpoints": {
                "planning": "/v1/planning",
                "submit_run": "/v1/runs",
                "run_status": "/v1/runs/{run_id}",
            },
            "planning_contract": "planning_raw_v1",
            "planning_backend": planner.get("backend", "deepseek_api"),
            "planning_model": planner.get("model"),
            "max_planning_tokens": planner.get("max_new_tokens", 12000),
        }

    @app.post("/planning")
    @app.post("/v1/planning")
    def planning(request: PlanningServiceRequest):
        try:
            payload = manager.planning(request)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        code = status.HTTP_502_BAD_GATEWAY if payload.get("generation_error") else status.HTTP_200_OK
        return JSONResponse(status_code=code, content=payload)

    @app.post("/runs", response_model=AgentFlowRunResponse, status_code=status.HTTP_202_ACCEPTED)
    @app.post("/v1/runs", response_model=AgentFlowRunResponse, status_code=status.HTTP_202_ACCEPTED)
    def submit_run(request: AgentFlowRunRequest):
        try:
            job = manager.submit(request)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=job.public())

    @app.get("/runs", response_model=List[AgentFlowRunResponse])
    @app.get("/v1/runs", response_model=List[AgentFlowRunResponse])
    def list_runs():
        return [job.public() for job in manager.list()]

    @app.get("/runs/{run_id}", response_model=AgentFlowRunResponse)
    @app.get("/v1/runs/{run_id}", response_model=AgentFlowRunResponse)
    def get_run(run_id: str):
        job = manager.get(run_id)
        if job is None:
            raise HTTPException(status_code=404, detail="run not found")
        return job.public()

    @app.post("/runs/{run_id}/cancel", response_model=AgentFlowRunResponse)
    @app.post("/v1/runs/{run_id}/cancel", response_model=AgentFlowRunResponse)
    def cancel_run(run_id: str):
        job = manager.cancel(run_id)
        if job is None:
            raise HTTPException(status_code=404, detail="run not found")
        return job.public()

    return app


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Resident AgentFlow v2 HTTP service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8600)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs/agentflow/runtime_v2.yaml"))
    parser.add_argument("--output-root", default=str(REPO_ROOT / "run/agentflow_service"))
    parser.add_argument("--max-workers", type=int, default=1)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Install the service extra first: pip install -e '.[service]'") from exc
    app = create_app(args.config, args.output_root, args.max_workers)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


__all__ = [
    "AgentFlowRunRequest",
    "AgentFlowRunResponse",
    "AgentFlowService",
    "PlanningServiceRequest",
    "create_app",
    "main",
    "parse_args",
]


if __name__ == "__main__":
    main()
