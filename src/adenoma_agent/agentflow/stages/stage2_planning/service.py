from adenoma_agent.agentflow.contracts.validation import L1ValidationError
"""Stage 2 LLM-only generation; no legacy, KB or evidence engine dependency."""
import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping
from adenoma_agent.agentflow.contracts.stages import PlanningContext, Stage2PlanningResult
from .context import _json_copy, validate_planning_input, build_planning_input
from .validation import planning_report
from .transport import HttpPlanningBackend, RawPlanningCompletion, UnavailablePlanningBackend

def _write_planning_json(path, value):
    # Every artifact belongs to a new invocation/attempt. Never overwrite.
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)

class PlanningAgent:
    """LLM-only Stage 2. No knowledge base, ROI binding, ranking or repair."""

    def __init__(self, backend=None, prompt_path=None, max_attempts=2, max_new_tokens=4096,
                 require_dysplasia_assessment=False, require_standard_dysplasia_profile=False, expected_dysplasia_profile="standard_colorectal_dysplasia_presence_v1", magnification_contract="singleton_array_v1", morphology_clue_count=None):
        if type(max_attempts) is not int or max_attempts not in (1, 2):
            raise ValueError("Planning permits one attempt plus at most one retry")
        if type(max_new_tokens) is not int or max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if morphology_clue_count is not None and (type(morphology_clue_count) is not int or morphology_clue_count <= 0):
            raise ValueError("morphology_clue_count must be a positive integer or None")
        # Retained for configuration provenance only. The prompt owns the requested count.
        self.morphology_clue_count = morphology_clue_count
        self.magnification_contract=magnification_contract
        if magnification_contract not in ("single_value_v2","singleton_array_v1"):raise ValueError("Unknown planning magnification contract")
        self.backend = backend or UnavailablePlanningBackend()
        self.prompt_path = Path(prompt_path) if prompt_path else (
            Path(__file__).resolve().parents[5] / "projects/agentflow/prompts/differential_diagnosis_planner.md"
        )
        self.max_attempts = max_attempts
        self.max_new_tokens = max_new_tokens

    def run(self, input_payload, **kwargs):
        """Capture the original answer and pass the parsed plan to retrieval."""
        return self.plan(input_payload, **kwargs)

    def plan_from_state(self, state, snapshot, output_dir, round_id=None):
        candidate_ids = tuple(state.candidate_hypothesis_ids)
        ranked = sorted(
            (state.hypothesis(item) for item in candidate_ids),
            key=lambda item: (-item.ranking_score, candidate_ids.index(item.hypothesis_id)),
        )
        payload = build_planning_input(state, snapshot)
        hypothesis_mapping = {
            "H{0}".format(index): {
                "stable_hypothesis_id": item.hypothesis_id,
                "diagnosis": payload["hypotheses"][index - 1]["diagnosis"],
            }
            for index, item in enumerate(ranked, 1)
        }
        return self.plan(
            payload, case_id=state.case_id,
            round_id=state.round_id if round_id is None else round_id,
            input_state_id=state.state_id, output_dir=output_dir,
            hypothesis_mapping=hypothesis_mapping,
        )

    def plan(self, input_payload, *, case_id, output_dir, round_id=0, input_state_id=None,
             hypothesis_mapping=None):
        if not isinstance(case_id, str) or not case_id.strip() or type(round_id) is not int or round_id < 0:
            raise ValueError("Planning requires a case ID and nonnegative round ID")
        if output_dir is None:
            raise ValueError("Stage 2 requires output_dir to preserve every raw output")
        if isinstance(input_payload, PlanningContext):
            input_payload = input_payload.to_dict()
        payload = validate_planning_input(input_payload)
        prompt_bytes = self.prompt_path.read_bytes()
        messages = [{"role": "system", "content": prompt_bytes.decode("utf-8")},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False, allow_nan=False)}]
        base_messages = _json_copy(messages)
        invocation_id = uuid.uuid4().hex
        root = Path(output_dir) / "planning"
        invocation_dir = root / "round_{0:03d}".format(round_id) / ("invocation_" + invocation_id)
        invocation_dir.mkdir(parents=True, exist_ok=False)
        attempts, parsed, report = [], None, {"valid": False, "errors": ["No generation returned"]}
        generation_config = {"max_new_tokens": self.max_new_tokens}

        def reject_duplicates(pairs):
            obj = {}
            for key, value in pairs:
                if key in obj:
                    raise ValueError("Duplicate JSON key: {0}".format(key))
                obj[key] = value
            return obj

        def reject_constant(value):
            raise ValueError("Invalid JSON constant: {0}".format(value))

        for number in range(1, self.max_attempts + 1):
            attempt_dir = invocation_dir / "attempt_{0:02d}".format(number)
            attempt_dir.mkdir(exist_ok=False)
            request_id = str(uuid.uuid4())
            metadata = {
                "case_id": case_id, "round_id": round_id, "input_state_id": input_state_id,
                "invocation_id": invocation_id, "attempt": number, "request_id": request_id,
                "primary_magnification_policy": self.magnification_contract,
                "prompt_path": str(self.prompt_path),
                "morphology_clue_count": self.morphology_clue_count,
                "prompt_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
                "messages_sha256": hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode("utf-8")).hexdigest(),
                "started_at": datetime.now(timezone.utc).isoformat(),
                "model_id": None, "model_version": None, "finish_reason": None, "usage": None,
                "generation_config": generation_config, "generation_policy": getattr(self.backend,"generation_policy",None), "status": "started",
                "synthetic_stub": bool(getattr(self.backend, "synthetic_stub", False)),
            }
            _write_planning_json(attempt_dir / "request.json", {
                "messages": messages, "input": payload,
                "generation_config": generation_config, "request_id": request_id,
                "case_id": case_id, "round_id": round_id, "input_state_id": input_state_id,
            })
            started, parsed = time.monotonic(), None
            try:
                completion = self.backend.generate(
                    messages=_json_copy(messages), request_id=request_id,
                    artifact_dir=attempt_dir, generation_config=dict(generation_config),
                )
                if not isinstance(completion, RawPlanningCompletion):
                    raise TypeError("Planning backend must return raw text, not a repaired plan object")
                raw_bytes = completion.raw_text.encode("utf-8")
                raw_path = attempt_dir / "model_output.txt"
                if raw_path.exists():
                    if raw_path.read_bytes() != raw_bytes:
                        raise OSError("Saved raw output differs from backend text")
                else:
                    with raw_path.open("xb") as handle:
                        handle.write(raw_bytes)
                metadata.update(model_id=completion.model_id, model_version=completion.model_version,
                                finish_reason=completion.finish_reason, usage=completion.usage,
                                response_metadata=dict(completion.metadata), answer_span=completion.answer_span)
                if completion.finish_reason in ("length", "error", "content_filter"):
                    raise ValueError("Model generation did not finish normally: " + completion.finish_reason)
                # Full raw text is already durable before answer-field selection.
                answer = completion.answer()
                parsed = json.loads(answer, object_pairs_hook=reject_duplicates, parse_constant=reject_constant)
                _write_planning_json(attempt_dir / "parsed_plan.json", parsed)
                if not isinstance(parsed, Mapping):
                    raise ValueError("Expected a JSON object for the planning result")
                report = planning_report(parsed, self.magnification_contract)
                _write_planning_json(attempt_dir / "normalized_plan.json", parsed)
                metadata["status"] = "ready_for_retrieval"
            except OSError:
                metadata["status"] = "persistence_failed"
                raise
            except L1ValidationError:raise
            except Exception as exc:
                report = {"valid": False, "validation_performed": False, "errors": [str(exc)], "warnings": []}
                metadata["status"] = "parse_or_backend_failed"
            finally:
                metadata.update(finished_at=datetime.now(timezone.utc).isoformat(),
                                latency_ms=int((time.monotonic() - started) * 1000))
                for filename in ("model_output.txt", "response.body"):
                    path = attempt_dir / filename
                    if path.exists():
                        metadata[filename + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                metadata["raw_transport_available"] = (attempt_dir / "response.body").exists()
                _write_planning_json(attempt_dir / "metadata.json", metadata)
            _write_planning_json(attempt_dir / "validation.json", report)
            attempts.append({"attempt": number, "artifact_dir": str(attempt_dir), "status": metadata["status"]})
            with (root / "invocations.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(dict(metadata, artifact_dir=str(attempt_dir)), ensure_ascii=False, allow_nan=False) + "\n")
            if report["valid"]:
                break
            # Only the immediately preceding durable failure informs the retry.
            if metadata["finish_reason"] == "length":
                feedback = ("Previous finish_reason=length: output did not finish normally. "
                            "Shorten natural-language fields and remove repetition; retain all required "
                            "fields requested by the system prompt.")
            else:
                feedback = "Previous attempt errors:\n" + "\n".join(
                    "- " + error for error in report["errors"])
            messages = _json_copy(base_messages) + [{
                "role": "user", "content": feedback +
                "\nReturn a complete replacement as one strict JSON object, not a partial patch."
            }]
        result = Stage2PlanningResult(
            case_id, round_id, input_state_id, invocation_id,
            "ready_for_retrieval" if report["valid"] else "failed",
            parsed if isinstance(parsed, Mapping) else None, report, tuple(attempts),
            dict(hypothesis_mapping or {
                row["id"] if "id" in row else "H{0}".format(index): {
                    "stable_hypothesis_id": None,
                    "diagnosis": row["diagnosis"],
                }
                for index, row in enumerate(payload["hypotheses"], 1)
            }),
        )
        _write_planning_json(invocation_dir / "result.json", result.to_dict())
        return result


DifferentialPlanningStage = PlanningAgent
