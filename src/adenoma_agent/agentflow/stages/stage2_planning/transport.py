"""Raw-only Stage 2 LLM transports. No JSON repair or clinical fallback."""

import json
import time
from dataclasses import dataclass, field
from typing import Mapping, Optional, Tuple

import requests


DEEPSEEK_GENERATION_POLICY = {"version": "agentflow_deepseek_configurable_thinking_v2", "thinking": {"type": "disabled"}, "reasoning_effort": None}


class PlanningTransportError(RuntimeError):
    pass


@dataclass(frozen=True)
class RawPlanningCompletion:
    raw_text: str
    answer_span: Optional[Tuple[int, int]] = None
    model_id: Optional[str] = None
    model_version: Optional[str] = None
    finish_reason: Optional[str] = None
    usage: Optional[Mapping] = None
    metadata: Mapping = field(default_factory=dict)

    def answer(self):
        if not isinstance(self.raw_text, str):
            raise PlanningTransportError("Model output must be text")
        if self.answer_span is None:
            return self.raw_text
        start, end = self.answer_span
        if any(type(x) is not int for x in (start, end)) or not 0 <= start <= end <= len(self.raw_text):
            raise PlanningTransportError("Invalid explicit answer span")
        return self.raw_text[start:end]


class UnavailablePlanningBackend:
    def generate(self, messages, request_id, artifact_dir, generation_config):
        raise PlanningTransportError("Local DeepSeek Planning backend is not configured")


class DeepSeekAPIPlanningBackend:
    """Call the official DeepSeek OpenAI-compatible chat completions API.

    The API response is converted to the same raw-only ``RawPlanningCompletion``
    contract used by the local planning service. The model text is never
    normalized or repaired; the complete HTTP response is persisted by the
    caller in ``response.body`` and the selected message content is persisted
    as ``model_output.txt``.
    """

    def __init__(self, api_key=None, api_key_file=None,
                 endpoint="https://api.deepseek.com/chat/completions",
                 model="deepseek-flash", timeout_seconds=180, session=None,
                 temperature=0.0, json_mode=True, thinking_type="disabled",
                 reasoning_effort=None):
        if api_key_file:
            try:
                with open(str(api_key_file), "r", encoding="utf-8") as handle:
                    api_key = handle.read()
            except OSError as exc:
                raise ValueError("Unable to read DeepSeek API key file: {0}".format(exc)) from exc
        # The key is deliberately accepted only as an explicit value or file;
        # it is never taken from an environment variable or persisted in an
        # artifact.
        self.api_key = str(api_key or "").strip()
        self.endpoint = str(endpoint)
        self.model = str(model)
        self.timeout_seconds = float(timeout_seconds)
        self.session = session or requests.Session()
        self.temperature = float(temperature)
        self.json_mode = bool(json_mode)
        if thinking_type not in (None, 'disabled', 'enabled'):
            raise ValueError('thinking_type must be enabled or disabled')
        if thinking_type == 'enabled' and reasoning_effort not in (None, 'low', 'high', 'max'):
            raise ValueError('Unsupported thinking reasoning_effort')
        self.thinking_type = thinking_type or 'disabled'
        self.reasoning_effort = (reasoning_effort or 'high') if self.thinking_type == 'enabled' else None
        if not self.endpoint.startswith(("http://", "https://")) or self.timeout_seconds <= 0:
            raise ValueError("DeepSeek API requires an HTTP endpoint and positive timeout")
        if not self.model.strip():
            raise ValueError("DeepSeek API requires a model name")

    @property
    def generation_policy(self):
        return dict(version=DEEPSEEK_GENERATION_POLICY['version'], thinking={'type': self.thinking_type},
                    reasoning_effort=self.reasoning_effort if self.thinking_type == 'enabled' else None)

    def generate(self, messages, request_id, artifact_dir, generation_config):
        if not self.api_key:
            raise PlanningTransportError(
                "DeepSeek API key is missing; provide api_key_file or api_key"
            )
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": generation_config["max_new_tokens"],
            "stream": False,
        }
        # DeepSeek's reasoning endpoint may reject sampling controls; the
        # standard chat endpoint accepts temperature and remains deterministic
        # here because the default is 0.0.
        if self.thinking_type == "disabled" and self.model != "deepseek-reasoner":
            body["temperature"] = self.temperature
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        body["thinking"] = {"type": self.thinking_type}
        if self.thinking_type == "enabled":
            body["reasoning_effort"] = self.reasoning_effort or "high"
        # Audit only the exact transmitted JSON body; never persist headers or credentials.
        with (artifact_dir / "http_request.json").open("x", encoding="utf-8") as handle:
            json.dump({"endpoint": self.endpoint, "body": body, "policy": self.generation_policy}, handle, ensure_ascii=False, indent=2)
        started = time.monotonic()
        headers = {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
            "X-Client-Request-Id": str(request_id),
        }
        response = None
        response_bytes = b""
        try:
            response = self.session.post(
                self.endpoint, json=body, headers=headers,
                timeout=self.timeout_seconds, stream=True,
            )
            chunks = []
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    chunks.append(chunk)
            response_bytes = b"".join(chunks)
            with (artifact_dir / "response.body").open("xb") as handle:
                handle.write(response_bytes)
                handle.flush()
            response.raise_for_status()
        except requests.RequestException as exc:
            raise PlanningTransportError("DeepSeek API request failed: {0}".format(exc)) from exc
        except OSError:
            raise
        except Exception as exc:
            raise PlanningTransportError("DeepSeek API response failed: {0}".format(exc)) from exc
        finally:
            (artifact_dir / "http_timing.json").write_text(json.dumps({"elapsed_seconds": time.monotonic()-started}), encoding="utf-8")
            close = getattr(response, "close", None)
            if callable(close):
                close()

        try:
            envelope = json.loads(response_bytes.decode("utf-8"))
            choice = envelope["choices"][0]
            message = choice["message"]
            raw_text = message.get("content")
            if not isinstance(raw_text, str):
                raise ValueError("DeepSeek API response has no textual choices[0].message.content")
            finish_reason = choice.get("finish_reason")
            usage = envelope.get("usage")
            model_id = envelope.get("model", self.model)
            reasoning = message.get("reasoning_content")
            metadata = {
                "provider": "deepseek_api",
                "request_id": request_id,
                "reasoning_content_present": isinstance(reasoning, str) and bool(reasoning),
                "response_id": envelope.get("id"),
            }
            if isinstance(reasoning, str):
                metadata["reasoning_content"] = reasoning
            return RawPlanningCompletion(
                raw_text=raw_text, answer_span=(0, len(raw_text)),
                model_id=model_id, model_version=model_id,
                finish_reason=finish_reason, usage=usage, metadata=metadata,
            )
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise PlanningTransportError(
                "DeepSeek API returned an invalid chat completion: {0}".format(exc)
            ) from exc


class HttpPlanningBackend:
    """Consumes /planning, never the normalized legacy Chief /predict route."""

    def __init__(self, endpoint, timeout_seconds=180, session=None):
        if not str(endpoint).startswith(("http://", "https://")) or timeout_seconds <= 0:
            raise ValueError("Planning requires an HTTP endpoint and positive timeout")
        self.endpoint = str(endpoint)
        self.timeout_seconds = float(timeout_seconds)
        self.session = session or requests.Session()

    def generate(self, messages, request_id, artifact_dir, generation_config):
        body = {
            "request_id": request_id, "messages": messages,
            "max_new_tokens": generation_config["max_new_tokens"],
        }
        response_bytes = bytearray()
        response = None
        try:
            response = self.session.post(
                self.endpoint, json=body, timeout=self.timeout_seconds, stream=True,
            )
            # Preserve received bytes even when the body is partial or HTTP
            # status is unsuccessful. Decoding and field extraction come later.
            with (artifact_dir / "response.body").open("xb") as handle:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        handle.write(chunk)
                        handle.flush()
                        response_bytes.extend(chunk)
            envelope = json.loads(bytes(response_bytes).decode("utf-8"))
            if isinstance(envelope, dict) and isinstance(envelope.get("raw_text"), str):
                (artifact_dir / "model_output.txt").write_bytes(envelope["raw_text"].encode("utf-8"))
            response.raise_for_status()
        except requests.RequestException as exc:
            raise PlanningTransportError("Planning HTTP request failed: {0}".format(exc)) from exc
        except OSError:
            raise  # Persistence errors must not trigger another generation.
        except Exception as exc:
            raise PlanningTransportError("Planning HTTP response failed: {0}".format(exc)) from exc
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()
        if (
            not isinstance(envelope, dict)
            or envelope.get("service_contract") != "planning_raw_v1"
            or envelope.get("normalization_applied") is not False
            or envelope.get("fallback_used") is not False
            or not isinstance(envelope.get("raw_text"), str)
        ):
            raise PlanningTransportError("Endpoint did not return the raw-only Planning contract")
        if envelope.get("generation_error"):
            raise PlanningTransportError(str(envelope["generation_error"]))
        span = envelope.get("answer_span")
        if span is not None and (not isinstance(span, list) or len(span) != 2):
            raise PlanningTransportError("Endpoint returned an invalid answer span")
        completion = RawPlanningCompletion(
            envelope["raw_text"], tuple(span) if span is not None else None,
            envelope.get("model_id"), envelope.get("model_version"),
            envelope.get("finish_reason"), envelope.get("usage"),
            {"service_contract": envelope["service_contract"],
             "answer_derivation": envelope.get("answer_derivation"),
             "server_artifact_id": envelope.get("server_artifact_id")},
        )
        answer = completion.answer()
        if envelope.get("answer_text") is not None and envelope["answer_text"] != answer:
            raise PlanningTransportError("Answer text was modified instead of referencing raw output")
        return completion
