"""Raw HTTP transport for the Stage 3 retrieval compiler."""
import json
from pathlib import Path

import requests

from .compiler import RawRetrievalCompletion, RetrievalCompilationError


class HttpRetrievalCompilerBackend(object):
    def __init__(self, endpoint, timeout_seconds=180, session=None):
        if not str(endpoint).startswith(("http://", "https://")) or timeout_seconds <= 0:
            raise ValueError("Retrieval compiler requires an HTTP endpoint and positive timeout")
        self.endpoint = str(endpoint)
        self.timeout_seconds = float(timeout_seconds)
        self.session = session or requests.Session()

    def generate(self, messages, request_id, artifact_dir, generation_config):
        response = None
        raw = bytearray()
        try:
            response = self.session.post(
                self.endpoint,
                json={"request_id": request_id, "messages": messages,
                      "max_new_tokens": generation_config["max_new_tokens"]},
                timeout=self.timeout_seconds,
                stream=True,
            )
            response_path = Path(artifact_dir) / "response.body"
            with response_path.open("xb") as handle:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        handle.write(chunk)
                        handle.flush()
                        raw.extend(chunk)
            envelope = json.loads(bytes(raw).decode("utf-8"))
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RetrievalCompilationError("Stage 3 compiler HTTP request failed: {0}".format(exc))
        except OSError:
            raise
        except Exception as exc:
            raise RetrievalCompilationError("Stage 3 compiler HTTP response failed: {0}".format(exc))
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()
        if (not isinstance(envelope, dict)
                or envelope.get("service_contract") != "retrieval_compiler_raw_v1"
                or envelope.get("normalization_applied") is not False
                or not isinstance(envelope.get("raw_text"), str)):
            raise RetrievalCompilationError("Endpoint did not return the raw-only retrieval compiler contract")
        return RawRetrievalCompletion(
            envelope["raw_text"], envelope.get("model_id"), envelope.get("model_version"),
            envelope.get("finish_reason"), envelope,
        )


__all__ = ("HttpRetrievalCompilerBackend",)
