"""Loopback-only Ollama client with schema-constrained output and telemetry.

Telemetry never contains prompt or response text.
"""
import json
import os
import time
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from local_model import NoRedirect

PROJECT = "supervised-multi-agent-workflow"
MAX_RESPONSE = 262144


class LLMError(Exception):
    """A model call failed. `kind` is safe to log."""

    def __init__(self, kind, detail=""):
        super().__init__(f"{kind}: {detail}" if detail else kind)
        self.kind = kind


def events_path():
    return Path(os.environ.get("LLM_EVENTS_PATH")
                or Path(__file__).with_name("runs") / "llm_events.jsonl")


def log_event(model, status, error_type, latency_ms, tokens_in, tokens_out,
              request_id, attempt_id):
    event = {"ts": datetime.now(timezone.utc).isoformat(), "project": PROJECT,
             "request_id": request_id, "attempt_id": attempt_id, "team": None,
             "provider": "ollama", "model": model, "status": status,
             "error_type": error_type, "latency_ms": round(latency_ms, 1),
             "input_tokens": tokens_in, "output_tokens": tokens_out,
             "token_basis": "measured" if tokens_in is not None else "unavailable",
             "cost_usd": None, "cost_basis": "unavailable", "failover": False}
    try:
        path = events_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")
    except OSError:
        pass  # Telemetry must never break a request.


class OllamaLLM:
    def __init__(self, url=None, model=None, timeout=None, num_ctx=4096):
        self.url = (url or os.environ.get("OLLAMA_URL") or "http://127.0.0.1:11434").rstrip("/")
        parts = urlsplit(self.url)
        if (parts.scheme != "http" or parts.hostname not in {"127.0.0.1", "::1"}
                or parts.username or parts.password or parts.query or parts.fragment or parts.path):
            raise ValueError("OLLAMA_URL must be a numeric-loopback http URL without a path")
        self.model = model or os.environ.get("OLLAMA_MODEL") or "qwen3:4b"
        self.timeout = float(timeout or os.environ.get("OLLAMA_TIMEOUT") or 120)
        self.num_ctx = num_ctx
        self.calls = []  # per-instance metrics, no text

    def generate(self, system, user, schema, num_predict=300, request_id=None):
        """Return an instance of the pydantic model `schema`, or raise LLMError."""
        if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
            raise TypeError("schema must be a pydantic model class")
        body = json.dumps({
            "model": self.model, "stream": False, "think": False,
            "format": schema.model_json_schema(),
            "options": {"num_ctx": self.num_ctx, "temperature": 0, "seed": 7,
                        "num_predict": num_predict},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}).encode()
        opener = build_opener(ProxyHandler({}), NoRedirect())
        started, tokens_in, tokens_out, kind, detail = time.perf_counter(), None, None, None, ""
        try:
            req = Request(self.url + "/api/chat", data=body,
                          headers={"Content-Type": "application/json"})
            with opener.open(req, timeout=self.timeout) as response:
                payload = json.loads(response.read(MAX_RESPONSE))
            tokens_in, tokens_out = payload.get("prompt_eval_count"), payload.get("eval_count")
            return schema.model_validate_json(payload["message"]["content"])
        except ValidationError as exc:
            kind, detail = "schema_violation", "; ".join(
                f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:3])
        except TimeoutError:
            kind = "timeout"
        except (OSError, HTTPException) as exc:  # HTTPException: response cut off mid-body
            kind, detail = "transport_error", type(exc).__name__
        except (ValueError, KeyError, TypeError) as exc:
            kind, detail = "invalid_response", type(exc).__name__
        finally:
            latency = (time.perf_counter() - started) * 1000
            attempt = uuid4().hex
            self.calls.append({"latency_ms": latency, "input_tokens": tokens_in,
                               "output_tokens": tokens_out, "error": kind})
            log_event(self.model, "error" if kind else "ok", kind, latency,
                      tokens_in, tokens_out, request_id or attempt, attempt)
        raise LLMError(kind, detail)
