"""Minimal OpenAI-compatible chat client (stdlib only).

Streams so that time-to-first-token is measured, asks for usage in the
final chunk, and classifies failures into the outcome taxonomy."""
from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from .schema import Outcome

_CAPACITY_HINTS = ("maximum context length", "context length", "too long",
                   "exceeds", "max_model_len", "n_ctx", "too many tokens",
                   "input is too long", "prompt is too long")


@dataclass
class Reply:
    outcome: str
    text: str
    ttft_ms: float | None
    latency_ms: float | None
    prompt_tokens: int | None
    completion_tokens: int | None
    http_status: int | None
    error: str | None
    finish_reason: str | None = None


def chat(port: int, system: str, user: str, max_tokens: int = 48,
         timeout: float = 600, model: str = "bench", seed: int = 0,
         extra: dict | None = None) -> Reply:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra:
        body.update(extra)
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")

    t0 = time.perf_counter()
    ttft = None
    chunks: list[str] = []
    usage = None
    finish = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status = r.status
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices") or []:
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                    delta = (ch.get("delta") or {}).get("content")
                    if delta:
                        if ttft is None:
                            ttft = (time.perf_counter() - t0) * 1000
                        chunks.append(delta)
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", "replace")[:600]
        low = msg.lower()
        oc = (Outcome.REJECTED_CAPACITY if e.code == 400 and any(h in low for h in _CAPACITY_HINTS)
              else Outcome.SERVER_ERROR)
        return Reply(oc.value, "", None, _ms(t0), None, None, e.code, msg)
    except (socket.timeout, TimeoutError):
        return Reply(Outcome.TIMEOUT.value, "".join(chunks), ttft, _ms(t0),
                     None, None, None, "timeout")
    except urllib.error.URLError as e:
        if isinstance(getattr(e, "reason", None), (socket.timeout, TimeoutError)):
            return Reply(Outcome.TIMEOUT.value, "", None, _ms(t0), None, None, None, "timeout")
        return Reply(Outcome.CONNECTION_ERROR.value, "", None, _ms(t0),
                     None, None, None, str(e.reason)[:300])
    except (ConnectionError, OSError) as e:
        return Reply(Outcome.CONNECTION_ERROR.value, "".join(chunks), ttft,
                     _ms(t0), None, None, None, str(e)[:300])

    text = "".join(chunks)
    pt = usage.get("prompt_tokens") if usage else None
    ct = usage.get("completion_tokens") if usage else None
    return Reply(Outcome.ANSWERED.value, text, ttft, _ms(t0), pt, ct, status, None, finish)


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)


def tokenize_count(port: int, text: str, model: str = "bench",
                   timeout: float = 60) -> int | None:
    """Token count from the server's /tokenize endpoint (llama-server and
    vLLM both expose one, with different payloads). None if unavailable."""
    for body in ({"content": text}, {"model": model, "prompt": text}):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/tokenize",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"},
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                obj = json.loads(r.read().decode("utf-8", "replace"))
        except Exception:
            continue
        if isinstance(obj.get("count"), int):
            return obj["count"]
        if isinstance(obj.get("tokens"), list):
            return len(obj["tokens"])
    return None
