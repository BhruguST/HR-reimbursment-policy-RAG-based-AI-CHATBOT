"""LLM access via LiteLLM with fixed temperature=0, automatic 429 retry/backoff,
exact token usage, and non-blocking Langfuse v2 REST trace cross-checking.
"""
import os
import threading
import time
import uuid
from datetime import datetime, timezone

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import httpx

try:
    import litellm
    litellm.suppress_debug_info = True
    litellm.drop_params = True
except ImportError:
    litellm = None

from . import config


def _send_langfuse_trace(model: str, system: str, user: str, output: str, in_tok: int, out_tok: int, start_iso: str, end_iso: str):
    pk = os.environ.get("LANGFUSE_PUBLIC_KEY")
    sk = os.environ.get("LANGFUSE_SECRET_KEY")
    host = os.environ.get("LANGFUSE_HOST", "http://localhost:3001").rstrip("/")
    if not (pk and sk):
        return
    tid = str(uuid.uuid4())
    gid = str(uuid.uuid4())
    payload = {
        "batch": [
            {
                "id": str(uuid.uuid4()),
                "type": "trace-create",
                "timestamp": end_iso,
                "body": {"id": tid, "name": "hr-assistant-llm", "input": user[:1500], "output": output[:1500]},
            },
            {
                "id": str(uuid.uuid4()),
                "type": "generation-create",
                "timestamp": end_iso,
                "body": {
                    "id": gid,
                    "traceId": tid,
                    "name": model,
                    "model": model,
                    "startTime": start_iso,
                    "endTime": end_iso,
                    "input": [{"role": "system", "content": system[:800]}, {"role": "user", "content": user[:1500]}],
                    "output": output[:1500],
                    "usage": {"input": in_tok, "output": out_tok, "total": in_tok + out_tok, "unit": "TOKENS"},
                },
            },
        ]
    }
    try:
        httpx.post(f"{host}/api/public/ingestion", auth=(pk, sk), json=payload, timeout=3.0)
    except Exception:
        pass


def _complete_groq_http(
    model: str,
    system: str,
    user: str,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str | None,
) -> tuple[str, int, int]:
    """Direct OpenAI-compatible HTTP call to Groq (used in lightweight serverless builds without litellm)."""
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured in environment variables.")
    groq_model = model.split("/", 1)[1] if model.startswith("groq/") else model
    body: dict = {
        "model": groq_model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    resp = httpx.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=body,
        timeout=45.0,
    )
    if resp.status_code == 429:
        raise RuntimeError("RATE_LIMIT_429")
    if resp.status_code == 400 and reasoning_effort is not None:
        body.pop("reasoning_effort", None)
        resp = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=body,
            timeout=45.0,
        )
    resp.raise_for_status()
    data = resp.json()
    text = (data["choices"][0]["message"].get("content") or "").strip()
    usage = data.get("usage") or {}
    in_tok = int(usage.get("prompt_tokens") or (config.count_tokens(system) + config.count_tokens(user)))
    out_tok = int(usage.get("completion_tokens") or config.count_tokens(text))
    return text, in_tok, out_tok


def complete(
    model: str,
    system: str,
    user: str,
    max_tokens: int = 512,
    temperature: float = 0.0,
    retries: int = 5,
    reasoning_effort: str | None = None,
) -> tuple[str, int, int]:
    delay = 3.0
    last_err = None
    for attempt in range(retries):
        try:
            start_iso = datetime.now(timezone.utc).isoformat()
            if litellm is not None:
                kwargs = {
                    "model": model,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "timeout": 45,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                }
                if reasoning_effort is not None:
                    kwargs["reasoning_effort"] = reasoning_effort
                resp = litellm.completion(**kwargs)
                text = (resp.choices[0].message.content or "").strip()
                usage = getattr(resp, "usage", None)
                in_tok = int(getattr(usage, "prompt_tokens", 0) or (config.count_tokens(system) + config.count_tokens(user)))
                out_tok = int(getattr(usage, "completion_tokens", 0) or config.count_tokens(text))
            else:
                text, in_tok, out_tok = _complete_groq_http(
                    model, system, user, max_tokens=max_tokens, temperature=temperature, reasoning_effort=reasoning_effort
                )
            end_iso = datetime.now(timezone.utc).isoformat()
            if os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
                threading.Thread(
                    target=_send_langfuse_trace,
                    args=(model, system, user, text, in_tok, out_tok, start_iso, end_iso),
                    daemon=True,
                ).start()
            return text, in_tok, out_tok
        except Exception as e:
            is_rl = (litellm is not None and isinstance(e, litellm.RateLimitError)) or str(e) == "RATE_LIMIT_429"
            if not is_rl:
                raise
            last_err = e
            if attempt == retries - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 30.0)
    raise last_err
