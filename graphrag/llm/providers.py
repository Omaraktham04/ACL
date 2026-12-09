"""One call interface for every language model in models.yaml.

Hosted providers (Groq, OpenRouter, Hugging Face router, Ollama) all expose an
OpenAI-compatible chat endpoint, so a single client covers them.  ``local``
models are GGUF files run in-process with llama-cpp-python.

Any failure (missing key, network error, bad model id, missing GGUF file) is
returned as ``ok=False`` with ``error="API connection error"``; the technical
reason is kept in ``detail`` for the log only, never shown in the interface.
"""
from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import asdict, dataclass

from ..config import ROOT, ModelSpec, load_env

API_ERROR = "API connection error"

BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "huggingface": "https://router.huggingface.co/v1",
    "ollama": "http://localhost:11434/v1",
}
KEY_ENV = {
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "huggingface": "HF_TOKEN",
    "ollama": None,
}

_THINK = re.compile(r"<think>.*?</think>|</?think>", re.S)   # also a stray opening or closing tag


@dataclass
class LLMResult:
    model_id: str
    ok: bool
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    error: str = ""
    detail: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def has_credentials(spec: ModelSpec) -> bool:
    load_env()
    if spec.provider == "local":
        return _gguf_path(spec).is_file()
    env = KEY_ENV.get(spec.provider)
    return env is None or bool(os.environ.get(env))


def _gguf_path(spec: ModelSpec):
    from pathlib import Path

    p = Path(spec.model)
    return p if p.is_absolute() else ROOT / p


# ---------------------------------------------------------------------------
# local GGUF models (llama-cpp-python), loaded once per process
# ---------------------------------------------------------------------------
_LOCAL: dict[str, object] = {}
_LOCAL_LOCK = threading.Lock()


def _local_model(spec: ModelSpec):
    path = _gguf_path(spec)
    key = str(path)
    with _LOCAL_LOCK:
        if key not in _LOCAL:
            if not path.is_file():
                raise FileNotFoundError(f"GGUF file not found: {path}")
            from llama_cpp import Llama  # optional dependency

            _LOCAL[key] = Llama(model_path=key, n_ctx=int(spec.extra.get("n_ctx", 4096)),
                                n_threads=max(1, (os.cpu_count() or 2)), seed=0, verbose=False)
        return _LOCAL[key]


def _chat_local(spec: ModelSpec, messages, max_tokens, temperature):
    llm = _local_model(spec)
    msgs = [dict(m) for m in messages]
    if spec.extra.get("no_think") and msgs and msgs[-1]["role"] == "user":
        msgs[-1]["content"] = msgs[-1]["content"] + " /no_think"
    with _LOCAL_LOCK:  # llama.cpp contexts are not thread-safe
        out = llm.create_chat_completion(messages=msgs, max_tokens=max_tokens, temperature=temperature, seed=0,
                                         repeat_penalty=float(spec.extra.get("repeat_penalty", 1.1)))
    text = out["choices"][0]["message"]["content"] or ""
    usage = out.get("usage") or {}
    return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))


# ---------------------------------------------------------------------------
# OpenAI-compatible hosted providers
# ---------------------------------------------------------------------------
def _chat_openai_compatible(spec: ModelSpec, messages, max_tokens, temperature, timeout):
    from openai import OpenAI

    load_env()
    env = KEY_ENV.get(spec.provider)
    key = os.environ.get(env) if env else "ollama"
    if not key:
        raise RuntimeError(f"{env} is not set")
    base = spec.extra.get("base_url") or BASE_URLS[spec.provider]
    client = OpenAI(api_key=key, base_url=base, timeout=timeout, max_retries=1)
    extra_body = {k: v for k, v in spec.extra.items() if k in ("reasoning_effort", "reasoning_format", "include_reasoning")}
    resp = client.chat.completions.create(model=spec.model, messages=messages, max_tokens=max_tokens,
                                          temperature=temperature, extra_body=extra_body or None)
    text = resp.choices[0].message.content or ""
    usage = resp.usage
    return text, int(getattr(usage, "prompt_tokens", 0) or 0), int(getattr(usage, "completion_tokens", 0) or 0)


def chat(spec: ModelSpec, messages: list[dict], max_tokens: int = 350, temperature: float = 0.0,
         timeout: float = 60.0) -> LLMResult:
    """Send one chat request. Never raises: failures come back as ok=False."""
    t0 = time.perf_counter()
    try:
        if spec.provider == "local":
            text, tin, tout = _chat_local(spec, messages, max_tokens, temperature)
        elif spec.provider in BASE_URLS:
            text, tin, tout = _chat_openai_compatible(spec, messages, max_tokens, temperature, timeout)
        else:
            raise ValueError(f"unknown provider {spec.provider}")
        text = _THINK.sub("", text).strip()
        if not text:
            raise RuntimeError("empty completion")
        return LLMResult(spec.id, True, text, tin, tout, round(time.perf_counter() - t0, 3))
    except Exception as exc:  # noqa: BLE001 - every failure maps to the same UI message
        return LLMResult(spec.id, False, "", 0, 0, round(time.perf_counter() - t0, 3), API_ERROR,
                         f"{type(exc).__name__}: {exc}"[:500])


def list_remote_models(provider: str) -> list[str]:
    """Ask a hosted provider which model ids are live (used by the sidebar)."""
    from openai import OpenAI

    load_env()
    env = KEY_ENV.get(provider)
    key = os.environ.get(env) if env else "ollama"
    if not key:
        return []
    try:
        client = OpenAI(api_key=key, base_url=BASE_URLS[provider], timeout=15, max_retries=0)
        return sorted(m.id for m in client.models.list().data)
    except Exception:  # noqa: BLE001
        return []
