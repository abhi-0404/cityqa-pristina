"""The single generative model, behind a strict per-question budget.

Competition limits (per question): at most 15 model calls and 12,000 generated
tokens, thinking and retries included. We enforce a lower soft cap so a bug can
never push us over, and log every call so the budget can be proven to reviewers.

Backends:
  * LlamaServerBackend: llama.cpp `llama-server` (OpenAI-compatible HTTP API),
    used locally and also works on Kaggle / Ubuntu.
  * MockBackend: deterministic, no model. Used by tests and as the fallback so
    the pipeline always produces a valid submission even if the model is down.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import requests

HARD_MAX_CALLS = 15
HARD_MAX_GEN_TOKENS = 12_000
SOFT_MAX_CALLS = int(os.environ.get("CITYQA_MAX_CALLS", "8"))
SOFT_MAX_GEN_TOKENS = int(os.environ.get("CITYQA_MAX_GEN_TOKENS", "6000"))


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Budget:
    """Tracks calls and generated tokens for one question."""
    qid: str
    max_calls: int = SOFT_MAX_CALLS
    max_gen_tokens: int = SOFT_MAX_GEN_TOKENS
    calls: int = 0
    gen_tokens: int = 0
    log: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.max_calls = min(self.max_calls, HARD_MAX_CALLS)
        self.max_gen_tokens = min(self.max_gen_tokens, HARD_MAX_GEN_TOKENS)

    @property
    def tokens_left(self) -> int:
        return self.max_gen_tokens - self.gen_tokens

    def can_call(self, min_tokens: int = 32) -> bool:
        return self.calls < self.max_calls and self.tokens_left >= min_tokens

    def reserve(self, want_tokens: int) -> int:
        """Called before a model call. Returns the max_tokens to request."""
        if self.calls >= self.max_calls:
            raise BudgetExceeded(f"{self.qid}: call limit {self.max_calls} reached")
        allowed = min(want_tokens, self.tokens_left)
        if allowed < 16:
            raise BudgetExceeded(f"{self.qid}: token budget exhausted")
        self.calls += 1  # a failed call still counts, as the rules say retries count
        return allowed

    def record(self, purpose: str, gen_tokens: int, prompt_tokens: int, seconds: float) -> None:
        self.gen_tokens += gen_tokens
        self.log.append({"qid": self.qid, "call": self.calls, "purpose": purpose,
                         "gen_tokens": gen_tokens, "prompt_tokens": prompt_tokens,
                         "seconds": round(seconds, 3)})


@dataclass
class LLMResult:
    text: str
    data: Any = None  # parsed JSON when a schema was requested
    gen_tokens: int = 0
    prompt_tokens: int = 0


def _strip_think(text: str) -> str:
    # Some chat templates still emit an empty or short think block.
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def parse_json_loose(text: str) -> Any:
    """Parse JSON from model output, tolerating code fences and surrounding prose."""
    t = _strip_think(text)
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t.strip())
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start, end = t.find(open_c), t.rfind(close_c)
        if start != -1 and end > start:
            try:
                return json.loads(t[start:end + 1])
            except json.JSONDecodeError:
                continue
    return None


class Backend:
    name = "base"

    def chat(self, messages: list[dict[str, str]], max_tokens: int,
             schema: dict | None = None, temperature: float = 0.0) -> LLMResult:
        raise NotImplementedError


class LlamaServerBackend(Backend):
    name = "llama-server"

    def __init__(self, base_url: str | None = None, timeout: float | None = None) -> None:
        self.base_url = (base_url or os.environ.get("CITYQA_LLM_URL", "http://127.0.0.1:8080")).rstrip("/")
        # per-call read timeout; run_all.sh raises it on a CPU-only server, where 4 parallel calls are slow
        self.timeout = timeout if timeout is not None else float(os.environ.get("CITYQA_LLM_TIMEOUT", "180"))
        self.session = requests.Session()

    def healthy(self) -> bool:
        try:
            r = self.session.get(f"{self.base_url}/health", timeout=5)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def chat(self, messages, max_tokens, schema=None, temperature=0.0):
        body: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 1.0,
            "seed": 7,
            # Thinking off: Qwen-style templates read enable_thinking, SmolLM3 reads /no_think.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if schema is not None:
            # llama-server compiles this into a grammar, so the output always matches the schema.
            body["json_schema"] = schema
        r = self.session.post(f"{self.base_url}/v1/chat/completions", json=body, timeout=self.timeout)
        r.raise_for_status()
        j = r.json()
        text = j["choices"][0]["message"].get("content") or ""
        usage = j.get("usage") or {}
        return LLMResult(text=_strip_think(text),
                         data=parse_json_loose(text) if schema is not None else None,
                         gen_tokens=int(usage.get("completion_tokens", 0)),
                         prompt_tokens=int(usage.get("prompt_tokens", 0)))


class MockBackend(Backend):
    """Deterministic stand-in: answers with a caller-supplied function or an empty JSON."""
    name = "mock"

    def __init__(self, responder: Callable[[list[dict[str, str]], dict | None], str] | None = None) -> None:
        self.responder = responder

    def chat(self, messages, max_tokens, schema=None, temperature=0.0):
        text = self.responder(messages, schema) if self.responder else "{}"
        n = max(1, len(text) // 4)
        return LLMResult(text=text, data=parse_json_loose(text) if schema is not None else None,
                         gen_tokens=min(n, max_tokens), prompt_tokens=sum(len(m["content"]) for m in messages) // 4)


class LLM:
    """Budget-enforcing front door to the one generative model."""

    def __init__(self, backend: Backend, log_path: Path | None = None, system_suffix: str = "") -> None:
        self.backend = backend
        self.log_path = log_path
        self.system_suffix = system_suffix  # e.g. " /no_think" for SmolLM3
        self._lock = threading.Lock()

    def chat(self, budget: Budget, purpose: str, system: str, user: str,
             max_tokens: int = 400, schema: dict | None = None) -> LLMResult:
        messages = [{"role": "system", "content": system + self.system_suffix},
                    {"role": "user", "content": user}]
        attempts = 0
        while True:
            attempts += 1
            allowed = budget.reserve(max_tokens)
            t0 = time.time()
            try:
                res = self.backend.chat(messages, max_tokens=allowed, schema=schema)
                break
            except Exception as exc:
                # The server may have generated up to `allowed` tokens before failing: count them all.
                budget.record(purpose + ":error", allowed, 0, time.time() - t0)
                self._write(budget.log[-1] | {"error": str(exc)[:200]})
                transient = isinstance(exc, (requests.Timeout, requests.ConnectionError))
                if attempts >= 2 or not transient or not budget.can_call(max(64, max_tokens // 2)):
                    raise
                time.sleep(2)
        gen = res.gen_tokens
        if gen <= 0 and res.text:  # server sent no usage: estimate conservatively (about 3 chars per token)
            gen = max(1, len(res.text) // 3)
        res.gen_tokens = gen
        # Record what was generated; the hard check below catches a server that ignores max_tokens.
        budget.record(purpose, gen, res.prompt_tokens, time.time() - t0)
        self._write(budget.log[-1])
        if budget.gen_tokens > HARD_MAX_GEN_TOKENS:
            raise BudgetExceeded(f"{budget.qid}: generated {budget.gen_tokens} tokens")
        return res

    def _write(self, row: dict[str, Any]) -> None:
        if not self.log_path:
            return
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_llm(kind: str | None = None, log_path: Path | None = None) -> LLM:
    """kind: 'llama' (default) or 'mock'. Falls back to mock when the server is not reachable
    and CITYQA_ALLOW_MOCK=1, so an overnight run never hangs on a dead server."""
    kind = kind or os.environ.get("CITYQA_BACKEND", "llama")
    suffix = os.environ.get("CITYQA_SYSTEM_SUFFIX", "")
    if kind == "mock":
        return LLM(MockBackend(), log_path, suffix)
    be = LlamaServerBackend()
    if not be.healthy() and os.environ.get("CITYQA_ALLOW_MOCK") == "1":
        return LLM(MockBackend(), log_path, suffix)
    return LLM(be, log_path, suffix)
