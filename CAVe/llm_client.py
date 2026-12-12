#!/usr/bin/env python3
"""Minimal OpenAI-compatible chat client with disk caching and run accounting.

The client only uses the standard library so that it can run wherever the
data pipeline runs. Every call is recorded (prompt tokens, completion tokens,
latency, retries) so that the reported cost can be reconstructed from the
cache instead of being estimated.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Sequence

import config


class LLMError(RuntimeError):
    pass


class BudgetExceeded(LLMError):
    """Raised before a call that would push the estimated spend over the cap."""


class ChatClient:
    def __init__(
        self,
        api_base: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        cache_dir: Path | None = None,
        concurrency: int | None = None,
    ) -> None:
        self.api_base = (api_base or config.API_BASE).rstrip("/")
        self.api_key = api_key or config.API_KEY
        self.model = model or config.MODEL_ID
        self.cache_dir = cache_dir or (config.RESULT_DIR / "llm_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.concurrency = concurrency or config.CONCURRENCY
        self._lock = threading.Lock()
        self.stats: dict[str, Any] = {
            "calls": 0,
            "cache_hits": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_s": 0.0,
            "errors": 0,
            "empty_responses": 0,
            "reasoning_tokens": 0,
            "estimated_cost_cny": 0.0,
        }

    # ------------------------------------------------------------------ cache
    def _cache_path(self, payload: dict[str, Any]) -> Path:
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]
        return self.cache_dir / f"{digest}.json"

    def _record(self, **deltas: float) -> None:
        with self._lock:
            for key, value in deltas.items():
                self.stats[key] = self.stats.get(key, 0) + value

    def _check_budget(self) -> None:
        if not config.MAX_SPEND:
            return
        if self.stats["estimated_cost_cny"] >= config.MAX_SPEND:
            raise BudgetExceeded(
                f"Estimated spend {self.stats['estimated_cost_cny']:.2f} CNY has reached "
                f"the cap of {config.MAX_SPEND:.2f} CNY; stopping before the next call."
            )

    # ------------------------------------------------------------------ call
    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=config.REQUEST_TIMEOUT) as response:
            return json.loads(response.read().decode("utf-8"))

    def chat(self, messages: Sequence[dict[str, str]], **overrides: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": config.TEMPERATURE,
            "max_tokens": config.MAX_OUTPUT_TOKENS,
        }
        # Thinking mode is on by default on the backbone and dominates both
        # cost and latency, so it is set explicitly on every call.
        if config.THINKING:
            payload["thinking"] = {"type": config.THINKING}
        if config.THINKING != "disabled" and config.REASONING_EFFORT:
            payload["reasoning_effort"] = config.REASONING_EFFORT
        payload.update(overrides)

        cache_path = self._cache_path(payload)
        if cache_path.exists():
            self._record(cache_hits=1)
            return json.loads(cache_path.read_text(encoding="utf-8"))

        self._check_budget()
        if not self.api_key:
            raise LLMError(
                "CAVE_API_KEY is not set. Export the backbone credentials before "
                "running any LLM-based method."
            )

        last_error: Exception | None = None
        for attempt in range(config.RETRY_ATTEMPTS):
            started = time.time()
            try:
                response = self._post(payload)
                elapsed = time.time() - started
                usage = response.get("usage") or {}
                cost = (
                    usage.get("prompt_tokens", 0) * config.PRICE_INPUT_PER_M
                    + usage.get("completion_tokens", 0) * config.PRICE_OUTPUT_PER_M
                ) / 1_000_000
                self._record(
                    calls=1,
                    latency_s=elapsed,
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                    total_tokens=usage.get("total_tokens", 0),
                    estimated_cost_cny=cost,
                    reasoning_tokens=(
                        (usage.get("completion_tokens_details") or {}).get(
                            "reasoning_tokens", 0
                        )
                    ),
                )
                choice = (response.get("choices") or [{}])[0]
                if not str((choice.get("message") or {}).get("content") or "").strip():
                    # The answer never left the reasoning trace, which is a
                    # failed call rather than an empty prediction.
                    self._record(empty_responses=1)
                cache_path.write_text(
                    json.dumps(response, ensure_ascii=False), encoding="utf-8"
                )
                return response
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
                last_error = exc
                self._record(errors=1)
                time.sleep(config.RETRY_BACKOFF * (2 ** attempt))
        raise LLMError(f"LLM call failed after {config.RETRY_ATTEMPTS} attempts: {last_error}")

    def complete(self, prompt: str, system: str | None = None, **overrides: Any) -> str:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        response = self.chat(messages, **overrides)
        return response["choices"][0]["message"]["content"]

    # ------------------------------------------------------------------ batch
    def map(
        self,
        fn: Callable[[Any], Any],
        items: Sequence[Any],
        workers: int | None = None,
    ) -> list[Any]:
        workers = workers or self.concurrency
        if workers <= 1:
            return [fn(item) for item in items]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(fn, items))

    def report(self) -> dict[str, Any]:
        with self._lock:
            stats = dict(self.stats)
        calls = stats["calls"] or 0
        stats["mean_latency_s"] = round(stats["latency_s"] / calls, 2) if calls else 0.0
        stats["latency_s"] = round(stats["latency_s"], 2)
        stats["estimated_cost_cny"] = round(stats.get("estimated_cost_cny", 0.0), 3)
        return stats


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from a model response."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1] if "```" in text[3:] else text[3:]
        text = text.lstrip("json").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise
