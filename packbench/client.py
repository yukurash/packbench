"""Minimal OpenAI-compatible chat client for Sakura AI Engine (httpx only).

- Every attempt goes through the ledger first; over the cap nothing is sent.
- 429 and 5xx are retried with Retry-After or exponential backoff. Timeouts are not
  retried: they usually mean the ~5 minute processing limit, and a retry would burn
  another request for the same result.
- Calls are spaced by at least `min_interval` seconds (parallel calls caused 429s
  for other users).
- The token is only ever put in the Authorization header. It is never logged,
  returned or stored.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import httpx

from . import config
from .ledger import Ledger


@dataclass
class ChatResult:
    error_kind: str  # ok / empty_200 / http_4xx / 429 / 5xx / timeout / network
    status: int | None = None
    content: str = ""
    reasoning: str = ""
    finish_reason: str | None = None
    usage: dict = field(default_factory=dict)
    elapsed: float = 0.0
    attempts: int = 0
    error: str = ""
    model: str = ""

    @property
    def ok(self) -> bool:
        return self.error_kind == "ok"

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def _retry_after(resp: httpx.Response, attempt: int, base: float, cap: float) -> float:
    value = resp.headers.get("retry-after")
    if value:
        try:
            return min(float(value), cap)
        except ValueError:
            pass
    return min(base * (2 ** attempt), cap)


class Client:
    def __init__(
        self,
        token: str | None = None,
        *,
        base_url: str = config.BASE_URL,
        ledger: Ledger | None = None,
        timeout: float = 330.0,
        min_interval: float = 2.0,
        max_retries: int = 5,
        backoff: float = 5.0,
        backoff_cap: float = 60.0,
        transport: httpx.BaseTransport | None = None,
        sleep=time.sleep,
        clock=time.monotonic,
    ):
        token = token or config.token()
        if not token:
            raise RuntimeError(f"{config.TOKEN_ENV} is not set")
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            timeout=httpx.Timeout(timeout, connect=20.0),
            transport=transport,
        )
        self.ledger = ledger or Ledger(config.paths().ledger, config.max_requests())
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.backoff = backoff
        self.backoff_cap = backoff_cap
        self._sleep = sleep
        self._clock = clock
        self._last = None

    def __repr__(self) -> str:  # never show the token
        return f"Client(base_url={self._http.base_url!s})"

    def _space(self) -> None:
        if self._last is not None:
            wait = self.min_interval - (self._clock() - self._last)
            if wait > 0:
                self._sleep(wait)
        self._last = self._clock()

    def models(self) -> list[str]:
        resp = self._http.get("/models")
        resp.raise_for_status()
        return sorted(m.get("id", "") for m in resp.json().get("data", []))

    def chat(
        self,
        model: str,
        messages: list[dict],
        *,
        max_tokens: int | None = None,
        response_format: dict | None = None,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        phase: str = "",
        note: str = "",
    ) -> ChatResult:
        payload: dict = {"model": model, "messages": messages}
        for key, value in (("max_tokens", max_tokens), ("response_format", response_format),
                           ("temperature", temperature), ("reasoning_effort", reasoning_effort)):
            if value is not None:
                payload[key] = value

        result = ChatResult(error_kind="network", model=model)
        for attempt in range(self.max_retries + 1):
            rid = self.ledger.reserve(model, phase, note)
            self._space()
            start = self._clock()
            result.attempts = attempt + 1
            try:
                resp = self._http.post("/chat/completions", json=payload)
            except httpx.TimeoutException as exc:
                result.error_kind, result.error = "timeout", type(exc).__name__
                result.elapsed = self._clock() - start
                self.ledger.done(rid, error_kind="timeout", elapsed=round(result.elapsed, 2))
                return result
            except httpx.HTTPError as exc:
                result.error_kind, result.error = "network", type(exc).__name__
                result.elapsed = self._clock() - start
                self.ledger.done(rid, error_kind="network", elapsed=round(result.elapsed, 2))
                return result

            result.elapsed = self._clock() - start
            result.status = resp.status_code
            if resp.status_code == 429 or resp.status_code >= 500:
                result.error_kind = "429" if resp.status_code == 429 else "5xx"
                result.error = resp.text[:300]
                self.ledger.done(rid, error_kind=result.error_kind, status=resp.status_code,
                                 elapsed=round(result.elapsed, 2))
                if attempt < self.max_retries:
                    self._sleep(_retry_after(resp, attempt, self.backoff, self.backoff_cap))
                    continue
                return result
            if resp.status_code >= 400:
                result.error_kind, result.error = "http_4xx", resp.text[:500]
                self.ledger.done(rid, error_kind="http_4xx", status=resp.status_code,
                                 elapsed=round(result.elapsed, 2))
                return result

            data = resp.json()
            choice = (data.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            result.content = message.get("content") or ""
            result.reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
            result.finish_reason = choice.get("finish_reason")
            result.usage = data.get("usage") or {}
            result.error_kind = "ok" if result.content.strip() else "empty_200"
            self.ledger.done(rid, error_kind=result.error_kind, status=resp.status_code,
                             elapsed=round(result.elapsed, 2), finish_reason=result.finish_reason,
                             prompt_tokens=result.usage.get("prompt_tokens"),
                             completion_tokens=result.usage.get("completion_tokens"))
            return result
        return result
