"""Errors, retries and fallback models.

Retry what can succeed later (rate limits, overload, 5xx, network). Fail fast on what
cannot (bad request, bad key, missing permission): retrying those only wastes time.
"""

import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from functools import partial

import anthropic
import httpx2 as httpx

log = logging.getLogger(__name__)


class ErrorKind(StrEnum):
    RETRYABLE = "retryable"
    FATAL = "fatal"


_RETRYABLE_TYPES = ("overloaded_error", "api_error", "rate_limit_error", "timeout_error")


def classify(exc: Exception) -> ErrorKind:
    # APIConnectionError includes timeouts; a stream that drops raises the plain transport error.
    if isinstance(exc, anthropic.APIConnectionError | httpx.TransportError):
        return ErrorKind.RETRYABLE
    if isinstance(exc, anthropic.APIStatusError):
        # The monthly spend cap is a 429 too, but it fails until the cap is raised or the month ends.
        if exc.error_code == "enforced_spend_limit_reached":
            return ErrorKind.FATAL
        if (should_retry := exc.response.headers.get("x-should-retry")) in ("true", "false"):
            return ErrorKind.RETRYABLE if should_retry == "true" else ErrorKind.FATAL
        # An error event inside a stream has HTTP status 200, only its type tells what happened.
        if exc.status_code in (408, 409, 429) or exc.status_code >= 500 or exc.type in _RETRYABLE_TYPES:
            return ErrorKind.RETRYABLE
    return ErrorKind.FATAL


def retry_after_seconds(exc: Exception) -> float | None:
    """The server's own wait time from the retry-after header, if it sent one."""
    response = getattr(exc, "response", None)
    value = response.headers.get("retry-after") if response is not None else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 4
    base_delay: float = 1.0
    max_delay: float = 30.0  # of our own backoff; the server's retry-after is never shortened
    max_server_delay: float = 120.0  # a longer retry-after means: give up now (or try the fallback model)
    jitter: float = 0.25  # fraction of the delay, so many clients do not retry in lockstep

    def delay(self, attempt: int, exc: Exception, rng: Callable[[], float] = random.random) -> float:
        server = retry_after_seconds(exc)
        if server is not None:
            return server  # an earlier retry would only fail again
        backoff = min(self.base_delay * 2 ** (attempt - 1), self.max_delay)
        return backoff * (1 + self.jitter * rng())


DEFAULT_RETRY = RetryPolicy()


def call_with_retry[T](
    fn: Callable[[], T],
    policy: RetryPolicy = DEFAULT_RETRY,
    *,
    sleep: Callable[[float], None] = time.sleep,
    rng: Callable[[], float] = random.random,
    notify: Callable[[str], None] | None = None,
) -> T:
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            wait = policy.delay(attempt, exc, rng)
            too_long = (retry_after_seconds(exc) or 0) > policy.max_server_delay
            if classify(exc) is ErrorKind.FATAL or attempt == policy.max_attempts or too_long:
                log.warning(
                    "giving up after %d attempt(s): %s (request_id=%s)", attempt, exc, getattr(exc, "request_id", None)
                )
                raise
            log.info("attempt %d failed (%s), retrying in %.1fs", attempt, type(exc).__name__, wait)
            if notify:
                notify(f"{type(exc).__name__}, retry {attempt}/{policy.max_attempts - 1} in {wait:.1f}s")
            sleep(wait)
    raise AssertionError("unreachable")


def call_with_fallback[T](
    make_call: Callable[[str], T],
    models: list[str],
    policy: RetryPolicy = DEFAULT_RETRY,
    *,
    sleep: Callable[[float], None] = time.sleep,
    notify: Callable[[str], None] | None = None,
) -> tuple[T, str]:
    """Try each model in order, moving on only when the failure is retryable. Returns (result, model used)."""
    last: Exception | None = None
    for model in models:
        try:
            return call_with_retry(partial(make_call, model), policy, sleep=sleep, notify=notify), model
        except Exception as exc:
            if classify(exc) is ErrorKind.FATAL:
                raise
            last = exc
            log.warning("model %s unavailable, trying the next one", model)
            if notify:
                notify(f"model {model} unavailable, trying the next one")
    assert last is not None
    raise last
