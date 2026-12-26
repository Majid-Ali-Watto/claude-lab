import anthropic
import pytest

from claude_lab.messages_api.mock import api_error
from claude_lab.messages_api.resilience import (
    ErrorKind,
    RetryPolicy,
    call_with_fallback,
    call_with_retry,
    classify,
    retry_after_seconds,
)


@pytest.mark.parametrize(
    "status,kind",
    [
        (429, ErrorKind.RETRYABLE),
        (529, ErrorKind.RETRYABLE),
        (500, ErrorKind.RETRYABLE),
        (400, ErrorKind.FATAL),
        (401, ErrorKind.FATAL),
        (403, ErrorKind.FATAL),
        (404, ErrorKind.FATAL),
    ],
)
def test_classify(status, kind):
    assert classify(api_error(status)) is kind


def test_connection_errors_are_retryable():
    import httpx2 as httpx

    assert classify(anthropic.APIConnectionError(request=httpx.Request("POST", "https://x"))) is ErrorKind.RETRYABLE
    assert classify(ValueError("x")) is ErrorKind.FATAL


def flaky(errors, result="ok"):
    errors = list(errors)

    def fn():
        if errors:
            raise errors.pop(0)
        return result

    return fn


def test_retries_then_succeeds_and_honours_retry_after(no_sleep):
    waits = []
    assert call_with_retry(flaky([api_error(429, retry_after=3)]), sleep=waits.append) == "ok"
    assert waits == [3.0]


def test_backoff_doubles_with_jitter():
    p = RetryPolicy(base_delay=1, jitter=0.5)
    assert p.delay(1, api_error(500), rng=lambda: 0) == 1
    assert p.delay(3, api_error(500), rng=lambda: 1) == 4 * 1.5
    assert p.delay(10, api_error(500), rng=lambda: 0) == p.max_delay


def test_gives_up_after_max_attempts(no_sleep):
    calls = []

    def fn():
        calls.append(1)
        raise api_error(500)

    with pytest.raises(anthropic.InternalServerError):
        call_with_retry(fn, RetryPolicy(max_attempts=3), sleep=no_sleep)
    assert len(calls) == 3


def test_fatal_errors_are_not_retried(no_sleep):
    calls = []

    def fn():
        calls.append(1)
        raise api_error(401)

    with pytest.raises(anthropic.AuthenticationError):
        call_with_retry(fn, sleep=no_sleep)
    assert len(calls) == 1


def test_fallback_moves_to_next_model_only_for_retryable_errors(no_sleep):
    def make(model):
        if model == "a":
            raise api_error(529)
        return f"answered by {model}"

    assert call_with_fallback(make, ["a", "b"], RetryPolicy(max_attempts=2), sleep=no_sleep) == ("answered by b", "b")

    def bad_request(model):
        raise api_error(400)

    with pytest.raises(anthropic.BadRequestError):
        call_with_fallback(bad_request, ["a", "b"], sleep=no_sleep)


def test_retry_after_parsing():
    assert retry_after_seconds(api_error(429, retry_after=2.5)) == 2.5
    assert retry_after_seconds(ValueError()) is None


def test_the_monthly_spend_cap_is_not_retried():
    assert classify(api_error(429, error_code="enforced_spend_limit_reached")) is ErrorKind.FATAL
    assert classify(api_error(429, error_code="ramp_limit_exceeded")) is ErrorKind.RETRYABLE


def test_x_should_retry_header_decides():
    error = api_error(500)
    error.response.headers["x-should-retry"] = "false"
    assert classify(error) is ErrorKind.FATAL
    error = api_error(400)
    error.response.headers["x-should-retry"] = "true"
    assert classify(error) is ErrorKind.RETRYABLE


def test_retry_after_is_never_shortened_and_a_very_long_one_gives_up():
    waits = []
    assert call_with_retry(flaky([api_error(429, retry_after=60)]), sleep=waits.append) == "ok"
    assert waits == [60.0]
    with pytest.raises(anthropic.RateLimitError):
        call_with_retry(flaky([api_error(429, retry_after=3600)]), sleep=waits.append)
    assert waits == [60.0]
