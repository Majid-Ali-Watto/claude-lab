import httpx2 as httpx
import pytest

from claude_lab.errors import InputError
from claude_lab.messages_api.key_proxy import RateLimit, build_app
from claude_lab.messages_api.mock import MockAnthropic, api_error, text_reply

TOKEN = "u" * 40


def proxy(replies=None, **options):
    mock = MockAnthropic(replies)
    app = build_app(mock, {TOKEN: "ann"}, model="claude-haiku-5-5", **options)
    http = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://p", headers={"authorization": f"Bearer {TOKEN}"}
    )
    return http, mock


async def test_the_client_chooses_only_the_question():
    http, mock = proxy(["hi"])
    reply = await http.post("/ask", json={"question": "q", "model": "claude-fable-5-2", "max_tokens": 1})
    assert reply.json() == {"answer": "hi"}
    assert mock.calls[0]["model"] == "claude-haiku-5-5" and mock.calls[0]["max_tokens"] > 1


async def test_strangers_and_bad_bodies_cost_nothing():
    http, mock = proxy()
    assert (await http.post("/ask", json={"question": "q"}, headers={"authorization": "Bearer x"})).status_code == 401
    assert (await http.post("/ask", json={"question": ""})).status_code == 400
    assert (await http.post("/ask", content=b"x" * 30_000)).status_code == 413
    assert mock.calls == []


async def test_limits_per_user():
    http, _ = proxy(per_minute=1)
    assert [(await http.post("/ask", json={"question": "q"})).status_code for _ in range(2)] == [200, 429]
    http, _ = proxy(user_cap_usd=1e-9)
    assert [(await http.post("/ask", json={"question": "q"})).status_code for _ in range(2)] == [200, 429]


async def test_errors_do_not_leak_details():
    http, _ = proxy([api_error(401, message="invalid x-api-key of org Acme"), text_reply("", stop_reason="refusal")])
    failed = await http.post("/ask", json={"question": "q"})
    assert failed.status_code == 502 and "Acme" not in failed.text
    assert (await http.post("/ask", json={"question": "q"})).status_code == 422


def test_a_rate_limit_window_moves_on():
    now = [0.0]
    limit = RateLimit(1, clock=lambda: now[0])
    assert limit.allow("a") and not limit.allow("a") and limit.allow("b")
    now[0] = 60
    assert limit.allow("a")


def test_a_missing_token_stops_the_start():
    with pytest.raises(InputError, match="LAB_PROXY_TOKEN"):
        build_app(MockAnthropic(), {"": "lab"}, model="m")
