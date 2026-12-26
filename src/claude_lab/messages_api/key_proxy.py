"""A server between a browser or app and the API, because a key in client code belongs to everybody who opens it.

The client sends only a question and its own token. The key, the model, the system prompt and the limits stay
here: a proxy that passes on any request body is an open account for whoever finds it.
Listens on 127.0.0.1; for other machines put HTTPS in front.

Keys: one per environment and app, each in its own workspace with a spending limit, so a leaked one is small and
can be replaced alone. To rotate: create the new key, deploy it, see that the old one is unused, then disable it.
An admin key manages the organization and never belongs in an app.
"""

import hmac
import logging
import threading
import time
from collections import deque
from collections.abc import Callable

import anthropic
from pydantic import BaseModel, Field, ValidationError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from claude_lab.common.usage import UsageLedger
from claude_lab.errors import BudgetExceededError, InputError, LabError
from claude_lab.messages_api.basic import Assistant
from claude_lab.messages_api.client import Client

log = logging.getLogger(__name__)
MAX_BODY_BYTES = 20_000
SYSTEM = "Answer questions about this product briefly."


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class RateLimit:
    def __init__(self, per_minute: int, clock: Callable[[], float] = time.monotonic):
        self._limit, self._clock = per_minute, clock
        self._calls: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, user: str) -> bool:
        with self._lock:
            now, calls = self._clock(), self._calls.setdefault(user, deque())
            while calls and now - calls[0] >= 60:
                calls.popleft()
            if len(calls) >= self._limit:
                return False
            calls.append(now)
            return True


def build_app(
    client: Client, users: dict[str, str], *, model: str, per_minute: int = 10, user_cap_usd: float = 0.50
) -> Starlette:
    """users maps a token to a user name. Budgets are kept in memory: use a database for more than one process."""
    if not users or any(len(token) < 32 for token in users):
        raise InputError("Set LAB_PROXY_TOKEN to 32+ random characters: openssl rand -hex 32")
    limit = RateLimit(per_minute)
    ledgers = {user: UsageLedger(max_cost_usd=user_cap_usd) for user in users.values()}

    def user_of(request: Request) -> str | None:
        given = request.headers.get("authorization", "").removeprefix("Bearer ").encode()
        return next((user for token, user in users.items() if hmac.compare_digest(given, token.encode())), None)

    def error(status: int, text: str) -> JSONResponse:
        return JSONResponse({"error": text}, status)

    async def ask(request: Request) -> JSONResponse:
        user = user_of(request)
        if user is None:
            return error(401, "sign in first")
        if not limit.allow(user):
            return error(429, "too many questions, wait a minute")
        body = b""
        async for chunk in request.stream():  # counted while reading: a Content-Length can be missing or wrong
            body += chunk
            if len(body) > MAX_BODY_BYTES:
                return error(413, "the question is too long")
        try:
            question = Ask.model_validate_json(body).question
        except ValidationError:
            return error(400, "send JSON with a 'question' of 1 to 4000 characters")
        bot = Assistant(client, model=model, system=SYSTEM, ledger=ledgers[user])
        try:
            reply = await run_in_threadpool(bot.ask, question)
        except BudgetExceededError:
            return error(429, "your budget is used up")
        except (anthropic.APIError, LabError) as exc:  # details go to the log: they can name the account or the prompt
            log.error("ask failed for %s: %s", user, type(exc).__name__)
            return error(502, "no answer right now, try again")
        return error(422, "no answer to this question") if reply.refused else JSONResponse({"answer": reply.text})

    return Starlette(routes=[Route("/ask", ask, methods=["POST"])])
