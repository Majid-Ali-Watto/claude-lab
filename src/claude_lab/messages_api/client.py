"""One place that decides between the real API and the mock, and one that sends a request."""

from typing import Any

import anthropic
from anthropic.types import Message

from claude_lab.common.models import get_model
from claude_lab.common.usage import UsageLedger
from claude_lab.config import Feature, Settings, get_settings
from claude_lab.messages_api.mock import MockAnthropic

Client = anthropic.Anthropic | MockAnthropic


def get_client(settings: Settings | None = None) -> Client:
    """A real client when ANTHROPIC_API_KEY is set, otherwise the mock.

    Retries are turned off in the SDK because messages_api.resilience owns the retry policy.
    """
    settings = settings or get_settings()
    settings.require(Feature.MESSAGES_API)
    if settings.use_mock:
        return MockAnthropic()
    return anthropic.Anthropic(api_key=settings.api_key, max_retries=0)


def prepare(client: Client, request: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """The endpoint and the final request for a model.

    Safety classifiers can refuse a harmless request. For the models that support it the API then answers with
    another model in the same call (a beta), instead of returning the refusal.
    """
    try:
        fallback = get_model(request["model"]).refusal_fallback
    except KeyError:
        fallback = False
    if fallback:
        return client.beta.messages, {**request, "betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    # A history written with fallbacks can hold "fallback" marker blocks, which only the beta endpoint knows.
    messages = [
        {**m, "content": [b for b in m["content"] if b.get("type") != "fallback"]}
        if isinstance(m["content"], list)
        else m
        for m in request.get("messages", [])
    ]
    return client.messages, {**request, "messages": messages}


def send(client: Client, request: dict[str, Any], ledger: UsageLedger | None = None) -> Message:
    """messages.create for every module. With a ledger, a reached spending cap stops the request."""
    if ledger is not None:
        ledger.check_budget()
    endpoint, final = prepare(client, request)
    return endpoint.create(**final)


def is_mock(client: Client) -> bool:
    return isinstance(client, MockAnthropic)
