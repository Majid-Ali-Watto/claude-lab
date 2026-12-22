"""One place that decides between the real API and the mock."""

import anthropic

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
    return anthropic.Anthropic(api_key=settings.api_key, max_retries=0, timeout=60.0)


def is_mock(client: Client) -> bool:
    return isinstance(client, MockAnthropic)
