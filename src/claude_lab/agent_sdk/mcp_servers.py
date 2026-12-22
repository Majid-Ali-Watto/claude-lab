"""External MCP servers an agent can use, and the tool names to allow for them."""

from typing import Any

from claude_lab.config import Settings, get_settings

AWAITDECISION = "awaitdecision-mcp"
AWAITDECISION_READ_TOOLS = [
    "search_questions",
    "get_question",
    "list_decisions",
    "find_similar_questions",
    "list_projects",
]


def http_server(url: str, token: str | None = None) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return {"type": "http", "url": url, "headers": headers}


def stdio_server(command: str, *args: str, env: dict[str, str] | None = None) -> dict[str, Any]:
    return {"type": "stdio", "command": command, "args": list(args), "env": env or {}}


def awaitdecision(settings: Settings | None = None) -> dict[str, Any]:
    """The AwaitDecision server, read-only access is granted by allowed_tools(), not here."""
    settings = settings or get_settings()
    token = settings.awaitdecision_token.get_secret_value() if settings.awaitdecision_token else None
    return {AWAITDECISION: http_server(settings.awaitdecision_url, token)}


def allowed_tools(server: str, tools: list[str]) -> list[str]:
    """Allow named tools of one server. Write tools (like create_question) are left out on purpose."""
    return [f"mcp__{server}__{t}" for t in tools]
