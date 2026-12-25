"""External MCP servers an agent can use, and the tool names to allow for them."""

from typing import Any

from claude_lab.config import Settings, get_settings
from claude_lab.credentials import AWAITDECISION_VAR

AWAITDECISION = "awaitdecision-mcp"
AWAITDECISION_READ_TOOLS = [
    "search_questions",
    "get_question",
    "list_decisions",
    "find_similar_questions",
    "list_projects",
]


def http_server(url: str, token_var: str | None = None) -> dict[str, Any]:
    """token_var names an environment variable that Claude Code fills in: this config ends up in the
    process arguments, which every user of the machine can read."""
    headers = {"Authorization": f"Bearer ${{{token_var}}}"} if token_var else {}
    return {"type": "http", "url": url, "headers": headers}


def stdio_server(command: str, *args: str, env: dict[str, str] | None = None) -> dict[str, Any]:
    return {"type": "stdio", "command": command, "args": list(args), "env": env or {}}


def awaitdecision(settings: Settings | None = None) -> dict[str, Any]:
    """The AwaitDecision server, read-only access is granted by allowed_tools(), not here."""
    settings = settings or get_settings()
    token_var = AWAITDECISION_VAR if settings.awaitdecision_token else None
    return {AWAITDECISION: http_server(settings.awaitdecision_url, token_var)}


def allowed_tools(server: str, tools: list[str]) -> list[str]:
    """Allow named tools of one server. Write tools (like create_question) are left out on purpose."""
    return [f"mcp__{server}__{t}" for t in tools]
