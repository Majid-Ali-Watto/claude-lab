"""Server tools: Anthropic runs them during the request, so there is no code to execute here.

Pass the definitions to run_tool_loop(server_tools=...). It also handles what they need from a loop: the
`pause_turn` stop reason and the container that must be sent back. Web pages are untrusted text, so
limit the domains when the answer is used for anything that matters.
"""

from collections.abc import Iterable
from typing import Any


def web_search(*, max_uses: int = 3, allowed_domains: list[str] | None = None) -> dict[str, Any]:
    """Each search costs a cent on top of the tokens, which is why the number is capped."""
    tool = {"type": "web_search_20260318", "name": "web_search", "max_uses": max_uses}
    return {**tool, "allowed_domains": allowed_domains} if allowed_domains else tool


def web_fetch(*, max_uses: int = 3, allowed_domains: list[str] | None = None) -> dict[str, Any]:
    """Reads a page whose URL is already in the conversation. The page is cut at max_content_tokens."""
    tool = {
        "type": "web_fetch_20260318",
        "name": "web_fetch",
        "max_uses": max_uses,
        "max_content_tokens": 20_000,
        "citations": {"enabled": True},
    }
    return {**tool, "allowed_domains": allowed_domains} if allowed_domains else tool


def code_execution() -> dict[str, Any]:
    """Python in a sandbox at Anthropic, without access to this machine."""
    return {"type": "code_execution_20260521", "name": "code_execution"}


def _blocks(messages: Iterable[dict[str, Any]]) -> Iterable[dict[str, Any]]:
    return (b for m in messages if m["role"] == "assistant" and isinstance(m["content"], list) for b in m["content"])


def sources(messages: Iterable[dict[str, Any]]) -> list[tuple[str, str]]:
    """(title, url) of every web page the answers cite, in order, without repeats."""
    cited = (c for b in _blocks(messages) if b["type"] == "text" for c in b.get("citations") or [])
    return list(dict.fromkeys((c.get("title") or c["url"], c["url"]) for c in cited if c.get("url")))


def errors(messages: Iterable[dict[str, Any]]) -> list[str]:
    """Failed server tool calls. They come back inside a normal reply (HTTP 200), so nothing raises."""
    results = [b for b in _blocks(messages) if b["type"].endswith("_tool_result")]
    return [
        f"{b['type'].removesuffix('_tool_result')}: {b['content']['error_code']}"
        for b in results
        if isinstance(b["content"], dict) and b["content"].get("error_code")
    ]
