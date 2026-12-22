"""In-process MCP tools: plain Python functions the agent can call, no separate server process.

Annotations tell the client what a tool does (read-only, destructive), which it uses for
permission decisions. Tool names the agent sees are mcp__<server>__<tool>.
"""

from typing import Any

from claude_agent_sdk import SdkMcpTool, ToolAnnotations, create_sdk_mcp_server, tool

SERVER_NAME = "lab"
TICKETS: dict[str, dict[str, str]] = {"T-1": {"title": "Login fails on Safari", "status": "open"}}


def ok(text: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}]}


def fail(text: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "is_error": True}


@tool("word_count", "Count the words in a text.", {"text": str}, annotations=ToolAnnotations(readOnlyHint=True))
async def word_count(args: dict[str, Any]) -> dict[str, Any]:
    return ok(str(len(args["text"].split())))


@tool(
    "get_ticket",
    "Look up a ticket by id, for example T-1.",
    {"ticket_id": str},
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def get_ticket(args: dict[str, Any]) -> dict[str, Any]:
    ticket = TICKETS.get(args["ticket_id"])
    return ok(f"{args['ticket_id']}: {ticket['title']} ({ticket['status']})") if ticket else fail("No such ticket.")


@tool(
    "create_ticket",
    "Create a ticket. Changes data.",
    {"title": str},
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False),
)
async def create_ticket(args: dict[str, Any]) -> dict[str, Any]:
    title = args["title"].strip()
    if not title:
        return fail("The title is empty.")
    ticket_id = f"T-{len(TICKETS) + 1}"
    TICKETS[ticket_id] = {"title": title, "status": "open"}
    return ok(f"Created {ticket_id}")


LAB_TOOLS: list[SdkMcpTool] = [word_count, get_ticket, create_ticket]
READ_ONLY_TOOL_NAMES = ["word_count", "get_ticket"]


def lab_server():
    return create_sdk_mcp_server(SERVER_NAME, tools=LAB_TOOLS)


def tool_id(name: str, server: str = SERVER_NAME) -> str:
    """The name to put in allowed_tools."""
    return f"mcp__{server}__{name}"
