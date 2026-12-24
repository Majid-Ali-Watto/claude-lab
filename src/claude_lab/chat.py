"""Interactive chat loops for the CLI: one message after another, context kept between them.

Type /help inside a chat for the commands. Ctrl-D or /exit leaves.
"""

import asyncio
from collections.abc import Callable
from typing import Any

import anthropic

from claude_lab.common.models import DEFAULT_MODEL
from claude_lab.common.usage import UsageLedger
from claude_lab.errors import LabError
from claude_lab.messages_api.client import Client
from claude_lab.messages_api.tools import ToolRegistry, run_tool_loop
from claude_lab.progress import Progress
from claude_lab.ui import ChatStatus, make_reader

PROMPT = "\u276f "  # a heavy right angle quote
SDK_COMMANDS = ["/help", "/model", "/exit", "/quit"]
MESSAGES_COMMANDS = ["/help", "/model", "/clear", "/exit", "/quit"]
SDK_HELP = "/help  this list    /model <id>  switch model    /exit  leave (or Ctrl-D)"
MESSAGES_HELP = (
    "/help  this list    /model <id>  switch model    /clear  forget the conversation    /exit  leave (or Ctrl-D)"
)


async def _read_line(read: Callable[[str], str]) -> str | None:
    """Read in a thread so the event loop (and the Claude Code process) stay responsive. None means leave."""
    try:
        return (await asyncio.to_thread(read, PROMPT)).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None


async def sdk_chat(
    conversation: Any,
    progress: Progress,
    *,
    status: ChatStatus | None = None,
    read: Callable[[str], str] | None = None,
    out: Callable[[str], None] = print,
    answer: Callable[[str], None] | None = None,
) -> float:
    """Chat with an agent. `conversation` is an open agent_sdk.sessions.Conversation. Returns the total cost."""
    status = status or ChatStatus("agent")
    read = read or make_reader(status, SDK_COMMANDS)
    answer = answer or out
    total = 0.0
    out(SDK_HELP)
    while (line := await _read_line(read)) is not None:
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        if line == "/help":
            out(SDK_HELP)
        elif line.startswith("/model "):
            model = line.split(maxsplit=1)[1]
            try:
                await conversation.switch_model(model)
            except LabError as exc:
                out(f"error: {exc}")
                continue
            status.model = model
            out(f"model: {model}")
        else:
            text = ""
            with progress.working():
                try:
                    async for event in conversation.stream(line):
                        progress.agent_event(event)
                        if event.result:
                            total += event.result.cost_usd
                            text = event.result.text
                            event.result.raise_for_error()  # a limit or API error is not an answer
                except LabError as exc:  # one failed turn must not end the chat
                    out(f"error: {exc}")
            if text:
                answer(text)
            status.turns += 1
            status.cost = total
    return total


def messages_chat(
    client: Client,
    registry: ToolRegistry,
    progress: Progress,
    *,
    model: str = DEFAULT_MODEL,
    system: str | None = None,
    status: ChatStatus | None = None,
    read: Callable[[str], str] | None = None,
    out: Callable[[str], None] = print,
    answer: Callable[[str], None] | None = None,
) -> UsageLedger:
    """Chat over the Messages API with tools. The API is stateless: `history` is sent again with every request."""
    status = status or ChatStatus(model)
    read = read or make_reader(status, MESSAGES_COMMANDS)
    answer = answer or out
    history: list[dict[str, Any]] = []
    ledger = UsageLedger()
    out(MESSAGES_HELP)
    while True:
        try:
            line = read(PROMPT).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return ledger
        if not line:
            continue
        if line in ("/exit", "/quit"):
            return ledger
        if line == "/help":
            out(MESSAGES_HELP)
        elif line == "/clear":
            history.clear()
            out("history cleared")
        elif line.startswith("/model "):
            status.model = line.split(maxsplit=1)[1]
            out(f"model: {status.model}")
        else:
            try:
                with progress.working():
                    result = run_tool_loop(
                        client, registry, line, model=status.model, system=system, history=history, ledger=ledger,
                        on_event=progress.loop_event,
                    )  # fmt: skip
            except (
                LabError,
                anthropic.APIError,
            ) as exc:  # one failed turn must not end the chat; it was cut off the history
                out(f"error: {exc}")
                continue
            answer(result.text)
            status.turns += 1
            try:
                status.cost = ledger.cost_usd
            except KeyError:  # a model outside the catalog has no price
                pass
            out(f"-- {len(history)} message(s) in context")
