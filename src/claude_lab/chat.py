"""Interactive chat loops for the CLI: one message after another, context kept between them.

Type /help inside a chat for the commands. Ctrl-D or /exit leaves.
"""

import asyncio
import re
from collections.abc import Callable
from typing import Any

import anthropic

from claude_lab.approvals import Mode
from claude_lab.common.models import DEFAULT_MODEL, resolve_model
from claude_lab.common.usage import UsageLedger
from claude_lab.errors import LabError
from claude_lab.messages_api.client import Client
from claude_lab.messages_api.context import COMPACT_AT_TOKENS, compact
from claude_lab.messages_api.tools import ToolRegistry, approve_with, run_tool_loop
from claude_lab.progress import Progress
from claude_lab.ui import MODE_OPTIONS, MODEL_OPTIONS, ChatStatus, Pick, make_reader
from claude_lab.ui import pick as pick_from_list

PROMPT = "\u276f "  # a heavy right angle quote
SDK_COMMANDS = {
    "/model": "pick the model, or name it: /model opus",
    "/mode": "pick what needs your approval: /mode read-only, ask or edit (or Shift+Tab)",
    "/help": "this list",
    "/exit": "leave (or Ctrl-D)",
}
MESSAGES_COMMANDS = {
    "/clear": "forget the conversation",
    "/compact": "replace the older turns with a summary (happens by itself in a long chat)",
    **SDK_COMMANDS,
}


def _help(commands: dict[str, str]) -> str:
    return "\n".join(f"  {name:<8} {about}" for name, about in commands.items())


def _unknown_command(line: str) -> str | None:
    """A mistyped /command must not go to the model as a message. A path such as /etc/hosts is not a command."""
    word = line.split()[0]
    return f"unknown command {word}. Type /help for the list" if re.fullmatch(r"/[a-z-]*", word) else None


def _choose_model(value: str, status: ChatStatus, pick: Pick, out: Callable[[str], None]) -> str | None:
    """The model to switch to: the one named, else one picked from the list. None means keep the current one."""
    try:
        model = resolve_model(value) if value else pick("Model", MODEL_OPTIONS, status.model)
    except LabError as exc:
        out(f"error: {exc}")
        return None
    if model is None:
        out(f"model: {status.model} (not changed)")
    return model


def _change_mode(value: str, status: ChatStatus, pick: Pick, out: Callable[[str], None]) -> None:
    approvals = status.approvals
    try:
        mode = Mode(value) if value else pick("Mode", MODE_OPTIONS, approvals.mode)
    except ValueError:
        out(f"error: unknown mode {value!r}. Use {', '.join(Mode)}")
        return
    if mode is None:
        out(f"mode: {approvals.mode} (not changed)")
        return
    approvals.mode = mode
    out(f"mode: {mode} ({mode.about})")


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
    pick: Pick = pick_from_list,
) -> float:
    """Chat with an agent. `conversation` is an open agent_sdk.sessions.Conversation. Returns the total cost."""
    status = status or ChatStatus("agent")
    read = read or make_reader(status, SDK_COMMANDS)
    answer = answer or out
    total = 0.0
    out(_help(SDK_COMMANDS))
    while (line := await _read_line(read)) is not None:
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        command, _, value = line.partition(" ")
        value = value.strip()
        if command == "/help":
            out(_help(SDK_COMMANDS))
        elif command == "/mode":
            await asyncio.to_thread(_change_mode, value, status, pick, out)
        elif command == "/model":
            model = await asyncio.to_thread(_choose_model, value, status, pick, out)
            if model is None:
                continue
            try:
                await conversation.switch_model(model)
            except LabError as exc:
                out(f"error: {exc}")
                continue
            status.model = model
            out(f"model: {model}")
        elif error := _unknown_command(line):
            out(error)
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
    effort: str | None = None,
    ledger: UsageLedger | None = None,
    compact_at: int = COMPACT_AT_TOKENS,
    status: ChatStatus | None = None,
    read: Callable[[str], str] | None = None,
    out: Callable[[str], None] = print,
    answer: Callable[[str], None] | None = None,
    pick: Pick = pick_from_list,
) -> UsageLedger:
    """Chat over the Messages API with tools. The API is stateless: `history` is sent again with every request."""
    status = status or ChatStatus(model)
    read = read or make_reader(status, MESSAGES_COMMANDS)
    answer = answer or out
    history: list[dict[str, Any]] = []
    ledger = ledger if ledger is not None else UsageLedger()

    def shorten(*, automatic: bool = False) -> None:
        try:
            with progress.working():
                shorter = compact(client, history, model=status.model, tools=registry.definitions(), ledger=ledger)
        except (LabError, anthropic.APIError) as exc:  # the history is unchanged
            out(f"error: could not compact: {exc}")
        else:
            if shorter is not history:
                out(f"compacted {len(history)} messages to {len(shorter)}")
                history[:] = shorter
            elif not automatic:
                out("nothing to compact yet")

    out(_help(MESSAGES_COMMANDS))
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
        command, _, value = line.partition(" ")
        value = value.strip()
        if command == "/help":
            out(_help(MESSAGES_COMMANDS))
        elif command == "/mode":
            _change_mode(value, status, pick, out)
        elif command == "/clear":
            history.clear()
            out("history cleared")
        elif command == "/compact":
            shorten()
        elif command == "/model":
            if chosen := _choose_model(value, status, pick, out):
                status.model = chosen
                out(f"model: {chosen}")
        elif unknown := _unknown_command(line):
            out(unknown)
        else:
            try:
                with progress.working():
                    result = run_tool_loop(
                        client, registry, line, model=status.model, system=system, history=history, ledger=ledger,
                        on_event=progress.loop_event, approve=approve_with(status.approvals), effort=effort,
                    )  # fmt: skip
            except (
                LabError,
                anthropic.APIError,
            ) as exc:  # one failed turn must not end the chat; it was cut off the history
                out(f"error: {exc}")
                continue
            except KeyboardInterrupt:  # stops the turn, not the chat
                out("interrupted; that turn was dropped")
                continue
            answer(result.text)
            status.turns += 1
            try:
                status.cost = ledger.cost_usd
            except KeyError:  # a model outside the catalog has no price
                pass
            out(f"-- {len(history)} message(s) in context")
            if ledger.calls[-1].context_tokens > compact_at:
                shorten(automatic=True)
