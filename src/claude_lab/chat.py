"""Interactive chat loops for the CLI: one message after another, context kept between them.

Type /help inside a chat for the commands. Ctrl-D or /exit leaves.
"""

import asyncio
import contextlib
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anthropic

from claude_lab.approvals import PERMISSION_MODES, Mode
from claude_lab.common.models import DEFAULT_MODEL, resolve_model
from claude_lab.common.safety import truncate_middle
from claude_lab.common.usage import UsageLedger
from claude_lab.errors import LabError
from claude_lab.lab import ABOUT, COMMANDS, run_command
from claude_lab.messages_api.client import Client
from claude_lab.messages_api.context import COMPACT_AT_TOKENS, compact
from claude_lab.messages_api.multimodal import file_block
from claude_lab.messages_api.tools import ToolRegistry, approve_with, run_tool_loop
from claude_lab.progress import Progress
from claude_lab.ui import EFFORT_OPTIONS, EFFORTS, MODE_OPTIONS, MODEL_OPTIONS, ChatStatus, Pick, make_reader
from claude_lab.ui import pick as pick_from_list

PROMPT = "\u276f "  # a heavy right angle quote
Reader = Callable[[ChatStatus, dict[str, str]], Callable[[str], str]]
SDK_COMMANDS = {
    "/model": "pick the model, or name it: /model opus",
    "/mode": "pick the permission mode, or name it: /mode plan (or Shift+Tab)",
    "/effort": "how much to think: /effort high, or pick from the list",
    "/resume": "continue an earlier session of this folder",
    "/help": "this list",
    "/exit": "leave (or Ctrl-D)",
}
SDK_KEYS = "!command runs a shell command, @file adds a file, Esc stops Claude, Ctrl-D leaves."
MAX_SHELL_CHARS = 30_000
MESSAGES_COMMANDS = {
    "/clear": "forget the conversation",
    "/compact": "replace the older turns with a summary (happens by itself in a long chat)",
    "/model": "pick the model, or name it: /model opus",
    "/mode": "pick what needs your approval: /mode read-only, ask or edit (or Shift+Tab)",
    "/effort": "how much to think: /effort high, or pick from the list",
    "/help": "this list",
    "/exit": "leave (or Ctrl-D)",
}


def _with_files(line: str) -> str | list[dict[str, Any]]:
    """The message with every @file (or @"a file") that exists attached to it."""
    named = re.findall(r'(?<!\S)@(?:"([^"]+)"|(\S+))', line)
    paths = [Path(quoted or bare).expanduser() for quoted, bare in named]
    blocks = [file_block(path) for path in paths if path.is_file()]
    return [*blocks, {"type": "text", "text": line}] if blocks else line


def _help(commands: dict[str, str]) -> str:
    return "\n".join(f"  {name:<26} {about}" for name, about in commands.items())


def _unknown_command(line: str) -> str | None:
    """A mistyped /command must not go to the model as a message. A path such as /etc/hosts is not a command."""
    word = line.split()[0]
    return f"unknown command {word}. Type /help for the list" if re.fullmatch(r"/[a-z-]*", word) else None


def _choose_model(value: str, status: ChatStatus, pick: Pick, out: Callable[[str], None]) -> str | None:
    """The model to switch to: the one named, else one picked from the list. None means keep the current one."""
    # a reported id can carry a date or "[1m]"; a model that is not listed gets its own row
    current = re.sub(r"-\d{8}|\[\w+\]$", "", status.model)
    options = MODEL_OPTIONS
    if all(model_id != current for model_id, _ in options):
        options = [(current, f"{current:<18} current"), *options]
    try:
        model = resolve_model(value) if value else pick("Model", options, current)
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


def _choose_effort(value: str, status: ChatStatus, pick: Pick, out: Callable[[str], None]) -> str | None:
    """None means keep the current one. "default" is a choice too."""
    current = status.effort or "default"
    effort = value or pick("Effort", EFFORT_OPTIONS, current)
    if effort in EFFORTS:
        return effort
    out(f"error: unknown effort {effort!r}. Use {', '.join(EFFORTS)}" if effort else f"effort: {current} (not changed)")
    return None


async def _read_line(read: Callable[[str], str]) -> str | None:
    """Read in a thread so the event loop (and the Claude Code process) stay responsive. None means leave."""
    try:
        return (await asyncio.to_thread(read, PROMPT)).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None


async def _run_shell(command: str, progress: Progress, out: Callable[[str], None]) -> str:
    """`!command`: runs here, without Claude, which reads the output with the next message."""
    process = await asyncio.create_subprocess_shell(
        command, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    with progress.working(on_stop=process.terminate, label="running…"):
        output = await process.communicate()
    stdout, stderr = (text.decode(errors="replace") for text in output)
    progress.shell_output(command, (stdout + stderr).rstrip() or "(no output)", out)
    return (
        f"<bash-input>{command}</bash-input>\n"
        f"<bash-stdout>{truncate_middle(stdout, MAX_SHELL_CHARS)}</bash-stdout>"
        f"<bash-stderr>{truncate_middle(stderr, MAX_SHELL_CHARS)}</bash-stderr>\n"
    )


def _ago(milliseconds: int) -> str:
    minutes = max(0, int(time.time() - milliseconds / 1000)) // 60
    if minutes < 60:
        return f"{minutes}m ago"
    return f"{minutes // 60}h ago" if minutes < 48 * 60 else f"{minutes // (24 * 60)}d ago"


def _pick_session(pick: Pick, current: str | None) -> Any:
    from claude_lab.agent_sdk.sessions import recent_sessions

    found = [s for s in recent_sessions(str(Path.cwd()), 20) if s.session_id != current]
    rows = [(s.session_id, f"{_ago(s.last_modified):<8} {' '.join(s.summary.split())[:80]}") for s in found]
    return pick("Session", rows, None) if found else None


async def sdk_chat(
    conversation: Any,
    progress: Progress,
    *,
    status: ChatStatus | None = None,
    read: Callable[[str], str] | None = None,
    out: Callable[[str], None] = print,
    answer: Callable[[str], None] | None = None,
    pick: Pick = pick_from_list,
    reader: Reader = make_reader,
    run: Callable[[str, str, ChatStatus], None] = run_command,
) -> float:
    """A chat like the `claude` command. `conversation` is an open agent_sdk.sessions.Conversation.

    Slash commands go to Claude Code, except the few that need a screen (SDK_COMMANDS). Returns the total cost.
    """
    from claude_lab.agent_sdk.sessions import last_exchange

    status = status or ChatStatus("agent")
    status.permission_mode = mode = conversation.permission_mode
    commands = conversation.commands | ABOUT | SDK_COMMANDS
    read = read or reader(status, commands)
    answer = answer or out
    shell_output = ""

    async def read_context() -> None:
        with contextlib.suppress(Exception):  # only for the status bar; a dead process shows with the next message
            status.model, status.context = await conversation.context()

    reading_context = asyncio.create_task(read_context())  # takes a second or two: the user can type meanwhile

    def handle(event: Any) -> None:
        nonlocal mode, reading_context
        result = event.result
        if result and result.text and not result.interrupted and not result.failed:
            with progress.paused():  # the spinner would take the text along to stderr
                answer(result.text)
                progress.agent_event(event)  # held until the answer is out: "done" goes below it
        else:
            progress.agent_event(event)
        if event.kind == "start":
            status.model = event.text or status.model
        if event.mode:
            status.permission_mode = mode = event.mode
        if result:
            reading_context = asyncio.create_task(read_context())
            status.cost += result.cost_usd
            status.turns += bool(result.num_turns)
            if not result.interrupted:
                result.raise_for_error()  # a limit or API error is not an answer

    async def next_line() -> str | None:
        reading = asyncio.ensure_future(_read_line(read))
        async for event in conversation.between_turns(reading):
            try:
                handle(event)
            except LabError as exc:
                out(f"error: {exc}")
        return await reading

    async def set_mode(wanted: str) -> None:
        nonlocal mode
        try:
            mode = await conversation.switch_mode(wanted)
        except LabError as exc:
            out(f"error: {exc}")
        status.permission_mode = mode

    async def change(command: str, value: str) -> None:
        if command == "/mode":
            options = [(name, f"{name:<18} {about}") for name, about in PERMISSION_MODES.items()]
            if wanted := value or await asyncio.to_thread(pick, "Mode", options, mode):
                await set_mode(wanted)
            out(f"mode: {mode}")
            return
        await reading_context  # the list starts on the model in use
        model = await asyncio.to_thread(_choose_model, value, status, pick, out)
        if model is None:
            return
        try:
            await conversation.switch_model(model)
        except LabError as exc:
            out(f"error: {exc}")
            return
        status.model = model
        out(f"model: {model}")

    status.change = change

    def show_last_exchange() -> None:
        question, last_answer = last_exchange(conversation.session_id)
        if question:
            out(f"{PROMPT}{question}")
        if last_answer:
            answer(last_answer)

    if conversation.session_id:
        show_last_exchange()
    out(f"/help lists the commands. {SDK_KEYS}")
    while (line := await next_line()) is not None:
        if not line:
            continue
        if line in ("/exit", "/quit", "exit", "quit"):
            break
        if status.permission_mode != mode:  # changed with Shift+Tab
            await set_mode(status.permission_mode or mode)
        commands.update({name: about for name, about in conversation.commands.items() if name not in commands})
        command, _, value = line.partition(" ")
        value = value.strip()
        if command == "/help":
            own = SDK_COMMANDS | ABOUT
            rest = {name: " ".join(commands[name].split())[:90] for name in sorted(commands.keys() - own.keys())}
            out(f"{_help(own)}\n\nFrom Claude Code:\n{_help(rest)}\n\n{SDK_KEYS}")
            out("Shift+Tab changes the mode, Alt+Enter starts a new line.")
        elif command in ("/mode", "/model"):
            await change(command, value)
        elif command == "/effort":
            effort = await asyncio.to_thread(_choose_effort, value, status, pick, out)
            if effort:
                try:
                    await conversation.switch_effort(None if effort == "default" else effort, mode)
                except LabError as exc:
                    out(f"error: {exc}")
                    return status.cost  # as with /resume: the old process is gone
                status.effort = None if effort == "default" else effort
                reading_context = asyncio.create_task(read_context())  # the first reading may have been cut off
                out(f"effort: {effort}")
        elif command == "/resume":
            session = value or await asyncio.to_thread(_pick_session, pick, conversation.session_id)
            if session:
                try:
                    await conversation.switch_session(session)
                except LabError as exc:
                    out(f"error: {exc}")
                    return status.cost  # the old session is closed, and there is no new one
                status.permission_mode = mode = conversation.permission_mode
                progress.fresh()
                out(f"session: {session}")
                show_last_exchange()
                reading_context = asyncio.create_task(read_context())  # it may have used another model
        elif command in COMMANDS:
            run(command, value, status)
        elif line.startswith("!") and line[1:].strip():
            shell_output += await _run_shell(line[1:].strip(), progress, out)
        elif re.fullmatch(r"/[\w:.-]*", command) and command not in {name.split()[0] for name in commands}:
            out(f"unknown command {command}. Type /help for the list")
        else:
            if not line.startswith("/"):  # a command must stay the first thing in its message
                line, shell_output = shell_output + line, ""
            if line == "/clear":
                progress.fresh()
                out("new chat started")
            with progress.working(on_stop=lambda: asyncio.ensure_future(conversation.interrupt())):
                events = conversation.stream(line)
                try:
                    async for event in events:
                        handle(event)
                except LabError as exc:  # one failed turn must not end the chat
                    out(f"error: {exc}")
    return status.cost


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
    reader: Reader = make_reader,
    run: Callable[[str, str, ChatStatus], None] = run_command,
) -> UsageLedger:
    """Chat over the Messages API with tools. The API is stateless: `history` is sent again with every request."""
    status = status or ChatStatus(model)
    read = read or reader(status, MESSAGES_COMMANDS | ABOUT)
    status.effort = effort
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

    out("Type / for commands, /help to list them, @file attaches a file, Ctrl-D leaves.")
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
            out(_help(MESSAGES_COMMANDS | ABOUT))
        elif command == "/mode":
            _change_mode(value, status, pick, out)
        elif command == "/clear":
            history.clear()
            progress.fresh()
            out("history cleared")
        elif command == "/compact":
            shorten()
        elif command == "/model":
            if chosen := _choose_model(value, status, pick, out):
                status.model = chosen
                out(f"model: {chosen}")
        elif command == "/effort":
            if picked := _choose_effort(value, status, pick, out):
                status.effort = None if picked == "default" else picked
                out(f"effort: {picked}")
        elif command in COMMANDS:
            run(command, value, status)
        elif unknown := _unknown_command(line):
            out(unknown)
        else:
            try:
                with progress.working():
                    result = run_tool_loop(
                        client, registry, _with_files(line), model=status.model, system=system, history=history,
                        ledger=ledger,
                        on_event=progress.loop_event, approve=approve_with(status.approvals), effort=status.effort,
                    )  # fmt: skip
            except (
                LabError,
                anthropic.APIError,
                OSError,  # an attached file that cannot be read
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
