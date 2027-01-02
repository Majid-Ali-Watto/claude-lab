"""Interactive chat loops for the CLI: one message after another, context kept between them.

Type /help inside a chat for the commands. Ctrl-D or /exit leaves.
"""

import asyncio
import contextlib
import re
import time
from collections.abc import Callable
from functools import partial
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
from claude_lab.ui import EFFORT_OPTIONS, EFFORTS, MODE_OPTIONS, MODEL_OPTIONS, ChatStatus, Options, Pick, make_reader
from claude_lab.ui import pick as pick_from_list

PROMPT = "\u276f "  # a heavy right angle quote
Reader = Callable[[ChatStatus, dict[str, str]], Callable[[str], str]]
SDK_COMMANDS = {
    "/model": "pick the model, or name it: /model opus",
    "/mode": "pick the permission mode, or name it: /mode plan (or Shift+Tab)",
    "/effort": "how much to think: /effort high, or pick from the list",
    "/plan": "plan mode; /plan TASK starts on it at once",
    "/btw": "a question on the side, also while Claude works: /btw QUESTION",
    "/tasks": "background tasks: see and stop them",
    "/add-dir": "let Claude work in one more folder: /add-dir ../other",
    "/resume": "continue an earlier session of this folder",
    "/rewind": "take back a message and what came after it, the files too if you like (or Esc twice)",
    "/claude": "this session on Claude Code's own screen; /claude /COMMAND runs one there",
    "/help": "this list",
    "/exit": "leave (or Ctrl-D)",
}
LIVE = ("/model", "/mode", "/effort", "/btw", "/tasks")  # these do not have to wait for the end of a turn
SHOWN_EXCHANGES = 20  # of a continued session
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


def _choose_model(
    value: str, current: str, pick: Pick, out: Callable[[str], None], models: Options = MODEL_OPTIONS
) -> str | None:
    """The model to switch to: the one named, else one picked from the list. None means keep the current one."""
    if any(value == name for name, _ in models):
        return value
    # a reported id can carry a date or "[1m]"; a model that is not listed gets its own row
    current = re.sub(r"-\d{8}|\[\w+\]$", "", current)
    options = models
    if all(model_id != current for model_id, _ in options):
        options = [(current, f"{current:<18} current"), *options]
    try:
        model = resolve_model(value) if value else pick("Model", options, current)
    except LabError as exc:
        out(f"error: {exc}")
        return None
    if model is None:
        out(f"model: {current} (not changed)")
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


def pick_session(pick: Pick, current: str | None = None, search: str = "") -> Any:
    """An earlier session of this folder, or the one that `search` names if it names only one."""
    from claude_lab.agent_sdk.sessions import recent_sessions

    found = [s for s in recent_sessions(str(Path.cwd()), 200 if search else 20) if s.session_id != current]
    found = [s for s in found if search.lower() in s.summary.lower()]
    if search and len(found) == 1:
        return found[0].session_id
    rows = [(s.session_id, f"{_ago(s.last_modified):<8} {' '.join(s.summary.split())[:80]}") for s in found[:20]]
    return pick("Session", rows, None) if rows else None


async def sdk_chat(
    conversation: Any,
    progress: Progress,
    *,
    status: ChatStatus | None = None,
    first: str = "",
    read: Callable[[str], str] | None = None,
    out: Callable[[str], None] = print,
    answer: Callable[[str], None] | None = None,
    pick: Pick = pick_from_list,
    reader: Reader = make_reader,
    run: Callable[[str, str, ChatStatus], None] = run_command,
    outside: Callable[[Callable[[], Any]], Any] = lambda use_terminal: use_terminal(),
    give_back: Callable[[str], None] | None = None,
) -> float:
    """A chat like the `claude` command. `conversation` is an open agent_sdk.sessions.Conversation.

    Slash commands go to Claude Code: most over the SDK, those that need a screen (SCREENS) to its own one, which gets
    the terminal through `outside`. `first` is a message to start with; `give_back` gets one that was taken back.
    Returns the total cost.
    """
    from claude_lab.agent_sdk import engine
    from claude_lab.agent_sdk.options import claude_code_env
    from claude_lab.agent_sdk.sessions import exchanges
    from claude_lab.config import get_settings

    status = status or ChatStatus("agent")
    status.permission_mode = mode = conversation.permission_mode
    status.background = conversation.background
    status.conversation = conversation
    status.effort = conversation.effort or status.effort
    commands = dict(SDK_COMMANDS)
    for more in (ABOUT, conversation.commands, engine.SCREENS):
        commands |= {name: about for name, about in more.items() if name not in commands}
    read = read or reader(status, commands)
    answer = answer or out
    shell_output = last_note = ""

    async def read_context() -> None:
        with contextlib.suppress(Exception):  # only for the status bar; a dead process shows with the next message
            usage = await conversation.context()
            status.model, status.context, status.usage = usage["model"], usage["percentage"], usage

    reading_context = asyncio.create_task(read_context())  # takes a second or two: the user can type meanwhile

    def handle(event: Any) -> None:
        nonlocal mode, reading_context, last_note
        result = event.result
        repeated = result and result.text.strip() == last_note  # a hook that stops a message sends its reason twice
        if result and result.text and not result.interrupted and not result.failed and not repeated:
            with progress.paused():  # the spinner would take the text along to stderr
                answer(result.text)
                progress.agent_event(event)  # held until the answer is out: "done" goes below it
        else:
            progress.agent_event(event)
        last_note = event.text if event.kind == "note" else last_note
        if event.kind == "start":
            status.model = event.text or status.model
        if event.mode:
            status.permission_mode = mode = event.mode
        if result:
            reading_context = asyncio.create_task(read_context())
            status.cost += result.cost_usd
            status.turns += bool(result.num_turns)
            if result.failed and not result.interrupted:  # a limit or API error is not an answer
                try:
                    result.raise_for_error()
                except LabError as exc:
                    out(f"error: {exc}")

    async def next_line() -> str | None:
        reading = asyncio.ensure_future(_read_line(read))
        async for event in conversation.between_turns(reading):
            handle(event)
        return await reading

    async def set_mode(wanted: str) -> None:
        nonlocal mode
        try:
            mode = await conversation.switch_mode("default" if wanted == "manual" else wanted)
        except LabError as exc:
            out(f"error: {exc}")
        status.permission_mode = mode

    async def switch_model(value: str) -> None:
        await reading_context  # the list starts on the model in use
        known = {m["value"]: m.get("resolvedModel") or m["value"] for m in conversation.known_models}
        rows = [(m["value"], f"{m['displayName']:<24} {m.get('description', '')}") for m in conversation.known_models]
        current = next((v for v, full in known.items() if full == status.model and v != "default"), status.model)
        if model := await asyncio.to_thread(_choose_model, value, current, pick, out, rows or MODEL_OPTIONS):
            await conversation.switch_model(model)
            status.model, status.effort = known.get(model, model), conversation.effort or status.effort
            out(f"model: {status.model}")

    async def show_tasks() -> None:
        rows = [(task_id, f"stop: {about}") for task_id, about in conversation.background.items()]
        if not rows:
            out("no background tasks")
        elif task_id := await asyncio.to_thread(pick, "Background tasks", rows, None):
            await conversation.stop_task(task_id)

    async def change(command: str, value: str) -> None:
        """One of LIVE."""
        try:
            match command:
                case "/mode":
                    options = [(name, f"{name:<18} {about}") for name, about in PERMISSION_MODES.items()]
                    if wanted := value or await asyncio.to_thread(pick, "Mode", options, mode):
                        await set_mode(wanted)
                    out(f"mode: {mode}")
                case "/model":
                    await switch_model(value)
                case "/effort":
                    if effort := await asyncio.to_thread(_choose_effort, value, status, pick, out):
                        await conversation.switch_effort(None if effort == "default" else effort)
                        status.effort = conversation.effort or (None if effort == "default" else effort)
                        out(f"effort: {effort}")
                case "/btw":
                    out(f"btw, {value}\n{await conversation.aside(value)}" if value else "usage: /btw QUESTION")
                case "/tasks":
                    await show_tasks()
        except LabError as exc:
            out(f"error: {exc}")

    status.change = change

    def show_exchanges(found: list[Any]) -> None:
        for exchange in found[-SHOWN_EXCHANGES:]:
            out(f"{PROMPT}{exchange.question}")
            if exchange.answer:
                answer(exchange.answer)

    async def rewind() -> None:
        nonlocal reading_context
        past = exchanges(conversation.session_id)
        rows = [(n, " ".join(e.question.split())[:90]) for n, e in reversed(list(enumerate(past)))]
        number = await asyncio.to_thread(pick, "Go back to before", rows, None) if rows else None
        if number is None:
            out("nothing was taken back" if rows else "nothing to take back yet")
            return
        target = past[number]
        files = await conversation.files_since(target.message_id)
        what = "conversation"
        if files:
            options = [
                ("both", f"Conversation and files: {', '.join(Path(f).name for f in files)}"),
                ("conversation", "Only the conversation"),
                ("files", "Only the files"),
            ]
            what = await asyncio.to_thread(pick, "Take back what?", options, "both")
        with progress.working(label="going back…"):
            if what in ("both", "files"):
                await conversation.rewind_files(target.message_id)
            if what in ("both", "conversation"):
                await conversation.rewind(target.message_id)
        if what in ("both", "conversation"):
            progress.fresh()
            show_exchanges(past[:number])
            (give_back or out)(target.question)
            reading_context = asyncio.create_task(read_context())
        back = {"both": "the conversation and the files are", "files": "the files are", "conversation": "the chat is"}
        out(f"{back[what]} back to before: {rows[-1 - number][1]}" if what else "nothing was taken back")

    async def continue_with(switch: Any) -> None:
        """Another process takes over, maybe with another session."""
        nonlocal mode, reading_context
        before = exchanges(conversation.session_id)
        await switch
        status.permission_mode = mode = conversation.permission_mode
        status.background = conversation.background
        if (now := exchanges(conversation.session_id)) != before:
            progress.fresh()
            show_exchanges(now)
        reading_context = asyncio.create_task(read_context())  # it may have used another model

    async def may_close() -> bool:
        """Background tasks belong to the process, so they end with it."""
        if not (running := conversation.background):
            return True
        title = f"This stops what runs in the background: {'; '.join(running.values())}"
        return bool(await asyncio.to_thread(pick, title, [(False, "No, stay here"), (True, "Yes, stop it")], False))

    async def open_beside(line: str, command: str) -> None:
        outside(lambda: engine.open_beside(line, claude_code_env(get_settings())))
        await conversation.after_screen(command)
        if command == "/plugin":
            await talk("/reload-plugins")
        else:
            out("back in the lab")

    def own_screen(command: str) -> Callable[[Any], tuple[str | None, Path]]:
        def use(config: Any) -> tuple[str | None, Path]:
            left = outside(lambda: engine.open_screen(command, config, claude_code_env(get_settings())))
            return left.session_id, left.folder

        return use

    async def reported(request: Any) -> None:
        try:
            await request
        except LabError as exc:
            out(f"error: {exc}")

    async def talk(text: str) -> None:
        with progress.working(on_stop=lambda: asyncio.ensure_future(conversation.interrupt())):
            status.steer = lambda more: reported(conversation.steer(more))
            status.to_background = lambda: reported(conversation.to_background())
            try:
                async for event in conversation.stream(text):
                    handle(event)
            except LabError as exc:  # one failed turn must not end the chat
                out(f"error: {exc}")
            finally:
                status.steer = status.to_background = None

    show_exchanges(exchanges(conversation.session_id))
    out(f"/help lists the commands. {SDK_KEYS}")
    if first:
        out(f"{PROMPT}{first}")
    while (line := first or await next_line()) is not None:
        first = ""
        if not line:
            continue
        if line in ("/exit", "/quit", "exit", "quit"):
            break
        if status.permission_mode != mode:  # changed with Shift+Tab
            await set_mode(status.permission_mode or mode)
        commands.update({name: about for name, about in conversation.commands.items() if name not in commands})
        command, _, value = line.partition(" ")
        value = value.strip()
        needs_screen = command in engine.SCREENS and (
            command not in conversation.commands or (command in engine.ONLY_BARE and not value)
        )
        if command == "/help":
            own = SDK_COMMANDS | ABOUT
            rest = {name: " ".join(commands[name].split())[:90] for name in sorted(commands.keys() - own.keys())}
            out(f"{_help(own)}\n\nFrom Claude Code:\n{_help(rest)}\n\n{SDK_KEYS}")
            out("Shift+Tab changes the mode, Alt+Enter starts a new line.")
        elif command in LIVE:
            await change(command, value)
        elif command == "/plan":
            await set_mode("plan")
            if value:
                await talk(value)
            else:
                out(f"mode: {mode}")
        elif command == "/add-dir":
            folder = Path(value).expanduser().resolve()
            if not value or not folder.is_dir():
                out(f"error: {value or 'nothing'} is not a folder. Usage: /add-dir FOLDER")
                continue
            try:
                await conversation.add_folder(folder)
                out(f"Claude can work in {folder} too, for this session")
            except LabError as exc:
                out(f"error: {exc}")
        elif command == "/rewind":
            await reported(rewind())
        elif needs_screen and command in engine.BESIDE:
            await reported(open_beside(line, command))
        elif command in ("/resume", "/claude") or needs_screen:
            if command == "/resume":
                session = value or await asyncio.to_thread(pick_session, pick, conversation.session_id)
                switch = partial(conversation.switch_session, session, mode) if session else None
            else:
                switch = partial(conversation.hand_over, mode, own_screen(value if command == "/claude" else line))
            if not switch or not await may_close():
                continue
            try:
                await continue_with(switch())
            except LabError as exc:
                out(f"error: {exc}")
                return status.cost  # the old process is gone, and there is no new one
            if command in engine.MOVES_AWAY:
                break
            out(f"session: {conversation.session_id}" if command == "/resume" else "back in the lab")
        elif command in COMMANDS:
            run(command, value, status)
        elif line.startswith("!") and line[1:].strip():
            shell_output += await _run_shell(line[1:].strip(), progress, out)
        elif re.fullmatch(r"/[\w:.-]*", command) and command not in {name.split()[0] for name in commands}:
            out(
                f"unknown command {command}. Type /help for the list, or /claude {line} to try Claude Code's own screen"
            )
        else:
            if not line.startswith("/"):  # a command must stay the first thing in its message
                line, shell_output = shell_output + line, ""
            if line == "/clear":
                progress.fresh()
                out("new chat started")
            await talk(line)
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
            if chosen := _choose_model(value, status.model, pick, out):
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
