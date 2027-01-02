"""How the CLI looks: rendered answers, tables, pick lists, approval questions and the chat line editor.

Everything degrades to plain text when output is not a terminal, so pipes and tests see no escape codes.
"""

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import CompleteEvent, Completer, Completion, PathCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition, has_completions
from prompt_toolkit.history import FileHistory
from prompt_toolkit.input import create_input
from prompt_toolkit.key_binding import KeyBindings, KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.shortcuts import choice
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.markdown import Markdown
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from claude_lab.approvals import CYCLE, PERMISSION_MODES, Answer, Approvals, Mode
from claude_lab.common.models import CATALOG, MODELS, OLDER


def is_tty() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def run_in_terminal(argv: list[str], env: Mapping[str, str]) -> None:
    """Give the terminal to another program until it ends. Ctrl-C is for that program."""
    # A handler, not SIG_IGN: the child would inherit "ignore".
    previous = signal.signal(signal.SIGINT, lambda *_: None)
    try:
        subprocess.run(argv, env=env, check=False)
    finally:
        signal.signal(signal.SIGINT, previous)


def show_answer(text: str) -> None:
    """The answer goes to stdout: rendered as Markdown on a terminal, untouched when piped."""
    if sys.stdout.isatty():
        Console().print(Markdown(text))
    else:
        print(text)


def show_json(text: str) -> None:
    if sys.stdout.isatty():
        Console().print(Syntax(text, "json", theme="ansi_dark", background_color="default"))
    else:
        print(text)


def show_table(title: str, rows: list[tuple[str, str]]) -> None:
    """Two columns, key and value. Plain `key: value` lines when piped."""
    if not sys.stdout.isatty():
        print("\n".join(f"{k}: {v}" for k, v in rows))
        return
    table = Table(title=title, title_style="bold", show_header=False, box=None, padding=(0, 2))
    table.add_column(style="cyan")
    table.add_column()
    for key, value in rows:
        table.add_row(key, value)
    Console().print(table)


Options = list[tuple[Any, str]]
Pick = Callable[[str, Options, Any], Any]

MODEL_OPTIONS: Options = [
    (m.id, f"{m.id:<18} {m.tier:<9} ${m.input_per_mtok:g} in / ${m.output_per_mtok:g} out per million tokens")
    for m in MODELS
]
MODE_OPTIONS: Options = [(m, f"{m:<10} {m.about}") for m in Mode]
EFFORTS = {
    "default": "leave it to the model and your settings",
    "low": "quick answers, fewest tokens",
    "medium": "in between",
    "high": "thinks longer",
    "xhigh": "for hard problems",
    "max": "no holding back, most tokens",
}
EFFORT_OPTIONS: Options = [(name, f"{name:<8} {about}") for name, about in EFFORTS.items()]


def pick(title: str, options: Options, current: Any = None) -> Any:
    """A list to choose from with the arrow keys or a number. None when cancelled, or when there is no terminal."""
    if not is_tty():
        return None
    keys = KeyBindings()
    keys.add("escape")(lambda event: event.app.exit(result=None))
    known = any(value == current for value, _ in options)
    try:
        return choice(
            f"{title}  (arrows or number, Enter to choose, Esc to cancel)",
            options=options,
            default=current if known else None,
            symbol="\u276f",
            key_bindings=keys,
            style=Style.from_dict({"selected-option": "bold ansicyan"}),
        )
    except (EOFError, KeyboardInterrupt):
        return None


PREVIEW_LINES = 40


def printable(text: str) -> str:
    """Text from a model or a tool must not be able to move the cursor and repaint a question."""
    return "".join(c if c.isprintable() or c in "\n\t" else "\ufffd" for c in text)


def preview(tool: str, args: dict[str, Any]) -> list[tuple[str, str]]:
    """(style, line) pairs showing what a call would do. A command is never cut: a hidden tail could be the harm."""

    def lines(text: Any, mark: str, style: str) -> list[tuple[str, str]]:
        rows = str(text).splitlines()
        out = [(style, f"{mark} {row}") for row in rows[:PREVIEW_LINES]]
        return out + ([("dim", f"  ... {len(rows) - PREVIEW_LINES} more line(s)")] if len(rows) > PREVIEW_LINES else [])

    if tool == "Bash":
        out = [("bold", f"$ {args.get('command', '')}")]
    elif tool == "Edit":
        out = [("bold", str(args.get("file_path", ""))), *lines(args.get("old_string", ""), "-", "red")]
        out += lines(args.get("new_string", ""), "+", "green")
        out += [("yellow", "in every place it occurs")] if args.get("replace_all") else []
    elif tool == "Write":
        out = [("bold", str(args.get("file_path", ""))), *lines(args.get("content", ""), "+", "green")]
    elif tool == "Plan":
        out = [("", line) for line in str(args.get("plan", "")).splitlines()]
    else:
        out = [("", json.dumps(args, indent=2, ensure_ascii=False, default=str))]
    return [(style, printable(line)) for style, line in out]


def approval_options(tool: str, is_edit: bool) -> Options:
    always = "Yes, and stop asking for edits (edit mode)" if is_edit else f"Yes, and allow {tool} for this session"
    return [(Answer.ONCE, "Yes"), (Answer.ALWAYS, always), (Answer.NO, "No")]


def ask_approval(tool: str, args: dict[str, Any], is_edit: bool, *, pick: Pick = pick) -> Answer:
    """Show the call and ask. Esc and Ctrl-C mean no."""
    console = Console()
    console.print()
    for style, line in preview(tool, args):
        console.print(Text(line, style=style))
    with contextlib.suppress(ImportError, OSError, ValueError):  # keys typed before the question are not an answer
        import termios

        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    return pick(f"Allow {tool}?", approval_options(tool, is_edit), Answer.ONCE) or Answer.NO


def ask_text(question: str) -> str:
    """A line typed by the user. Esc and Ctrl-C give an empty one."""
    keys = KeyBindings()
    keys.add("escape")(lambda event: event.app.exit(result=""))
    try:
        return PromptSession(key_bindings=keys).prompt(question)
    except (EOFError, KeyboardInterrupt):
        return ""


def show_call(tool: str, args: dict[str, Any]) -> None:
    """What a tool wants to do, above the question about it."""
    console = Console()
    console.print()
    if tool == "Plan":
        console.print(Markdown(str(args.get("plan", ""))))
        return
    for style, line in preview(tool, args):
        console.print(Text(line, style=style))


class StopKey:
    """Watches for Esc and Ctrl-C while Claude works. Needs a running event loop and a terminal."""

    def __init__(self, on_stop: Callable[[], object]):
        self._on_stop = on_stop
        self._open: contextlib.ExitStack | None = None

    def start(self) -> None:
        if self._open or not is_tty():
            return
        self._input = create_input()
        self._open = contextlib.ExitStack()
        self._open.enter_context(self._input.raw_mode())
        self._open.enter_context(self._input.attach(self._ready))

    def stop(self) -> None:
        if self._open:
            self._open.close()
            self._open = None

    def _ready(self) -> None:
        self._check(self._input.read_keys())
        # An arrow key starts with the Esc byte too: only when nothing follows was it the Esc key.
        asyncio.get_running_loop().call_later(0.1, self._flush)

    def _flush(self) -> None:
        if self._open:
            self._check(self._input.flush_keys())

    def _check(self, pressed: list[KeyPress]) -> None:
        if any(p.key in (Keys.Escape, Keys.ControlC) for p in pressed):
            self._on_stop()


@dataclass
class ChatStatus:
    """What the bottom bar of a chat shows. The chat loops keep it current."""

    model: str
    turns: int = 0
    cost: float = 0.0
    approvals: Approvals = field(default_factory=Approvals)
    permission_mode: str | None = None  # Claude Code's own mode; None in a Messages API chat
    context: float | None = None  # how full it is, in percent
    usage: dict[str, Any] = field(default_factory=dict)  # more about the context, as Claude Code reports it
    started: float = field(default_factory=time.monotonic)
    conversation: Any = None  # the open agent_sdk.sessions.Conversation; None in a Messages API chat
    effort: str | None = None  # None: the default

    background: dict[str, str] = field(default_factory=dict)  # running tasks, kept current by the conversation

    # set by a chat that can run some commands, such as /model, while Claude works
    change: Callable[[str, str], Any] | None = None
    # set while a turn runs that can take one more message
    steer: Callable[[str], Any] | None = None
    to_background: Callable[[], Any] | None = None  # Ctrl+B: what the turn waits for goes on by itself

    def next_mode(self) -> None:
        if self.permission_mode is None:
            self.approvals.mode = self.approvals.mode.next()
        else:  # a mode outside the cycle goes to its start
            here = CYCLE.index(self.permission_mode) if self.permission_mode in CYCLE else -1
            self.permission_mode = CYCLE[(here + 1) % len(CYCLE)]

    def line(self) -> str:
        mode = self.permission_mode or self.approvals.mode
        turns = f"{self.turns} turn(s) · ~${self.cost:.4f}"
        context = "" if self.context is None else f" · context {self.context:.0f}%"
        tasks = f" · {len(self.background)} in the background (/tasks)" if self.background else ""
        return f"{self.model} (/model) · {mode} mode (Shift+Tab){context}{tasks} · {turns}"


class CommandCompleter(Completer):
    """Completes /commands, and the values of /model and /mode."""

    def __init__(self, commands: dict[str, str], modes: dict[str, str] | None = None):
        self.commands = commands
        self.values = {
            "/model": {m.family: m.id for m in CATALOG.values()} | {m.short_name: m.id for m in OLDER},
            "/mode": modes or {m.value: m.about for m in Mode},
            "/effort": EFFORTS,
        }

    def get_completions(self, document, complete_event) -> Iterator[Completion]:
        last = document.text_before_cursor.rsplit(maxsplit=1)[-1:] or [""]
        if last[0].startswith("@") and not document.text_before_cursor.endswith(" "):
            yield from PathCompleter(expanduser=True).get_completions(Document(last[0][1:]), complete_event)
            return
        command, space, value = document.text_before_cursor.partition(" ")
        if not command.startswith("/"):
            return
        words, typed = (self.values.get(command, {}), value) if space else (self.commands, command)
        for word, about in words.items():
            if word.startswith(typed):
                yield Completion(word, -len(typed), display_meta=about)


def history_file() -> Path:
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "claude-lab"
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    return state / "history"


def make_reader(status: ChatStatus, commands: dict[str, str]) -> Callable[[str], str]:
    """A line reader: `input` when stdin is piped, otherwise an editor with history, a menu of /commands,
    a status bar, Shift+Tab to change the mode and Alt+Enter for a new line."""
    if not is_tty():
        return input
    keys = KeyBindings()

    @keys.add("escape", "enter")
    @keys.add("c-j")
    def _newline(event) -> None:
        event.current_buffer.insert_text("\n")

    @Condition
    def _half_command() -> bool:
        text = session.default_buffer.text
        return text.startswith("/") and " " not in text and text not in commands

    @keys.add("enter", filter=_half_command)  # as in Claude Code: Enter takes the first match
    def _complete_and_send(event) -> None:
        buffer = event.current_buffer
        state = buffer.complete_state
        found = state.current_completion if state else None
        found = found or next(iter(completer.get_completions(buffer.document, CompleteEvent())), None)
        if found:
            buffer.apply_completion(found)
        buffer.validate_and_handle()

    @keys.add("c-c", filter=Condition(lambda: bool(session.default_buffer.text)))  # clears; on an empty line leaves
    def _clear(event) -> None:
        event.current_buffer.reset()

    @keys.add("s-tab", filter=~has_completions)  # with the menu open it means "previous"
    def _next_mode(event) -> None:
        status.next_mode()
        event.app.invalidate()

    completer = CommandCompleter(commands, PERMISSION_MODES if status.permission_mode else None)
    session: PromptSession[str] = PromptSession(
        history=FileHistory(str(history_file())),
        completer=completer,
        complete_while_typing=True,
        key_bindings=keys,
        bottom_toolbar=lambda: f" {status.line()} · /help",
        refresh_interval=1,  # the status can change while the user types
        style=Style.from_dict({"prompt": "bold ansicyan", "bottom-toolbar": "noreverse bg:#222222 #aaaaaa"}),
    )

    def read(prompt: str) -> str:
        with patch_stdout(raw=True):  # what a background task prints goes above the line being typed
            return session.prompt([("class:prompt", prompt)])

    return read
