"""How the CLI looks: rendered answers, tables, pick lists, approval questions and the chat line editor.

Everything degrades to plain text when output is not a terminal, so pipes and tests see no escape codes.
"""

import contextlib
import json
import os
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.filters import has_completions
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.shortcuts import choice
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.markdown import Markdown
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from claude_lab.approvals import Answer, Approvals, Mode
from claude_lab.common.models import CATALOG


def is_tty() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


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
    for m in CATALOG.values()
]
MODE_OPTIONS: Options = [(m, f"{m:<10} {m.about}") for m in Mode]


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
    # Model-written text must not be able to move the cursor and repaint the question.
    return [(style, "".join(c if c.isprintable() or c in "\n\t" else "\ufffd" for c in line)) for style, line in out]


def ask_approval(tool: str, args: dict[str, Any], is_edit: bool, *, pick: Pick = pick) -> Answer:
    """Show the call and ask. Esc and Ctrl-C mean no."""
    console = Console()
    console.print()
    for style, line in preview(tool, args):
        console.print(Text(line, style=style))
    with contextlib.suppress(ImportError, OSError, ValueError):  # keys typed before the question are not an answer
        import termios

        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    always = "Yes, and stop asking for edits (edit mode)" if is_edit else f"Yes, and allow {tool} for this session"
    options = [(Answer.ONCE, "Yes"), (Answer.ALWAYS, always), (Answer.NO, "No")]
    return pick(f"Allow {tool}?", options, Answer.ONCE) or Answer.NO


@dataclass
class ChatStatus:
    """What the bottom bar of a chat shows. The chat loops keep it current."""

    model: str
    turns: int = 0
    cost: float = 0.0
    approvals: Approvals = field(default_factory=Approvals)

    def line(self) -> str:
        mode = self.approvals.mode
        return f"{self.model} (/model) · {mode} mode (Shift+Tab) · {self.turns} turn(s) · ~${self.cost:.4f}"


class CommandCompleter(Completer):
    """Completes /commands, and the values of /model and /mode."""

    def __init__(self, commands: dict[str, str]):
        self.commands = commands
        self.values = {
            "/model": {m.family: m.id for m in CATALOG.values()},
            "/mode": {m.value: m.about for m in Mode},
        }

    def get_completions(self, document, complete_event) -> Iterator[Completion]:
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

    @keys.add("s-tab", filter=~has_completions)  # with the menu open it means "previous"
    def _next_mode(event) -> None:
        status.approvals.mode = status.approvals.mode.next()
        event.app.invalidate()

    session: PromptSession[str] = PromptSession(
        history=FileHistory(str(history_file())),
        completer=CommandCompleter(commands),
        complete_while_typing=True,
        key_bindings=keys,
        bottom_toolbar=lambda: f" {status.line()} · /help",
        style=Style.from_dict({"prompt": "bold ansicyan", "bottom-toolbar": "noreverse bg:#222222 #aaaaaa"}),
    )
    return lambda prompt: session.prompt([("class:prompt", prompt)])
