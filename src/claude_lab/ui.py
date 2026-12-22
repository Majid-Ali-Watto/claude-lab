"""How the CLI looks: rendered answers, tables and the chat line editor.

Everything degrades to plain text when output is not a terminal, so pipes and tests see no escape codes.
"""

import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import NestedCompleter
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.markdown import Markdown
from rich.syntax import Syntax
from rich.table import Table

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


@dataclass
class ChatStatus:
    """What the bottom bar of a chat shows. The chat loops keep it current."""

    model: str
    turns: int = 0
    cost: float = 0.0

    def line(self) -> str:
        return f"{self.model}  ·  {self.turns} turn(s)  ·  ~${self.cost:.4f}"


def history_file() -> Path:
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "claude-lab"
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    return state / "history"


def make_reader(status: ChatStatus, commands: list[str]) -> Callable[[str], str]:
    """A line reader: `input` when stdin is piped, otherwise an editor with history,
    tab completion of /commands, a status bar and Alt+Enter for a new line."""
    if not is_tty():
        return input
    keys = KeyBindings()

    @keys.add("escape", "enter")
    @keys.add("c-j")
    def _newline(event) -> None:
        event.current_buffer.insert_text("\n")

    models = dict.fromkeys(m.id for m in CATALOG.values())
    tree = {c: (models if c == "/model" else None) for c in commands}
    session: PromptSession[str] = PromptSession(
        history=FileHistory(str(history_file())),
        completer=NestedCompleter.from_nested_dict(tree),
        complete_while_typing=False,
        key_bindings=keys,
        bottom_toolbar=lambda: f" {status.line()}   |   Enter send · Alt+Enter new line · Tab complete · /help",
        style=Style.from_dict({"prompt": "bold ansicyan", "bottom-toolbar": "noreverse bg:#222222 #aaaaaa"}),
    )
    return lambda prompt: session.prompt([("class:prompt", prompt)])
