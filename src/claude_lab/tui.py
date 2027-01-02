"""The full-screen chat, laid out like Claude Dock: a header, a timeline of steps and answers, and a message box.

The chat loops in chat.py run behind it unchanged. They read, print and ask through functions passed to them, and
this app offers its own: `reader`, `out`, `answer`, `pick`, `write`, `show`, `approve`, `run_lab` and `progress`.
Those can be called from any thread; the ones that wait for the user must not be called from the app's own.
"""

import contextlib
import os
import queue
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from typing import Any, ClassVar

from prompt_toolkit.completion import CompleteEvent, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.history import FileHistory
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Input, Markdown, OptionList, Static, TextArea
from textual.widgets.option_list import Option
from textual.widgets.text_area import Selection

from claude_lab import statusline
from claude_lab.agent_sdk.runner import AgentEvent, AgentResult
from claude_lab.approvals import PERMISSION_MODES, Answer
from claude_lab.chat import LIVE, PROMPT
from claude_lab.common.safety import redact
from claude_lab.credentials import default_credentials_path
from claude_lab.keys import Keys
from claude_lab.keys import load as load_keys
from claude_lab.lab import COMMANDS, run_command
from claude_lab.messages_api.events import LoopEvent
from claude_lab.progress import SHELL_LINES, THINKING, Progress
from claude_lab.ui import (
    EFFORTS,
    ChatStatus,
    CommandCompleter,
    Options,
    approval_options,
    history_file,
    preview,
    printable,
    run_in_terminal,
)
from claude_lab.vim import Vim

GREY = "#8a8a90"
DARK = {
    "back": "#2b2b2e", "text": "#e8e8ea", "soft": "#a0a0a6", "chip": "#434347", "hover": "#5a5a60", "dim": "#8a8a90",
    "picked": "#5c4034", "line": "#505056", "deep": "#1f1f22", "row": "#38383c", "bad": "#e06c75", "good": "#4caf7d",
}  # fmt: skip
LIGHT = {
    "back": "#faf9f5", "text": "#1f1f22", "soft": "#5f5f66", "chip": "#e4e2da", "hover": "#d3d1c8", "dim": "#77777d",
    "picked": "#f3d9cd", "line": "#c9c7be", "deep": "#efede6", "row": "#e9e7df", "bad": "#b3313c", "good": "#23794b",
}  # fmt: skip
COLORBLIND = {"good": "#3f8fd6", "bad": "#d9822b"}


def palette(theme: str) -> dict[str, str]:
    """The colors for a theme of Claude Code: auto, dark, light, or one of their variants."""
    if theme == "auto":  # some terminals say what they look like
        theme = "light" if os.environ.get("COLORFGBG", "").rpartition(";")[2] in ("7", "15") else "dark"
    colors = LIGHT if theme.startswith("light") else DARK
    return colors | (COLORBLIND if "daltonized" in theme else {})


SHOWN_ITEMS = 120  # every widget on the screen makes each redraw slower
ANSWER_DELAY = 0.4  # seconds in which a new question takes no answer: those keys were meant for the message box
SETTINGS = (*LIVE, "/resume", "/rewind", "/claude")  # controls, not messages: not echoed
ESC_TWICE = 0.6  # seconds
PLACEHOLDER = "Ask Claude anything…  / for commands, @ for files"


def tokens(count: int) -> str:
    return f"{count / 1000:.0f}k" if count >= 10_000 else f"{count / 1000:.1f}k" if count >= 1000 else str(count)


def usage_line(result: AgentResult) -> str:
    """For example: 68k in (94% cached) · 212 out · 3.2s · $0.0123"""
    parts = [f"{result.duration_ms / 1000:.1f}s", f"${result.cost_usd:.4f}"]
    fields = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")
    fresh, cached, written, answered = (result.usage.get(name) or 0 for name in fields)
    if total := fresh + cached + written:
        parts = [f"{tokens(total)} in ({cached * 100 // total}% cached)", f"{tokens(answered)} out", *parts]
    return " · ".join(parts)


class Chip(Static):
    """A small button that types a command for the user."""

    def __init__(self, label: str, command: str, **kwargs: Any):
        super().__init__(Text(label), **kwargs)
        self.command = command

    def on_click(self) -> None:
        self.app.submit(self.command)  # type: ignore[attr-defined]


GTK_PASTE = """
import sys, gi
gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, Gtk
found = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD).wait_for_contents(Gdk.Atom.intern("image/png", False))
sys.stdout.buffer.write(found.get_data() if found else b"")
"""


def clipboard_image() -> Path | None:
    """The picture on the clipboard, saved as a file: Claude Code reads an @file that is an image."""
    commands = (
        ["wl-paste", "--type", "image/png"],
        ["xclip", "-selection", "clipboard", "-t", "image/png", "-o"],
        ["/usr/bin/python3", "-c", GTK_PASTE],  # most desktops have this without installing anything
    )
    for command in commands:
        if shutil.which(command[0]):
            data = b""
            with contextlib.suppress(subprocess.TimeoutExpired):
                data = subprocess.run(
                    command, capture_output=True, check=False, timeout=5, env=os.environ | {"GDK_BACKEND": "x11"}
                ).stdout
            if data.startswith(b"\x89PNG"):
                folder = Path(tempfile.mkdtemp(prefix="claude-lab-image-"))  # only for the owner
                (folder / "pasted.png").write_bytes(data)
                return folder / "pasted.png"
    return None


class SendButton(Static):
    def on_click(self) -> None:
        self.app.send_or_stop()  # type: ignore[attr-defined]


class Step(Vertical):
    """One tool call on one line. A click opens what it did and what came out."""

    def __init__(self, tool: str, detail: str, args: dict[str, Any], tool_id: str = "", *, subagent: bool = False):
        super().__init__(classes="subagent" if subagent else "")
        self.tool, self.detail, self.args, self.tool_id = tool, detail, args, tool_id
        self.output, self.color, self.done = "", GREY, False
        self._head, self._body = Static(classes="head"), Static(classes="body")

    def compose(self) -> ComposeResult:
        yield self._head
        yield self._body

    def on_mount(self) -> None:
        self._draw()

    def finish(self, output: str, *, is_error: bool = False) -> None:
        colors = self.app.look  # type: ignore[attr-defined]
        self.output, self.color, self.done = output, colors["bad" if is_error else "good"], True
        self.set_class(is_error or self.has_class("open"), "open")  # a failure shows itself
        self._draw()

    def _draw(self) -> None:
        arrow = "▾" if self.has_class("open") else "▸"
        self._head.update(
            Text.assemble(("● ", self.color), (f"{arrow} ", GREY), (self.tool, "bold"), f" {printable(self.detail)}")
        )
        if not self.has_class("open"):
            return
        body = Text()
        if self.args:
            colors = self.app.look  # type: ignore[attr-defined]
            shown = {"red": colors["bad"], "green": colors["good"]}
            for style, line in preview(self.tool, self.args):
                body.append(redact(line) + "\n", shown.get(style, style))
        if self.done:
            body.append("OUT ", "bold " + self.color)
            body.append(printable(self.output.rstrip()) or "(no output)")
        body.rstrip()
        self._body.update(body)

    def toggle(self, opened: bool | None = None) -> None:
        self.set_class(not self.has_class("open") if opened is None else opened, "open")
        self._draw()

    def on_click(self, event: events.Click) -> None:
        if event.widget is self._head:  # the body stays open, so its text can be selected
            self.toggle()


class Reply(Horizontal):
    """What Claude says, as Markdown. Text can be added while it is being written."""

    def __init__(self, text: str = "", *, writing: bool = False):
        super().__init__()
        self.text = self._shown = printable(text)
        self._writing = writing
        self._markdown = Markdown(self.text)

    def compose(self) -> ComposeResult:
        yield Static(Text("● ", GREY), classes="dot")
        yield self._markdown

    def on_mount(self) -> None:
        if self._writing or self.text != self._shown:  # a short answer can be complete by now
            self._timer = self.set_interval(0.1, self._flush)

    def add(self, delta: str) -> None:
        self.text += printable(delta)

    def finish(self, text: str | None = None) -> None:
        self.text, self._writing = self.text if text is None else printable(text), False

    async def _flush(self) -> None:
        """Redrawing for every few letters would be slow, so what came in is added ten times a second."""
        text, done = self.text, not self._writing
        if text.startswith(self._shown):
            if added := text[len(self._shown) :]:
                await self._markdown.append(added)
        else:
            await self._markdown.update(text)
        self._shown = text
        if done:
            self._timer.stop()


class Footnote(Static):
    """Tokens, time and cost under an answer. A click copies the answer."""

    def __init__(self, text: str, answer: str):
        super().__init__(Text(f"{text}   ⧉ copy" if answer else text))
        self.answer = answer

    def on_click(self) -> None:
        if self.answer:
            self.app.copy_to_clipboard(self.answer)


class Question(Vertical):
    """Waits for a choice, or for a line of text when there are no options. Esc cancels."""

    def __init__(self, title: str, options: Options | None, current: Any, answer: "Future[Any]", command: str = ""):
        super().__init__()
        self.command = command  # the line that opened a list of settings; "": Claude is asking, so it must be answered
        self._title, self._options, self._current, self.answer = title, options, current, answer
        self._since = time.monotonic()

    def compose(self) -> ComposeResult:
        yield Static(Text(printable(self._title)), classes="title")
        if self._options is None:
            yield Input()
            return
        yield OptionList(*(Option(Text(f"{n}. {printable(s)}")) for n, (_, s) in enumerate(self._options, 1)))

    def on_mount(self) -> None:
        values = [value for value, _ in self._options or []]
        if self._current in values:
            self.query_one(OptionList).highlighted = values.index(self._current)

    def take_focus(self) -> None:
        self.query_one("OptionList, Input").focus()

    def finish(self, value: Any) -> None:
        if not self.answer.done():
            self.answer.set_result(value)

    def _choose(self, index: int) -> None:
        if self._options and index < len(self._options) and time.monotonic() - self._since >= ANSWER_DELAY:
            self.finish(self._options[index][0])

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self._choose(event.option_index)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.finish(event.value)

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.finish("" if self._options is None else None)
        elif self._options and event.key in "123456789":
            event.stop()
            self._choose(int(event.key) - 1)

    def summary(self) -> str:
        """What stays on the screen."""
        value = self.answer.result()
        label = next((label for v, label in self._options or [] if v == value), value or "(cancelled)")
        return f"{self._title.splitlines()[-1]} → {' '.join(str(label).split())}"


class FilePicker(Vertical):
    """Browses any folder: typing filters, `/` or `~` goes elsewhere, Tab marks several, Esc closes."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up", "move(-1)", show=False),
        Binding("down", "move(1)", show=False),
        Binding("tab", "mark", show=False),
        Binding("escape", "close", show=False),
    ]

    class Picked(Message):
        def __init__(self, paths: list[Path]):
            super().__init__()
            self.paths = paths

    def __init__(self, folder: Path):
        super().__init__()
        self.folder, self.marked = folder, dict[Path, None]()  # a dict keeps the order of marking
        self._rows: list[Path] = []

    def compose(self) -> ComposeResult:
        yield Static(classes="title", markup=False)
        yield Input(placeholder="filter, or type a path: ../  ~/  /")
        yield OptionList()
        with Horizontal(classes="bar"):
            yield Static("Enter or click: open / select · Tab: select and go on · Esc: close", classes="hint")
            yield Static(classes="add")

    def on_mount(self) -> None:
        self.query_one(OptionList).can_focus = False  # the keyboard stays in the filter
        self.query_one(Input).focus()
        self._list()

    def _list(self, highlighted: int | None = None) -> None:
        typed = self.query_one(Input).value.lower()
        try:
            found = [p for p in self.folder.iterdir() if typed in p.name.lower()]
        except OSError as exc:
            found = []
            self.app.notify(str(exc), severity="error")
        found = [p for p in found if typed.startswith(".") or not p.name.startswith(".")]
        found.sort(key=lambda p: (not p.is_dir(), p.name.lower()))
        self._rows = ([] if typed else [self.folder.parent]) + found[:500]
        options = self.query_one(OptionList)
        options.clear_options()
        options.add_options(Option(self._label(p)) for p in self._rows)
        first_match = 0 if typed or len(self._rows) < 2 else 1
        options.highlighted = (first_match if highlighted is None else highlighted) if self._rows else None
        self.query_one(".title", Static).update(str(self.folder))
        self.query_one(".add", Static).update(f"Add {len(self.marked)} selected" if self.marked else "")

    def _label(self, path: Path) -> Text:
        if path == self.folder.parent:
            return Text("  ../")
        if path.is_dir():
            return Text(f"  {printable(path.name)}/", "bold")
        return Text(f"{'☑' if path in self.marked else '☐'} {printable(path.name)}")

    def on_input_changed(self, event: Input.Changed) -> None:
        head, slash, tail = event.value.rpartition("/")
        if slash:
            folder = Path(os.path.normpath(self.folder / Path(head or "/").expanduser()))
            if folder.is_dir():
                self.folder = folder
                event.input.value = tail
                return
        self._list()

    def on_input_submitted(self) -> None:
        self._take(self.query_one(OptionList).highlighted, done=True)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self._take(event.option_index, done=False)

    def on_click(self, event: events.Click) -> None:
        if event.widget and event.widget.has_class("add") and self.marked:
            self.post_message(self.Picked(list(self.marked)))

    def _take(self, index: int | None, *, done: bool) -> None:
        """Open a folder, or select a file; `done` hands over what is selected."""
        if index is None:
            return
        path = self._rows[index]
        if path.is_dir():
            self.folder = path
            box = self.query_one(Input)
            if box.value:
                box.value = ""  # which lists the folder
            else:
                self._list()
        elif done:
            self.post_message(self.Picked(list(self.marked) or [path]))
        else:
            if self.marked.pop(path, path) is path:
                self.marked[path] = None
            self._list(index)

    def action_move(self, step: int) -> None:
        options = self.query_one(OptionList)
        if self._rows:
            options.highlighted = ((options.highlighted or 0) + step) % len(self._rows)

    def action_mark(self) -> None:
        index = self.query_one(OptionList).highlighted
        if index is not None and not self._rows[index].is_dir():
            self._take(index, done=False)
            self.action_move(1)

    def action_close(self) -> None:
        self.remove()
        self.app.query_one(Composer).focus()


class Composer(TextArea):
    """The message box: Enter sends, Up and Down bring back earlier messages, and `/` and `@` open a menu."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up", "previous", show=False),
        Binding("down", "next", show=False),
        Binding("ctrl+d", "leave_or_delete", show=False),
        Binding("ctrl+z", "app.suspend_process", show=False),
    ]

    def __init__(self) -> None:
        super().__init__(compact=True, highlight_cursor_line=False, placeholder=PLACEHOLDER)
        self.completer: CommandCompleter | None = None
        self._found: list[Completion] = []
        self._moved = False  # the user went through the menu, so its choice counts
        self._history: list[str] | None = None  # newest first
        self._at = -1
        self._searched = ""  # what Ctrl+R looks for
        self._stash = ""
        self.next_prompt = ""  # shown in the empty box
        self.vim: Vim | None = None
        self._vim_at = 0  # in a visual mode the cursor is at the end of the selection, not here

    @property
    def menu(self) -> OptionList:
        return self.app.query_one("#menu", OptionList)

    def set_text(self, text: str) -> None:
        self.text = text
        self.move_cursor(self.document.end)

    # ---- the menu
    def on_text_area_changed(self) -> None:
        self.refresh_menu()

    def _before_cursor(self) -> str:
        return self.document.get_text_range((0, 0), self.cursor_location)

    def refresh_menu(self) -> None:
        before = self._before_cursor()
        wanted = self.completer and self._at < 0  # a recalled message is not being typed
        found = self.completer.get_completions(Document(before), CompleteEvent()) if self.completer and wanted else ()
        self._found, self._moved = list(found), False
        self.menu.clear_options()
        self.menu.add_options(
            Option(Text.assemble(c.display_text, "  ", (" ".join(c.display_meta_text.split()), GREY)))
            for c in self._found
        )
        self.menu.display = bool(self._found)
        self.menu.highlighted = 0 if self._found else None

    def close_menu(self) -> None:
        self._found = []
        self.menu.display = False

    def accept(self, index: int | None = None, *, send: bool) -> None:
        """Take a row of the menu. A command that needs nothing more is sent, if `send` is true."""
        found = self._found[self.menu.highlighted or 0 if index is None else index]
        before = self._before_cursor()
        after = self.text[len(before) :]
        word = found.text + ("/" if found.display_text.endswith("/") else "")
        text = before[: len(before) + found.start_position] + word
        command = text.startswith("/") and " " not in text
        if not send or not text.startswith("/") or (command and text in COMMANDS and COMMANDS[text].takes):
            self.set_text(text + (" " if command and not after else "") + after)
            return
        self.app.submit(text)  # type: ignore[attr-defined]
        self.clear()

    # ---- keys
    async def _on_key(self, event: events.Key) -> None:
        known = self.completer.commands if self.completer else {}
        if self._vim_key(event):
            pass
        elif event.key in ("tab", "right") and self.next_prompt and not self.text:
            self.set_text(self.next_prompt)
        elif event.key == "enter" and self._before_cursor().endswith("\\"):
            self.action_delete_left()
            self.insert("\n")
        elif event.key == "enter":
            typed = self._before_cursor()
            half_typed = typed.startswith("@") or " @" in typed or (" " not in typed and typed not in known)
            if self._found and (self._moved or half_typed):
                self.accept(send=True)
            else:
                self.action_send()
        elif event.key == "tab" and self._found:
            self.accept(send=False)
        elif event.key == "escape" and self._found:
            self.close_menu()
        else:
            if event.is_printable or event.key == "backspace":
                self._at = -1
            await super()._on_key(event)
            return
        event.stop()
        event.prevent_default()

    def _vim_key(self, event: events.Key) -> bool:
        key = "escape" if event.key == "escape" else event.character if event.is_printable else None
        if not self.vim or not key or (key == "escape" and self._found):
            return False
        mode, text = self.vim.mode, self.text
        at = self._vim_at if mode.startswith("visual") else self._index(self.cursor_location)
        if mode == "normal" and key == "/":
            self.action_search()
            return True
        place = self.vim.press(key, text, at)
        if place is None:
            return False
        if mode == "normal" and key in "jk" and place == (text, at) and (not text or self._at >= 0):  # at an edge
            self._recall(1 if key == "k" else -1)
            return True
        self._show_vim(*place)
        return True

    def _index(self, place: tuple[int, int]) -> int:
        row, column = place
        return sum(len(line) + 1 for line in self.text.split("\n")[:row]) + column

    def _place(self, index: int) -> tuple[int, int]:
        before = self.text[:index].split("\n")
        return len(before) - 1, len(before[-1])

    def _show_vim(self, text: str, at: int) -> None:
        if text != self.text:
            self.replace(text, (0, 0), self.document.end)
        self._vim_at, place = at, self._place
        if self.vim and self.vim.mode.startswith("visual"):
            first, last = self.vim.selection(text, at)
            self.selection = Selection(place(first), place(min(last, len(text))))
        else:
            self.move_cursor(place(at))

    # ---- what keys.py names
    def action_send(self) -> None:
        if self.text.strip():
            self.app.submit(self.text)  # type: ignore[attr-defined]
            self.clear()
            if self.vim:
                self.vim.forget()

    def action_newline(self) -> None:
        self.insert("\n")

    def action_clear_box(self) -> None:
        self.clear()

    def action_effort_up(self, step: int = 1) -> None:
        levels = list(EFFORTS)[1:]
        effort = self.app.status.effort  # type: ignore[attr-defined]
        now = levels.index(effort) if effort in levels else levels.index("medium")
        wanted = levels[max(0, min(now + step, len(levels) - 1))]
        self.app.submit(f"/effort {wanted}")  # type: ignore[attr-defined]

    def action_effort_down(self) -> None:
        self.action_effort_up(-1)

    def _move_in_menu(self, step: int) -> bool:
        if self._found:
            self.menu.highlighted = ((self.menu.highlighted or 0) + step) % len(self._found)
            self._moved = True
        return bool(self._found)

    def _earlier(self) -> list[str]:
        if self._history is None:
            self._history = list(FileHistory(str(history_file())).load_history_strings())
        return self._history

    def _recall(self, step: int) -> None:
        self._at = max(-1, min(self._at + step, len(self._earlier()) - 1))
        self.set_text(self._earlier()[self._at] if self._at >= 0 else "")

    def action_search(self) -> None:
        """The newest earlier message with the typed text in it; again for the one before."""
        if self._at < 0:
            self._searched = self.text
        found = (n for n, line in enumerate(self._earlier()) if n > self._at and self._searched in line)
        if (at := next(found, None)) is None:
            self.app.notify(f"No earlier message with {self._searched!r}")
            return
        self._at = at
        self.set_text(self._earlier()[at])

    def action_stash(self) -> None:
        """Put the text aside, or bring it back into an empty box."""
        if self.text or self._stash:
            kept, self._stash = self._stash, self.text
            self.set_text(kept)
            self.app.notify("Put aside. Ctrl+S brings it back" if self._stash else "Brought back")

    def action_edit_outside(self) -> None:
        editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "nano"
        with tempfile.NamedTemporaryFile("w+", suffix=".md", prefix="claude-lab-") as file:
            file.write(self.text)
            file.flush()
            with self.app.suspend():
                run_in_terminal([*shlex.split(editor), file.name], os.environ)
            self.set_text(Path(file.name).read_text().rstrip("\n"))  # by name: many editors replace the file

    def attach(self, name: str) -> None:
        """Name a file in the message. Only an @ at the start of a word counts."""
        before = self._before_cursor()
        space = " " if before and not before[-1].isspace() else ""
        self.insert(f'{space}@"{name}" ' if " " in name else f"{space}@{name} ")

    def action_paste_image(self) -> None:
        if image := clipboard_image():
            self.attach(str(image))
        else:
            self.action_paste()

    def remember(self, text: str) -> None:
        FileHistory(str(history_file())).store_string(text)
        self._history, self._at = None, -1

    def action_previous(self) -> None:
        if self._move_in_menu(-1):
            return
        if self.cursor_location[0] == 0 and (not self.text or self._at >= 0):
            self._recall(1)
        else:
            self.action_cursor_up()

    def action_next(self) -> None:
        if self._move_in_menu(1):
            return
        if self._at >= 0 and self.cursor_at_last_line:
            self._recall(-1)
        else:
            self.action_cursor_down()

    def action_leave_or_delete(self) -> None:
        if self.text:
            self.action_delete_right()
        else:
            self.app.leave()  # type: ignore[attr-defined]


class ScreenProgress(Progress):
    """What the chat loops report, drawn by the app instead of printed."""

    def __init__(self, app: "ChatApp"):
        super().__init__(enabled=False, color=False)
        self._app = app

    @contextmanager
    def working(self, on_stop: Callable[[], object] | None = None, label: str = THINKING) -> Iterator[None]:
        self._app.ui(self._app.start_work, on_stop, label)
        try:
            yield
        finally:
            self._app.ui(self._app.end_work)

    @contextmanager
    def paused(self) -> Iterator[None]:
        yield  # a question has its own place on the screen

    def fresh(self) -> None:
        self._app.ui(self._app.empty)

    def agent_event(self, e: AgentEvent) -> None:
        self._app.ui(self._app.show_event, e)

    def shell_output(self, command: str, output: str, out: Callable[[str], None]) -> None:
        if len(output.splitlines()) > SHELL_LINES:
            self._app.ui(self._app.show_shell, command, output)
        else:
            out(output)

    def loop_event(self, e: LoopEvent) -> None:
        if self._app.stopping:  # the loop drops the turn, as it does for Ctrl-C in a plain terminal
            raise KeyboardInterrupt
        self._app.ui(self._app.show_loop_event, e)


class ChatApp(App[None]):
    """`chat` is the chat loop, called with this app once the screen is up. The app closes when it returns."""

    ENABLE_COMMAND_PALETTE = False
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "escape", show=False),
    ]
    CSS = """
    Screen { background: $lab-back; color: $lab-text; layers: base; }
    #header { height: 3; padding: 1 2 0 2; }
    #title { width: auto; max-width: 50%; text-style: bold; text-wrap: nowrap; text-overflow: ellipsis; }
    #folder { width: 1fr; padding: 0 2; color: $lab-soft; text-wrap: nowrap; text-overflow: ellipsis; }
    Chip { width: auto; height: 1; margin-right: 1; padding: 0 1; background: $lab-chip; }
    Chip:hover, SendButton:hover { background: $lab-hover; }
    #timeline { width: 100%; padding: 0 2; }
    #items { height: auto; min-height: 100%; }
    * { scrollbar-size-vertical: 1; scrollbar-color: $lab-hover; scrollbar-color-hover: $lab-dim;
        scrollbar-color-active: #d97757; scrollbar-background: $lab-back; scrollbar-background-hover: $lab-back;
        scrollbar-background-active: $lab-back; }
    OptionList > .option-list--option-highlighted, OptionList:focus > .option-list--option-highlighted
        { background: $lab-picked; color: $lab-text; text-style: bold; }
    .user { margin: 1 0; padding: 0 1; border: round $lab-line; }
    .notice { color: $lab-soft; margin: 0 0 1 2; }
    .error { color: $lab-bad; }
    .call { margin: 1 0 0 2; padding: 0 1; background: $lab-deep; }
    Step { height: auto; }
    Step.subagent { margin-left: 4; }
    Step .head { text-wrap: nowrap; text-overflow: ellipsis; }
    Step .head:hover { background: $lab-row; }
    Step .body { display: none; margin: 0 0 0 4; padding: 0 1; background: $lab-deep; }
    Step.open .body { display: block; }
    Reply { height: auto; margin-top: 1; }
    Reply .dot { width: 2; }
    Reply Markdown { width: 1fr; height: auto; margin: 0; padding: 0; background: transparent; }
    Footnote { color: $lab-dim; margin: 0 0 1 2; }
    Footnote:hover { color: $lab-text; }
    Question { height: auto; margin: 0 0 1 2; padding: 0 1; border: round #d97757; }
    Question OptionList { height: auto; max-height: 14; border: none; padding: 0; background: transparent; }
    Question .title { text-style: bold; }
    #working { height: 1; margin: 0 3; color: #d97757; }
    #queued { height: auto; max-height: 4; margin: 0 3; color: $lab-soft; display: none; }
    #menu { height: auto; max-height: 9; margin: 0 2; border: round $lab-line; background: transparent; display: none; }
    FilePicker { height: 18; margin: 0 2; padding: 0 1; border: round #d97757; }
    FilePicker .title { text-style: bold; text-wrap: nowrap; text-overflow: ellipsis; }
    FilePicker Input { height: 1; border: none; padding: 0; background: $lab-deep; }
    FilePicker OptionList { height: 1fr; border: none; padding: 0; background: transparent; }
    FilePicker .bar { height: 1; }
    FilePicker .hint { width: 1fr; color: $lab-soft; }
    FilePicker .add { width: auto; background: #d97757; color: #ffffff; text-style: bold; }
    #older { display: none; color: $lab-dim; }
    #composer { height: auto; margin: 0 1 1 1; padding: 0 1; border: round $lab-line; }
    #composer:focus-within { border: round #d97757; }
    Composer { height: auto; min-height: 2; max-height: 10; background: transparent; }
    #toolbar { height: 1; }
    #meter { width: 1fr; text-align: right; color: $lab-soft; padding-right: 1; }
    SendButton { width: 5; text-align: center; background: #d97757; color: #ffffff; text-style: bold; }
        #statusline { height: auto; max-height: 5; margin: 0 2 1 2; display: none; }
    """

    def __init__(self, chat: Callable[["ChatApp"], Awaitable[object]], *, sessions: bool = False):
        self.look = DARK
        super().__init__()
        self._chat, self._sessions = chat, sessions
        self._keys = Keys()
        self._applied: dict[str, Any] | None = None  # the settings of Claude Code that the screen follows
        self._described: Any = None  # what the status line was last told
        self._described_at = 0.0
        self.error: Exception | None = None  # what ended the chat, for the caller to report
        self.progress = ScreenProgress(self)
        self.status = ChatStatus("")
        self.stopping = False
        self._lines: queue.Queue[str | None] = queue.Queue()  # None: the user leaves
        self._queued: list[str] = []  # the same lines, to show them
        self._questions: list[Question] = []
        self._steps: list[Step] = []  # still running
        self._reply: Reply | None = None  # being written
        self._last_text, self._line = "", ""
        self._busy, self._leaving = False, False
        self._on_stop: Callable[[], object] | None = None
        self._last_esc = 0.0
        self._label, self._since = "starting…", time.monotonic()

    def get_theme_variable_defaults(self) -> dict[str, str]:
        return {f"lab-{name}": color for name, color in self.look.items()}

    async def on_event(self, event: events.Event) -> None:
        if not (isinstance(event, events.Key) and not event.is_forwarded and self._use_key(event.key)):
            await super().on_event(event)

    def _use_key(self, key: str) -> bool:
        in_box = self.focused is not None and self.focused is getattr(self, "composer", None)
        if in_box and key == "ctrl+x" and self.composer.selected_text:
            return False  # cuts
        action = self._keys.press(key)
        if not action or (action.startswith("box:") and not in_box):
            return action == ""
        if action.startswith("submit:"):
            self.submit(action.removeprefix("submit:"))
        else:
            target = self.composer if action.startswith("box:") else self
            getattr(target, f"action_{action.removeprefix('box:')}")()
        return True

    def _follow_settings(self, settings: dict[str, Any]) -> None:
        """Theme, vim keys, own keys and status line, as set for Claude Code."""
        self._applied = settings
        self.look = palette(str(settings.get("theme") or "dark"))
        self.theme = "textual-light" if self.look["back"] == LIGHT["back"] else "textual-dark"
        self.refresh_css()
        if settings.get("editorMode") != "vim":
            self.composer.vim = None
        elif not self.composer.vim:
            self.composer.vim = Vim(settings.get("vimInsertModeRemaps") or {})
        self._keys, problem = load_keys(default_credentials_path().with_name("keybindings.json"))
        if problem:
            self.notice(problem, "error")
        self._described = None

    def _draw_statusline(self) -> None:
        settings = self._applied or {}
        line = settings.get("statusLine") or {}
        shown = bool(line.get("command")) and not settings.get("disableAllHooks")
        self.query_one("#statusline").display = shown
        if not shown:
            return
        vim = self.composer.vim.mode if self.composer.vim else None
        status = self.status
        now = (status.model, status.permission_mode, status.effort, status.cost, status.turns, status.context, vim)
        every = line.get("refreshInterval")
        if now == self._described and not (every and time.monotonic() - self._described_at >= max(1, every)):
            return
        self._described, self._described_at = now, time.monotonic()

        async def fill() -> None:
            padding = int(line.get("padding") or 0)
            text = await statusline.run(line["command"], statusline.describe(status, vim), self.size.width - 4)
            self.query_one("#statusline", Static).update(Text.from_ansi(text))
            self.query_one("#statusline").styles.padding = (0, padding)

        self.run_worker(fill(), exclusive=True, group="statusline", exit_on_error=False)

    def compose(self) -> ComposeResult:
        with Horizontal(id="header"):
            yield Static("New chat", id="title", markup=False)
            yield Static(id="folder", markup=False)
            yield Chip("+ New", "/clear")
            if self._sessions:
                yield Chip("Sessions", "/resume")
        with VerticalScroll(id="timeline", can_focus=False):
            yield Static("Earlier messages are hidden here. Claude still has them.", id="older")
            yield Vertical(id="items")  # as high as the screen, so that a short chat starts at the top
        yield Static(id="working")
        yield Static(id="queued", markup=False)
        yield OptionList(id="menu")
        with Vertical(id="composer"):
            yield Composer()
            with Horizontal(id="toolbar"):
                yield Chip("+ File", "/attach")
                yield Chip("", "/mode", id="mode")
                yield Chip("", "/model", id="model")
                yield Chip("", "/effort", id="effort")
                yield Static(id="meter", markup=False)
                yield SendButton("↑", id="send", markup=False)
        yield Static(id="statusline")

    def on_mount(self) -> None:
        self.timeline = self.query_one("#timeline", VerticalScroll)
        self.timeline.anchor()
        self.items = self.query_one("#items", Vertical)
        self.composer = self.query_one(Composer)
        self.query_one("#menu").can_focus = False
        self.composer.focus()
        self._draw_status()
        self.set_interval(0.25, self._draw_status)
        self.run_worker(self._run_chat(), exit_on_error=False)

    async def _run_chat(self) -> None:
        try:
            await self._chat(self)
        except Exception as exc:
            self.error = exc
        finally:
            self._release()
            self.exit()

    def _release(self) -> None:
        """Nobody will type or answer any more. A thread that still waited for it would keep the program alive."""
        self._leaving = True
        for question in list(self._questions):
            question.finish(None)
        self._lines.put(None)

    # ---- offered to the chat loops
    def ui(self, call: Callable[..., None], *args: Any) -> None:
        """Run something that changes the screen, from any thread."""
        if threading.get_ident() == self._thread_id:
            call(*args)
        elif self.is_running:
            self.call_from_thread(call, *args)

    def reader(self, status: ChatStatus, commands: dict[str, str]) -> Callable[[str], str]:
        self.status = status
        self.composer.completer = CommandCompleter(commands, PERMISSION_MODES if status.permission_mode else None)
        self._label = ""
        return self._read

    def _read(self, prompt: str) -> str:
        line = self._lines.get()
        if line is None:
            self._lines.put(None)  # whoever reads again has to leave too
            raise EOFError
        self.ui(self._sent, line)
        return line

    def out(self, text: str) -> None:
        if text.startswith(PROMPT):  # the last question of a resumed session
            self.ui(self._show_user, text.removeprefix(PROMPT))
        else:
            self.ui(self.notice, text, "error" if text.startswith("error:") else "")

    def answer(self, text: str) -> None:
        self.ui(self._show_answer, text)

    def show(self, tool: str, args: dict[str, Any]) -> None:
        """What a tool wants to do, above the question about it."""
        if tool == "Plan":
            self.ui(self._add, Reply(str(args.get("plan", ""))))
            return
        lines = [Text(line, style) for style, line in preview(tool, args)]
        self.ui(self._add, Static(Text("\n").join(lines), classes="call"))

    def pick(self, title: str, options: Options, current: Any = None) -> Any:
        return self._ask(title, options, current)

    def choose(self, title: str, options: Options, current: Any = None) -> Any:
        """A list the user asked for, so anything else they do closes it."""
        return self._ask(title, options, current, self._line)

    def write(self, question: str) -> str:
        return self._ask(question, None, None) or ""

    def approve(self, tool: str, args: dict[str, Any], is_edit: bool) -> Answer:
        self.show(tool, args)
        return self.pick(f"Allow {tool}?", approval_options(tool, is_edit), Answer.ONCE) or Answer.NO

    def _ask(self, title: str, options: Options | None, current: Any, command: str = "") -> Any:
        question = Question(title, options, current, Future(), command)
        self.ui(self._open_question, question)
        if not self.is_running:
            return None
        value = question.answer.result()
        self.ui(self._close_question, question)
        return value

    def outside(self, use_terminal: Callable[[], Any]) -> Any:
        """Give the whole terminal to something else. From the app's own thread only."""
        with self.suspend():
            return use_terminal()

    def give_back(self, text: str) -> None:
        """A message that was taken back, to change and send again."""
        self.ui(self.composer.set_text, text)

    def run_lab(self, name: str, text: str, status: ChatStatus) -> None:
        """A demo of the lab gets the whole terminal, then the chat comes back."""
        if COMMANDS[name].takes and not text:
            self.out(f"usage: {name} {COMMANDS[name].takes}")
        else:
            self.ui(self._run_outside, name, text, status)

    def _run_outside(self, name: str, text: str, status: ChatStatus) -> None:
        with self.suspend():
            run_command(name, text, status)
            if COMMANDS[name].argv[-1] != "chat":
                with contextlib.suppress(EOFError, KeyboardInterrupt):
                    input("\nEnter goes back to the chat ")

    # ---- the timeline (these run in the app's thread)
    def _add(self, widget: Widget) -> None:
        self.items.mount(widget)
        if old := self.items.children[:-SHOWN_ITEMS]:
            self.items.remove_children(old)
            self.query_one("#older").display = True

    def empty(self) -> None:
        self.items.remove_children()
        self.query_one("#older").display = False
        self._steps, self._reply, self._last_text = [], None, ""
        self.query_one("#title", Static).update("New chat")

    def notice(self, text: str, kind: str = "") -> None:
        self._add(Static(Text(printable(text)), classes=f"notice {kind}"))

    def _show_user(self, line: str) -> None:
        self._add(Static(Text(printable(line)), classes="user"))
        title = self.query_one("#title", Static)
        if str(title.content) == "New chat" and not line.startswith(("/", "!")):
            title.update(printable(line).splitlines()[0][:80])

    def _sent(self, line: str) -> None:
        self._queued = self._queued[1:]
        self._last_text, self._line = "", line
        if line.partition(" ")[0] not in SETTINGS:
            self._show_user(line)
        self._draw_status()

    def _show_answer(self, text: str) -> None:
        if text.strip() != self._last_text:  # usually it is already there, written while it came in
            self._finish_reply(text)

    def _finish_reply(self, text: str | None = None) -> None:
        if self._reply:
            self._reply.finish(text)
        elif text and text.strip():
            self._add(Reply(text))
        self._reply, self._last_text = None, (text or "").strip()

    def show_event(self, e: AgentEvent) -> None:
        match e.kind:
            case "delta":
                if not self._reply:
                    self._reply = Reply(writing=True)
                    self._add(self._reply)
                self._reply.add(e.text)
                self._label = "writing…"
            case "text" if e.subagent:
                self.notice(e.text.strip())
            case "text":
                self._finish_reply(e.text)
                self._label = THINKING
            case "thinking" if e.text.strip():
                self.notice(f"✻ {' '.join(e.text.split())[:200]}")
            case "note":
                self.notice(e.text)
            case "tool_use":
                self._start_step(Step(e.tool or "", e.detail, e.args, e.tool_id, subagent=e.subagent))
            case "tool_result":
                self._finish_step(e.output or e.detail, e.is_error, e.tool_id)
            case "result" if e.result and e.result.interrupted:
                self._finish_reply()
                self.notice("Stopped. What should Claude do instead?")
            case "result" if e.result and e.result.num_turns and not e.result.failed:
                self._add(Footnote(usage_line(e.result), e.result.text))
                self._last_text = ""

    def show_shell(self, command: str, output: str) -> None:
        """A long output stays closed; a click or Ctrl+O opens it."""
        step = Step("Shell", f"{command}  (+{len(output.splitlines())} lines)", {})
        self._add(step)
        step.finish(redact(output))

    def show_loop_event(self, e: LoopEvent) -> None:
        match e.kind:
            case "tool_call":
                name, _, args = e.text.partition("(")
                self._start_step(Step(name, args.removesuffix(")"), {}))
            case "tool_result":
                self._finish_step(e.text, e.is_error, "")
            case "answer":
                self._finish_reply(e.text)
            case "done":
                self._add(Footnote(e.text, self._last_text))
            case "note" | "retry":
                self.notice(e.text, "error" if e.is_error else "")

    def _start_step(self, step: Step) -> None:
        self._steps.append(step)
        self._add(step)
        self._label = f"running {step.tool}…"

    def _finish_step(self, output: str, is_error: bool, tool_id: str) -> None:
        step = next((s for s in self._steps if s.tool_id == tool_id), None)
        if step:
            self._steps.remove(step)
            step.finish(output, is_error=is_error)
        self._label = THINKING

    # ---- questions
    def _open_question(self, question: Question) -> None:
        if self._leaving or (question.command and self._queued):  # something newer is waiting
            question.finish(None)
            return
        self._questions.append(question)
        self._add(question)
        self.timeline.anchor()
        if question.command or not self.composer.text:  # otherwise Enter, meant for the message, would answer it
            self.call_after_refresh(question.take_focus)

    def _close_question(self, question: Question) -> None:
        if question in self._questions:
            self._questions.remove(question)
            if not question.command:  # a setting reports itself
                self.notice(question.summary())
            question.remove()
        self.composer.focus()

    # ---- working and stopping
    def start_work(self, on_stop: Callable[[], object] | None, label: str) -> None:
        self._busy, self.stopping, self._on_stop = True, False, on_stop
        self._label, self._since = label, time.monotonic()
        self._draw_status()

    def end_work(self) -> None:
        self._busy, self.stopping, self._on_stop, self._label = False, False, None, ""
        self._finish_reply_if_cut()
        self._steps = []
        self._draw_status()

    def _finish_reply_if_cut(self) -> None:
        if self._reply:
            self._reply.finish()
            self._reply = None

    def _draw_status(self) -> None:
        if not self.is_running:  # closing: the timer can fire after the widgets are gone
            return
        status = self.status
        chat = status.conversation
        if chat and chat.settings is not self._applied:
            self._follow_settings(chat.settings)
        self._draw_statusline()
        self.composer.next_prompt = chat.suggestion if chat and not self._busy else ""
        hint = f"{self.composer.next_prompt}   (Tab)" if self.composer.next_prompt else PLACEHOLDER
        if self.composer.placeholder != hint:
            self.composer.placeholder = hint
        took = int(time.monotonic() - self._since)
        label = "waiting for your answer (Tab goes to the question)" if self._questions else self._label
        hint = " · Esc to stop" if self._busy and not self.stopping else ""
        spinner = "◐◓◑◒"[int(time.monotonic() * 4) % 4]
        self._set("#working", f"{spinner} {label} {took}s{hint}" if label else "")
        queued = self.query_one("#queued", Static)
        queued.display = bool(self._queued and self._label)
        self._set("#queued", "\n".join(f"queued: {' '.join(line.split())[:100]}" for line in self._queued))
        chips = {
            "mode": f"{status.permission_mode or status.approvals.mode} mode",
            "model": status.model.removeprefix("claude-") or "model",
            "effort": f"{status.effort or 'default'} effort",
        }
        for name, text in chips.items():
            self._set(f"#{name}", text)
        context = "" if status.context is None else f"{status.context:.0f}% context · "
        tasks = f"{len(status.background)} in background · " if status.background else ""
        vim = f"-- {self.composer.vim.mode.upper()} -- " if self.composer.vim else ""
        self._set("#meter", f"{vim}{tasks}{context}${status.cost:.4f}")
        self._set("#folder", str(Path.cwd()).replace(str(Path.home()), "~", 1))  # /cd can change it
        self._set("#send", "■" if self._busy else "↑")

    def _set(self, selector: str, text: str) -> None:
        widget = self.query_one(selector, Static)
        if str(widget.content) != text:
            widget.update(Text(text), layout=not selector.startswith(("#working", "#meter")))

    def _close_lists(self) -> list[str]:
        """Cancel the open lists of settings; returns the lines that had opened them."""
        lists = [q for q in self._questions if q.command and not q.answer.done()]
        for question in lists:
            question.finish(None)
        return [q.command for q in lists]

    def submit(self, line: str) -> None:
        line = line.strip()
        if line == "/attach":  # the screen's own: the chat loop never sees it
            self.toggle_files()
            return
        if not line or self._leaving or line in self._close_lists():  # a second click on a chip only closes
            return
        self.composer.remember(line)
        command, _, value = line.partition(" ")
        if command == "/copy":
            self._copy_answer(int(value) if value.strip().isdigit() else 1)
            return
        if self._busy and self.status.change and command in LIVE:
            self._line = line
            self.run_worker(self.status.change(command, value.strip()))
            return
        if self._busy and self.status.steer and not self._queued and not line.startswith(("/", "!")):
            self._finish_reply_if_cut()  # what is being written belongs above this message
            self._show_user(line)
            self.timeline.anchor()
            self.run_worker(self.status.steer(line))
            return
        self._queued.append(line)
        self.timeline.anchor()
        self._draw_status()
        self._lines.put(line)

    def _copy_answer(self, number: int) -> None:
        answers = [note.answer for note in self.query(Footnote) if note.answer]
        if 0 < number <= len(answers):
            self.copy_to_clipboard(answers[-number])
        else:
            self.notify("No such answer on the screen")

    def toggle_files(self) -> None:
        if opened := self.query(FilePicker):
            opened.first(FilePicker).action_close()
            return
        self.mount(FilePicker(Path.cwd()), before="#composer")

    def on_file_picker_picked(self, event: FilePicker.Picked) -> None:
        for path in event.paths:
            if path.is_relative_to(Path.cwd()):
                name = path.relative_to(Path.cwd()).as_posix()
            elif path.is_relative_to(Path.home()):
                name = f"~/{path.relative_to(Path.home()).as_posix()}"
            else:
                name = path.as_posix()
            self.composer.attach(name)
        self.query_one(FilePicker).action_close()

    def send_or_stop(self) -> None:
        if self._busy:
            self.action_stop()
        elif self.composer.text.strip():
            self.submit(self.composer.text)
            self.composer.clear()

    def action_stop(self) -> None:
        """Queued messages go back to the box: they were written for an answer that will not come."""
        self._close_lists()
        if not self._busy or self.stopping:
            return
        with contextlib.suppress(queue.Empty):
            while True:
                self._lines.get_nowait()
        if self._queued:
            self.composer.set_text("\n".join([*self._queued, self.composer.text]).strip())
            self._queued = []
        self.stopping, self._label = True, "stopping…"
        for question in list(self._questions):
            question.finish(None)
        if self._on_stop:
            self._on_stop()

    def leave(self) -> None:
        if self._leaving:  # asked twice: do not wait for Claude
            self.exit()
            return
        self.action_stop()
        self._release()

    # ---- keys
    async def action_quit(self) -> None:
        self.leave()

    def action_help_quit(self) -> None:
        """Ctrl+C, when no text is selected."""
        if self._busy and not self.stopping:
            self.action_stop()
        elif self.composer.text:
            self.composer.clear()
        else:
            self.leave()

    def action_next_mode(self) -> None:
        self.status.next_mode()
        self._draw_status()
        if self._busy and self.status.permission_mode:
            if self.status.change:
                self.run_worker(self.status.change("/mode", self.status.permission_mode))

    def action_escape(self) -> None:
        """Stops the turn. Twice without one: empties the box, or goes back in the conversation."""
        twice, self._last_esc = time.monotonic() - self._last_esc < ESC_TWICE, time.monotonic()
        if self._busy or not twice:
            self.action_stop()
        elif self.composer.text:
            self.composer.clear()
        elif self.status.permission_mode:  # only Claude Code can go back
            self.submit("/rewind")

    def action_redraw(self) -> None:
        self.refresh(layout=True)

    def action_stop_tasks(self) -> None:
        for task_id in self.status.background:
            self.run_worker(self.status.conversation.stop_task(task_id), exit_on_error=False)

    def action_to_background(self) -> None:
        if self._busy and self.status.to_background:
            self.run_worker(self.status.to_background())

    def action_toggle_steps(self) -> None:
        steps = list(self.query(Step))
        opened = not all(step.has_class("open") for step in steps)
        for step in steps:
            step.toggle(opened)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list.id == "menu":  # a click; the keyboard stays in the message box
            self.composer.accept(event.option_index, send=True)
            self.composer.focus()

    def copy_to_clipboard(self, text: str) -> None:
        """The terminal is asked to copy; GNOME's ignores that, so a clipboard program does it when there is one."""
        super().copy_to_clipboard(text)
        for command in (["wl-copy"], ["xclip", "-selection", "clipboard"]):
            if shutil.which(command[0]):
                subprocess.run(command, input=text.encode(), check=False, stderr=subprocess.DEVNULL)
                self.notify("Copied")
                return
        self.notify("Sent to the terminal. If nothing was copied, install wl-clipboard")


def run_chat(chat: Callable[[ChatApp], Awaitable[object]], *, sessions: bool = False) -> None:
    app = ChatApp(chat, sessions=sessions)
    app.run()
    if app.error:
        raise app.error
