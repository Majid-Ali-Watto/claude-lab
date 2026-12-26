"""Live progress for the CLI, in the style of the Claude Code terminal: a spinner while the model works
and one line per step (turn, tool call, result, retry, cost).

Progress goes to stderr and the final answer to stdout, so `claude-lab ... > answer.txt`
saves only the answer.
"""

import os
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TextIO

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.segment import Segment, Segments
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from claude_lab.agent_sdk.runner import AgentEvent
from claude_lab.messages_api.events import LoopEvent
from claude_lab.ui import StopKey, is_tty

THINKING = "thinking…"
SHELL_LINES = 10  # more than this would push the chat off the screen


class Progress:
    def __init__(self, stream: TextIO | None = None, *, enabled: bool = True, color: bool | None = None):
        self.stream = stream or sys.stderr
        self.enabled = enabled
        self.color = (self.stream.isatty() and "NO_COLOR" not in os.environ) if color is None else color
        self.console = Console(
            file=stream,  # None: sys.stderr at the time of printing, which the line editor replaces
            stderr=True,
            force_terminal=self.color,
            color_system="standard" if self.color else None,
            markup=False,
            highlight=False,
            emoji=False,
        )
        self._started = False  # a chat sends "start" every turn; show it once
        self._pending = ""  # main-agent text held back: if it is the last text, it is the answer, shown on stdout
        self._writing = ""  # that text while it is being written, shown above the spinner
        self._status: Live | None = None
        self._spinner = Spinner("dots", style="cyan")
        self._label, self._hint, self._since = THINKING, "", 0.0
        self._stop_key: StopKey | None = None
        self._held: list[tuple[RenderableType, tuple[str, ...]]] | None = None  # lines waiting for paused() to end

    @property
    def live(self) -> bool:
        """Is there a terminal to redraw?"""
        return self.enabled and self.color

    def _p(self, text: RenderableType, *styles: str) -> None:
        if self._held is not None:
            self._held.append((text, styles))
        elif self.enabled:
            self.console.print(text, style=" ".join(styles), soft_wrap=isinstance(text, str))

    @contextmanager
    def working(self, on_stop: Callable[[], object] | None = None, label: str = THINKING) -> Iterator[None]:
        """A spinner while a turn runs (terminals only). Step lines print above it.

        With on_stop, Esc and Ctrl-C call it instead of ending the program.
        """

        def stop() -> None:
            self._doing("stopping…")
            if on_stop:
                on_stop()

        self._stop_key = StopKey(stop) if on_stop else None
        self._label, self._writing, self._since = label, "", time.monotonic()
        self._hint = " · Esc to stop" if on_stop and is_tty() else ""
        if self._stop_key:
            self._stop_key.start()
        if self.live:
            self._status = Live(console=self.console, get_renderable=self._view, refresh_per_second=10, transient=True)
            self._status.start()
        try:
            yield
        finally:
            if self._status:
                self._status.stop()
            if self._stop_key:
                self._stop_key.stop()
            self._status = self._stop_key = None

    @contextmanager
    def paused(self) -> Iterator[None]:
        """Hold the spinner and step lines while the user answers a question, so nothing draws over it."""
        status, stop_key = self._status, self._stop_key
        if status:
            status.stop()
        if stop_key:
            stop_key.stop()
        self._held = []
        try:
            yield
        finally:
            held, self._held = self._held, None
            for text, styles in held:
                self._p(text, *styles)
            if stop_key:
                stop_key.start()
            if status:
                status.start()

    def fresh(self) -> None:
        """Another conversation starts here. The full-screen chat empties its screen; lines just go on."""

    def _doing(self, text: str) -> None:
        self._label = text

    def _view(self) -> RenderableType:
        """The end of the text being written, as much as fits, and the spinner with the time below it."""
        minutes, seconds = divmod(int(time.monotonic() - self._since), 60)
        took = f"{minutes}m {seconds:02}s" if minutes else f"{seconds}s"
        self._spinner.update(text=Text(f"{self._label} {took}{self._hint}", style="dim"))
        if not self._writing:
            return self._spinner
        lines = self.console.render_lines(Markdown(self._writing), pad=False)[-max(self.console.height - 4, 1) :]
        return Group(Segments([s for line in lines for s in (*line, Segment.line())]), self._spinner)

    def banner(self, title: str, **rows: str) -> None:
        if not self.enabled:
            return
        if self.color:
            body = "\n".join(f"{k:<8} {v}" for k, v in rows.items())
            self.console.print(Panel.fit(body, title=title, title_align="left", border_style="cyan"))
        else:
            self._p(f"{title}: " + ", ".join(f"{k} {v}" for k, v in rows.items()), "dim")

    def agent_event(self, e: AgentEvent) -> None:
        indent = "    " if e.subagent else ""
        if e.kind == "text" and not e.subagent:
            self._flush_text()
            self._pending = self._writing = e.text.strip()
            return
        if e.kind not in ("result", "mode"):
            self._flush_text()
        match e.kind:
            case "delta":
                self._writing += e.text
                self._doing("writing…")
            case "start" if not self._started:
                self._started = True
                self._p(f"● session started: {e.text}, {e.detail}", "dim")
            case "note":
                self._p(f"! {e.text}", "yellow")
            case "thinking" if e.text.strip():
                self._p(f"{indent}✻ thinking: {' '.join(e.text.split())[:100]}", "dim italic")
            case "text":
                self._p(f"{indent}● {e.text.strip()}", "bold")
            case "tool_use":
                label = f"subagent {e.tool}" if e.subagent else e.tool
                self._p(f"{indent}⏺ {label}({e.detail})", "cyan")
                self._doing(f"running {e.tool}…")
            case "tool_result":
                self._p(f"{indent}  ⎿ {e.detail or '(no output)'}", "red" if e.is_error else "dim")
                self._doing(THINKING)
            case "result" if e.result:
                r = e.result
                if r.interrupted:  # keep what was already on the screen
                    self._pending = self._pending or self._writing.strip()
                    self._flush_text()
                self._pending = self._writing = ""
                if not r.num_turns and not r.failed:
                    return  # a command such as /context, no turn of the model
                if r.interrupted:
                    self._p("⎿ interrupted: what should Claude do instead?", "yellow")
                    return
                head, style = (f"✘ stopped ({r.subtype})", "red") if r.failed else ("✔ done", "green")
                self._p(f"{head}: {r.num_turns} turn(s), {r.duration_ms / 1000:.1f}s, ${r.cost_usd:.4f}", style)

    def _flush_text(self) -> None:
        if self._pending:
            text, self._pending, self._writing = self._pending, "", ""
            if self._status and self._status.is_started:
                self._status.refresh()  # without this the text is on the screen twice for a moment
            if self.color:
                row = Table.grid(padding=(0, 1))
                row.add_row("●", Markdown(text))
                self._p(row)
            else:
                self._p(f"● {text}")
            self._doing(THINKING)

    def shell_output(self, command: str, output: str, out: Callable[[str], None]) -> None:
        """What a `!command` printed, cut short: the model still gets all of it."""
        rows = output.splitlines()
        if len(rows) > SHELL_LINES:
            output = "\n".join([*rows[:SHELL_LINES], f"… +{len(rows) - SHELL_LINES} lines"])
        out(output)

    def loop_event(self, e: LoopEvent) -> None:
        match e.kind:
            case "start" if not self._started:
                self._started = True
                self._p(f"● {e.text}", "dim")
            case "turn":
                self._p(f"● {e.text}", "dim")
                self._doing(THINKING)
            case "retry":
                self._p(f"↻ {e.text}", "yellow")
            case "note":
                self._p(f"! {e.text}", "red" if e.is_error else "yellow")
            case "tool_call":
                self._p(f"⏺ {e.text}", "cyan")
                self._doing("running tool…")
            case "tool_result":
                self._p(f"  ⎿ {e.text}", "red" if e.is_error else "dim")
            case "done":
                self._p(f"✔ {e.text}", "green")
