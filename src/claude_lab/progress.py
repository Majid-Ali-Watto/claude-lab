"""Live progress for the CLI, in the style of the Claude Code terminal: a spinner while the model works
and one line per step (turn, tool call, result, retry, cost).

Progress goes to stderr and the final answer to stdout, so `claude-lab ... > answer.txt`
saves only the answer.
"""

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TextIO

from rich.console import Console
from rich.panel import Panel
from rich.status import Status

from claude_lab.agent_sdk.runner import AgentEvent
from claude_lab.messages_api.events import LoopEvent

THINKING = "thinking…"


class Progress:
    def __init__(self, stream: TextIO | None = None, *, enabled: bool = True, color: bool | None = None):
        self.stream = stream or sys.stderr
        self.enabled = enabled
        self.color = (self.stream.isatty() and "NO_COLOR" not in os.environ) if color is None else color
        self.console = Console(
            file=self.stream,
            force_terminal=self.color,
            color_system="standard" if self.color else None,
            markup=False,
            highlight=False,
            emoji=False,
        )
        self._started = False  # a chat sends "start" every turn; show it once
        self._pending = ""  # main-agent text held back: if it is the last text, it is the answer, shown on stdout
        self._status: Status | None = None
        self._held: list[tuple[str, tuple[str, ...]]] | None = None  # lines waiting for paused() to end

    def _p(self, text: str, *styles: str) -> None:
        if self._held is not None:
            self._held.append((text, styles))
        elif self.enabled:
            self.console.print(text, style=" ".join(styles), soft_wrap=True)

    @contextmanager
    def working(self) -> Iterator[None]:
        """A spinner while a turn runs (terminals only). Step lines print above it."""
        if not (self.enabled and self.color):
            yield
            return
        self._status = self.console.status(THINKING, spinner="dots", spinner_style="cyan")
        self._status.start()
        try:
            yield
        finally:
            self._status.stop()
            self._status = None

    @contextmanager
    def paused(self) -> Iterator[None]:
        """Hold the spinner and step lines while the user answers a question, so nothing draws over it."""
        status = self._status
        if status:
            status.stop()
        self._held = []
        try:
            yield
        finally:
            held, self._held = self._held, None
            for text, styles in held:
                self._p(text, *styles)
            if status:
                status.start()

    def _doing(self, text: str) -> None:
        if self._status:
            self._status.update(text)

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
            self._pending = e.text.strip()
            return
        if e.kind != "result":
            self._flush_text()
        match e.kind:
            case "start" if not self._started:
                self._started = True
                self._p(f"● session started: {e.text}, {e.detail}", "dim")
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
                self._pending = ""
                r = e.result
                head, style = (f"✘ stopped ({r.subtype})", "red") if r.failed else ("✔ done", "green")
                self._p(f"{head}: {r.num_turns} turn(s), {r.duration_ms / 1000:.1f}s, ${r.cost_usd:.4f}", style)

    def _flush_text(self) -> None:
        if self._pending:
            self._p(f"● {self._pending}", "bold")
            self._pending = ""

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
