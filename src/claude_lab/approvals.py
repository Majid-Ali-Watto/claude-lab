"""Who may change things: the mode, plus the tools the user allowed. Shared by both backends and both chats."""

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Mode(StrEnum):
    READ_ONLY = "read-only"
    ASK = "ask"
    EDIT = "edit"

    @property
    def about(self) -> str:
        return {
            Mode.READ_ONLY: "looks only, changes nothing",
            Mode.ASK: "asks you before every change",
            Mode.EDIT: "edits without asking, still asks for anything else",
        }[self]

    def next(self) -> "Mode":
        modes = list(Mode)
        return modes[(modes.index(self) + 1) % len(modes)]


# The modes of Claude Code itself, for `sdk chat` and `sdk ask`. Shift+Tab goes through the first four.
PERMISSION_MODES = {
    "default": "asks before edits and commands",
    "acceptEdits": "edits without asking, asks before commands",
    "plan": "explores and makes a plan, changes nothing",
    "auto": "a second model checks each action instead of you",
    "dontAsk": "refuses whatever is not allowed by a rule",
    "bypassPermissions": "asks nothing at all: only in a sandbox",
}
CYCLE = list(PERMISSION_MODES)[:4]
SAME_AS = {Mode.READ_ONLY: "plan", Mode.ASK: "default", Mode.EDIT: "acceptEdits"}


class Answer(StrEnum):
    ONCE = "once"
    ALWAYS = "always"
    NO = "no"


Ask = Callable[[str, dict[str, Any], bool], Answer]  # (tool, input, is_edit), blocks until the user answers


@dataclass
class Approvals:
    mode: Mode = Mode.ASK
    ask: Ask | None = None  # None (no terminal) means everything that needs a yes is refused
    always: set[str] = field(default_factory=set)
    _lock: Any = field(default_factory=threading.Lock, repr=False)

    def refusal(self, tool: str, args: dict[str, Any], *, is_edit: bool) -> str | None:
        """None when the call may run, otherwise the reason the model gets."""
        with self._lock:  # parallel calls ask one at a time, and an "always" covers the ones waiting
            if self.mode is Mode.READ_ONLY:
                return f"Read-only mode: {tool} is off. The user can change that with /mode or --mode."
            if tool in self.always or (is_edit and self.mode is Mode.EDIT):
                return None
            answer = self.ask(tool, args, is_edit) if self.ask else Answer.NO
            if answer is Answer.NO:
                return f"{tool} was not approved. Do not work around it: ask the user what to do instead."
            if answer is Answer.ALWAYS:
                if is_edit:
                    self.mode = Mode.EDIT
                else:
                    self.always.add(tool)
            return None
