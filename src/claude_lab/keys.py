"""Keys of the full-screen chat: the defaults of Claude Code, changed by its ~/.claude/keybindings.json."""

import json
import time
from collections.abc import Iterable
from pathlib import Path

from textual.keys import _character_to_key

CHORD_SECONDS = 3.0
# Claude Code's name of an action: its keys, and what the chat does. "box: " works only in the message box.
ACTIONS = {
    "app:redraw": (["ctrl+l"], "redraw"),
    "app:toggleTranscript": (["ctrl+o"], "toggle_steps"),
    "task:background": (["ctrl+b"], "to_background"),
    "chat:cycleMode": (["shift+tab"], "next_mode"),
    "chat:killAgents": (["ctrl+x ctrl+k"], "stop_tasks"),
    "chat:modelPicker": (["alt+p"], "submit:/model"),
    "chat:fastMode": (["alt+o"], "submit:/fast"),
    "chat:increaseEffort": (["shift+up", "ctrl+x ="], "box:effort_up"),
    "chat:decreaseEffort": (["shift+down", "ctrl+x -"], "box:effort_down"),
    "chat:clearInput": ([], "box:clear_box"),
    "chat:newline": (["ctrl+j", "shift+enter", "alt+enter"], "box:newline"),
    "chat:submit": ([], "box:send"),
    "chat:undo": (["ctrl+_"], "box:undo"),
    "chat:externalEditor": (["ctrl+g", "ctrl+x ctrl+e"], "box:edit_outside"),
    "chat:stash": (["ctrl+s"], "box:stash"),
    "chat:imagePaste": (["ctrl+v"], "box:paste_image"),
    "history:search": (["ctrl+r"], "box:search"),
    "history:previous": (["ctrl+p"], "box:previous"),
    "history:next": (["ctrl+n"], "box:next"),
}
CONTEXTS = ("Global", "Chat", "Task", "HistorySearch")
SAME = {"control": "ctrl", "opt": "alt", "option": "alt", "meta": "alt", "esc": "escape", "return": "enter"}
SAME |= {"cmd": "super", "command": "super", "win": "super"}


def normal(stroke: str) -> str:
    """One name for a key and its modifiers, whoever wrote it: "Meta+P" and "alt+p" are the same."""
    *modifiers, key = stroke.lower().replace("++", "+plus").split("+")
    key = SAME.get(key, key)
    if len(key) == 1 and not key.isalnum():
        key = _character_to_key(key)
    return "+".join([*sorted(SAME.get(m, m) for m in modifiers), key])


def _chord(text: str) -> tuple[str, ...]:
    return tuple(normal(stroke) for stroke in text.split())


class Keys:
    """Turns pressed keys into actions, also two after each other such as ctrl+x ctrl+e."""

    def __init__(self, changes: Iterable[tuple[str, str | None]] = ()):
        self._table = {_chord(keys): action for strokes, action in ACTIONS.values() for keys in strokes}
        for keys, name in changes:
            if name is None:
                self._table.pop(_chord(keys), None)
            elif name.startswith("command:"):
                self._table[_chord(keys)] = f"submit:/{name.removeprefix('command:')}"
            elif name in ACTIONS:  # others belong to screens that the lab does not have
                self._table[_chord(keys)] = ACTIONS[name][1]
        self._begun: tuple[str, ...] = ()
        self._since = 0.0

    def press(self, key: str) -> str | None:
        """The action, "" when a second key has to follow, or None: the key means nothing here."""
        begun = self._begun if time.monotonic() - self._since < CHORD_SECONDS else ()
        pressed = (*begun, normal(key))
        self._begun = ()
        if action := self._table.get(pressed):
            return action
        if any(keys[: len(pressed)] == pressed for keys in self._table):
            self._begun, self._since = pressed, time.monotonic()
            return ""
        return "" if begun else None  # the end of a chord that does not exist is not typed either


def load(file: Path) -> tuple[Keys, str]:
    """The keys with the user's changes, and what is wrong with the file."""
    try:
        blocks = json.loads(file.read_text())["bindings"]
        changes = [pair for b in blocks if b.get("context") in CONTEXTS for pair in b["bindings"].items()]
        return Keys(changes), ""
    except FileNotFoundError:
        return Keys(), ""
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return Keys(), f"{file} is not used: {exc!r}"
