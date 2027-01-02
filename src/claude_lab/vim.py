"""Vim keys for the message box (editorMode "vim" in Claude Code's settings), on a plain text and a place in it."""

import re
from dataclasses import dataclass, field

Place = tuple[str, int]
PAIRS = {c: pair for pair in ("()", "[]", "{}") for c in pair} | {"b": "()", "B": "{}"}
WORDS = {"small": re.compile(r"\w+|[^\w\s]+"), "big": re.compile(r"\S+")}
# [count] [operator [count]] and what it works on. What is missing at the end can still be typed.
COMMAND = re.compile(r"([1-9]\d*)?([dcy<>])?([1-9]\d*)?(.*)", re.DOTALL)
UNFINISHED = re.compile(r"[gfFtTr]?|[fFtTr]|[ia]")


def _start(text: str, at: int) -> int:
    return text.rfind("\n", 0, at) + 1


def _end(text: str, at: int) -> int:
    return end if (end := text.find("\n", at)) >= 0 else len(text)


def _vertical(text: str, at: int, lines: int) -> int:
    rows, row = text.split("\n"), text.count("\n", 0, at)
    wanted = max(0, min(row + lines, len(rows) - 1))
    return sum(len(r) + 1 for r in rows[:wanted]) + min(at - _start(text, at), len(rows[wanted]))


def _find(text: str, at: int, how: str, char: str, count: int) -> int | None:
    for _ in range(count):
        at = text.find(char, at + 1, _end(text, at)) if how in "ft" else text.rfind(char, _start(text, at), at)
        if at < 0:
            return None
    return at + {"t": -1, "T": 1}.get(how, 0)


def _object(text: str, at: int, which: str) -> tuple[int, int] | None:
    """iw, a", i( and so on: the part from .. to."""
    around, kind = which[0] == "a", which[1]
    if kind in "wW":
        size = "small" if kind == "w" else "big"
        found = [*WORDS[size].finditer(text), *re.finditer(r"[^\S\n]+", text)]
        here = next((m for m in found if m.start() <= at < m.end()), None)
        if not here:
            return None
        end = here.end()
        if around:
            end += len(text[end:]) - len(text[end:].lstrip(" \t"))
        return here.start(), end
    if kind in "\"'`":
        marks = [m.start() for m in re.finditer(kind, text[: _end(text, at)]) if m.start() >= _start(text, at)]
        pair = next(((a, b) for a, b in zip(marks[::2], marks[1::2], strict=False) if at <= b), None)
    elif kind in PAIRS:
        pair = _brackets(text, at, *PAIRS[kind])
    else:
        pair = None
    return pair and ((pair[0], pair[1] + 1) if around else (pair[0] + 1, pair[1]))


def _brackets(text: str, at: int, opening: str, closing: str) -> tuple[int, int] | None:
    depth, start = 0, at if at < len(text) and text[at] != closing else at - 1
    while start >= 0 and not (text[start] == opening and depth == 0):
        depth += (text[start] == closing) - (text[start] == opening)
        start -= 1
    depth = 0
    for end in range(start, len(text)) if start >= 0 else ():
        depth += (text[end] == opening) - (text[end] == closing)
        if depth == 0:
            return start, end
    return None


@dataclass
class Vim:
    remaps: dict[str, str] = field(default_factory=dict)  # two keys that mean Esc, such as "jj"
    mode: str = "insert"  # insert, normal, visual or visual line
    anchor: int = 0  # where the selection of a visual mode started
    _keys: str = ""  # typed so far
    _copied: str = ""
    _undo: list[Place] = field(default_factory=list)
    _search: tuple[str, str] = ("", "")  # the last f, F, t or T and its letter
    _change: str = ""  # the keys of the last change, for "."
    _typed: str = ""  # what was typed in insert mode as a part of it
    _opened: Place = ("", 0)  # when insert mode started

    def press(self, key: str, text: str, at: int) -> Place | None:
        """The text and place after this key. None: the key is not for vim."""
        if self.mode == "insert":
            pair = text[at - 1 : at] + key
            if at and self.remaps.get(pair) == "<Esc>" and len(key) == 1:
                text, at = text[: at - 1] + text[at:], at - 1
            elif key != "escape":
                return None
            self.mode = "normal"
            self._typed = text[self._opened[1] : at] if len(text) >= len(self._opened[0]) else ""
            return text, max(_start(text, at), at - 1)
        if key == "escape":
            idle = self.mode == "normal" and not self._keys
            self.mode, self._keys = "normal", ""
            return None if idle else (text, at)
        if len(key) != 1:
            return None
        self._keys += key
        place = self._visual(text, at) if self.mode.startswith("visual") else self._normal(text, at)
        if place is None:  # not finished yet
            return text, at
        self._keys = ""
        text, at = place
        if self.mode != "insert":
            at = max(_start(text, at), min(at, _end(text, at) - 1))  # on a letter, not behind the last one
        return text, max(0, at)

    def forget(self) -> None:
        """The text was sent: another one starts, which has nothing to undo."""
        self.mode, self._keys, self._undo = "insert", "", []

    def selection(self, text: str, at: int) -> tuple[int, int]:
        first, last = sorted((self.anchor, at))
        return (_start(text, first), _end(text, last)) if self.mode == "visual line" else (first, last + 1)

    def _insert(self, text: str, at: int) -> Place:
        self.mode, self._opened = "insert", (text, at)
        return text, at

    def _motion(self, text: str, at: int, keys: str, count: int, given: bool) -> tuple[int, bool, bool] | None:
        """(where to, is that letter included, does it take whole lines)"""
        if keys in (";", ","):
            how, char = self._search
            keys = (how if keys == ";" else how.swapcase()) + char
        if len(keys) == 2 and keys[0] in "fFtT":
            self._search = (keys[0], keys[1]) if self._keys[-1:] not in (";", ",") else self._search
            to = _find(text, at, keys[0], keys[1], count)
            return None if to is None else (to, keys[0] in "ft", False)
        size = WORDS["big" if keys in ("W", "B", "E") else "small"]
        match keys:
            case "h":
                return max(_start(text, at), at - count), False, False
            case "l" | " ":
                return min(_end(text, at), at + count), False, False
            case "j" | "k":
                return _vertical(text, at, count if keys == "j" else -count), True, True
            case "w" | "W":
                starts = [m.start() for m in size.finditer(text) if m.start() > at]
                return ([*starts, len(text)][min(count, len(starts) + 1) - 1]), False, False
            case "b" | "B":
                starts = [m.start() for m in size.finditer(text) if m.start() < at]
                return ([0, *starts][-min(count, len(starts) + 1)]), False, False
            case "e" | "E":
                ends = [m.end() - 1 for m in size.finditer(text) if m.end() - 1 > at]
                return ([*ends, len(text) - 1][min(count, len(ends) + 1) - 1]), True, False
            case "0":
                return _start(text, at), False, False
            case "^" | "_":
                line = text[_start(text, at) : _end(text, at)]
                return _start(text, at) + len(line) - len(line.lstrip()), False, False
            case "$":
                return _end(text, _vertical(text, at, count - 1)), False, False
            case "gg" | "G":
                row = count - 1 if given else (0 if keys == "gg" else text.count("\n"))
                return _vertical(text, 0, row), True, True
            case "%":
                near = next((i for i in range(at, _end(text, at)) if text[i] in "()[]{}"), None)
                pair = None if near is None else _brackets(text, near, *PAIRS[text[near]])
                return pair and (pair[0] if near == pair[1] else pair[1], True, False)
        return None

    def _operate(self, text: str, operator: str, first: int, last: int, lines: bool) -> Place:
        """d, c, y, < or > on the part first..last."""
        if lines or operator in "<>":
            first, last, lines = _start(text, first), _end(text, max(first, last - 1)), True
        if operator in "<>":
            rows = text[first:last].split("\n")
            rows = [("  " + r if r else r) if operator == ">" else re.sub("^ {1,2}", "", r) for r in rows]
            return text[:first] + "\n".join(rows) + text[last:], first
        self._copied = text[first:last] + ("\n" if lines else "")
        if operator == "y":
            return text, first
        if operator == "c":
            return self._insert(text[:first] + text[last:], first)
        if lines:  # with the line break after it, or before it on the last line
            last, first = (last + 1, first) if last < len(text) else (last, max(0, first - 1))
        return text[:first] + text[last:], first

    def _paste(self, text: str, at: int, count: int, *, before: bool) -> Place:
        copied = self._copied * count
        if self._copied.endswith("\n"):
            if before:
                return text[: _start(text, at)] + copied + text[_start(text, at) :], _start(text, at)
            end = _end(text, at)
            return f"{text[:end]}\n{copied[:-1]}{text[end:]}", end + 1
        place = at if before or at >= _end(text, at) else at + 1
        return text[:place] + copied + text[place:], place + len(copied) - 1

    def _normal(self, text: str, at: int) -> Place | None:
        parts = COMMAND.fullmatch(self._keys)
        before, operator, after, keys = parts.groups() if parts else (None, None, None, "")
        count = int(before or 1) * int(after or 1)
        if (UNFINISHED.fullmatch(keys) and not (keys in ("i", "a") and not operator)) or (
            keys == "0" and self._is_count()
        ):
            return None
        if keys == "u":
            return self._undo.pop() if self._undo else (text, at)
        if keys == ".":
            return self._again(text, at)
        place = self._act(text, at, operator, count, keys, bool(before or after))
        if place[0] != text or (self.mode == "insert" and operator):
            self._undo.append((text, at))
            self._change, self._typed = self._keys, ""
        elif self.mode == "insert":
            self._undo.append((text, at))
            self._change = self._keys
        return place

    def _is_count(self) -> bool:
        return bool(re.search(r"[1-9]0$", self._keys)) and not re.search(r"[fFtTr]\d+$", self._keys)

    def _again(self, text: str, at: int) -> Place:
        if not (keys := self._change):
            return text, at
        typed, self._keys = self._typed, ""
        place: Place = (text, at)
        for key in keys:
            self._keys += key
            place = self._normal(*place) or place
        if self.mode == "insert":
            text, at = place
            self.mode, self._typed = "normal", typed
            return text[:at] + typed + text[at:], at + max(len(typed) - 1, 0)
        return place

    def _act(self, text: str, at: int, operator: str | None, count: int, keys: str, given: bool) -> Place:
        end = _end(text, at)
        if operator:
            if keys == operator:
                return self._operate(text, operator, at, _vertical(text, at, count - 1) + 1, True)
            if keys[0] in "ia" and len(keys) == 2:
                part = _object(text, at, keys)
                return self._operate(text, operator, *part, False) if part else (text, at)
            if operator == "c" and keys in ("w", "W"):  # as in vim: up to the end of the word
                keys = "e" if keys == "w" else "E"
            if not (moved := self._motion(text, at, keys, count, given)):
                return text, at
            to, included, lines = moved
            first, last = sorted((at, to))
            return self._operate(text, operator, first, last + included, lines)
        if moved := self._motion(text, at, keys, count, given):
            return text, moved[0]
        match keys:
            case "i":
                return self._insert(text, at)
            case "a":
                return self._insert(text, min(at + 1, end))
            case "I":
                return self._insert(text, (self._motion(text, at, "^", 1, False) or (at,))[0])
            case "A":
                return self._insert(text, end)
            case "o":
                return self._insert(text[:end] + "\n" + text[end:], end + 1)
            case "O":
                start = _start(text, at)
                return self._insert(text[:start] + "\n" + text[start:], start)
            case "x" | "s":
                return self._operate(text, "d" if keys == "x" else "c", at, min(at + count, end), False)
            case "D" | "C":
                return self._operate(text, keys.lower(), at, end, False)
            case "S":
                return self._operate(text, "c", at, at + 1, True)
            case "Y":
                return self._operate(text, "y", at, _vertical(text, at, count - 1) + 1, True)[0], at
            case "p" | "P":
                return self._paste(text, at, count, before=keys == "P") if self._copied else (text, at)
            case "~":
                last = min(at + count, end)
                return text[:at] + text[at:last].swapcase() + text[last:], last
            case "J":
                return (text[:end] + " " + text[end + 1 :].lstrip(" \t"), end) if end < len(text) else (text, at)
            case "v" | "V":
                self.mode, self.anchor = "visual" if keys == "v" else "visual line", at
        if len(keys) == 2 and keys[0] == "r" and at + count <= end:
            return text[:at] + keys[1] * count + text[at + count :], at + count - 1
        return text, at

    def _visual(self, text: str, at: int) -> Place | None:
        parts = re.fullmatch(r"([1-9]\d*)?(.*)", self._keys, re.DOTALL)
        number, keys = parts.groups() if parts else (None, "")
        if UNFINISHED.fullmatch(keys) or (keys == "0" and self._is_count()):
            return None
        first, last = self.selection(text, at)
        lines = self.mode == "visual line"
        if keys[0] in "ia" and len(keys) == 2:
            if part := _object(text, at, keys):
                self.anchor, at = part[0], part[1] - 1
            return text, at
        if keys in ("v", "V"):
            wanted = "visual" if keys == "v" else "visual line"
            self.mode = "normal" if self.mode == wanted else wanted
            return text, at
        if keys == "o":
            self.anchor, at = at, self.anchor
            return text, at
        if moved := self._motion(text, at, keys, int(number or 1), bool(number)):
            return text, moved[0]
        old = text[first:last]
        changed = {"~": old.swapcase(), "u": old.lower(), "U": old.upper(), "J": re.sub(r"\n[ \t]*", " ", old)}
        if keys in changed or keys[0] == "r":
            changed["r"] = re.sub(r"[^\n]", lambda _: keys[1:], old)
            place = text[:first] + changed[keys[0]] + text[last:], first
        elif keys == "p":
            copied = self._copied
            self._operate(text, "y", first, last, lines)
            place = text[:first] + copied.removesuffix("\n") + text[last:], first
        elif operator := {"x": "d", "s": "c"}.get(keys, keys if keys in "dcy<>" else ""):
            self.mode = "normal"
            place = self._operate(text, operator, first, last, lines)
        else:
            return text, at
        if self.mode != "insert":
            self.mode = "normal"
        if place[0] != text:
            self._undo.append((text, at))
        return place
