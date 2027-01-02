import random

import pytest

from claude_lab.vim import Vim


def typed(text, at, keys, remaps=None):
    """Like a person at the keyboard: letters in insert mode go into the text."""
    vim = Vim(remaps or {}, mode="normal")
    for key in keys.replace("<esc>", "\x1b"):
        name = "escape" if key == "\x1b" else key
        place = vim.press(name, text, at)
        if place is not None:
            text, at = place
        elif vim.mode == "insert":
            text, at = text[:at] + key + text[at:], at + 1
    return text, at, vim.mode


@pytest.mark.parametrize(
    "text,at,keys,result,end",
    [
        # moving
        ("one two-three four", 0, "w", "one two-three four", 4),
        ("one two-three four", 4, "W", "one two-three four", 14),
        ("one two", 0, "e", "one two", 2),
        ("one two", 6, "b", "one two", 4),
        ("one two", 0, "$", "one two", 6),
        ("  one", 4, "^", "  one", 2),
        ("ab\ncdef\ng", 1, "jj", "ab\ncdef\ng", 8),
        ("a\nb\nc", 4, "gg", "a\nb\nc", 0),
        ("a\nb\nc", 0, "2G", "a\nb\nc", 2),
        ("a.b.c.d", 0, "f.;", "a.b.c.d", 3),
        ("a.b.c.d", 6, "F.,", "a.b.c.d", 5),
        ("f(a, (b))", 1, "%", "f(a, (b))", 8),
        ("0123456789abc", 0, "10l", "0123456789abc", 10),
        # operators
        ("one two three", 4, "dw", "one three", 4),
        ("one two three", 0, "2dw", "three", 0),
        ("one two three", 0, "d2w", "three", 0),
        ("one two", 0, "cwsix<esc>", "six two", 2),
        ("one two", 4, "D", "one ", 3),
        ("a\nb\nc", 2, "dd", "a\nc", 2),
        ("a\nb", 2, "dd", "a", 0),
        ("a\nb\nc", 0, "2dd", "c", 0),
        ("a\nb", 0, "yyjp", "a\nb\na", 4),
        ("ab", 0, "xp", "ba", 1),
        ("say 'hi there' now", 6, "di'", "say '' now", 5),
        ("say 'hi' now", 6, "ca'x<esc>", "say x now", 4),
        ("f(a, (b))", 3, "di(", "f()", 2),
        ("one two three", 5, "daw", "one three", 4),
        ("one two", 5, "ciwsix<esc>", "one six", 6),
        ("a = b", 0, "dt=", "= b", 0),
        ("one", 0, ">>", "  one", 0),
        ("    one", 0, "<<", "  one", 0),
        ("a\nb\nc", 2, "dgg", "c", 0),
        # small changes
        ("abc", 1, "rx", "axc", 1),
        ("abc", 0, "~", "Abc", 1),
        ("a\n  b", 0, "J", "a b", 1),
        ("a", 0, "ob<esc>", "a\nb", 2),
        ("a", 0, "Ob<esc>", "b\na", 0),
        ("  a", 2, "Ib<esc>", "  ba", 2),
        ("a", 0, "Ab<esc>", "ab", 1),
        # undo and again
        ("one two three", 0, "dwdwuu", "one two three", 0),
        ("one two", 0, "cwsix<esc>u", "one two", 0),
        ("one two three", 0, "dw.", "three", 0),
        ("one two", 0, "cwsix<esc>w.", "six six", 6),
        # visual
        ("one two", 0, "ved", " two", 0),
        ("a\nb\nc", 0, "Vjd", "c", 0),
        ("one two", 4, "viwU", "one TWO", 4),
        ("one two", 0, "vlly$p", "one twoone", 9),
        ("abc", 0, "vlrx", "xxc", 0),
        ("one", 0, "vlo<esc>", "one", 0),
        # nothing to do
        ("", 0, "xdwdd$wbe", "", 0),
        ("abc", 0, "dfz", "abc", 0),
        ("abc", 0, "d<esc>x", "bc", 0),
        ("", 0, "di(ci{<esc>vi[<esc>", "", 0),
        ("x\n", 2, "di(", "x\n", 2),
    ],
)
def test_keys(text, at, keys, result, end):
    assert typed(text, at, keys) == (result, end, "normal")


def test_random_keys_never_break_the_text_or_the_place():
    keys = [*"hjklwbeWBE0$^gGfFtT;,%xrsSdcyDCYpPJ~uU.vVoOaAiI<>/123(){}[]\"' q\n", "escape"]
    dice = random.Random(7)
    for _ in range(400):
        text, vim = "".join(dice.choices("ab .,\n(){}[]\"'1", k=dice.randrange(25))), Vim({"jj": "<Esc>"})
        at = dice.randint(0, len(text))
        for _ in range(60):
            key = dice.choice(keys)
            place = vim.press(key, text, at)
            if place is not None:
                text, at = place
            elif vim.mode == "insert" and len(key) == 1:
                text, at = text[:at] + key + text[at:], at + 1
            first, last = vim.selection(text, at)
            assert 0 <= at <= len(text) and 0 <= first <= last, (key, text, at)


def test_a_sent_message_cannot_come_back_with_undo():
    vim = Vim(mode="normal")
    assert vim.press("x", "sent", 0) == ("ent", 0)
    vim.forget()
    vim.press("escape", "new", 3)
    assert vim.press("u", "new", 2) == ("new", 2)


def test_insert_mode_leaves_the_letters_alone_and_two_keys_can_mean_escape():
    vim = Vim({"jj": "<Esc>"})
    assert vim.press("a", "", 0) is None and vim.press("j", "a", 1) is None
    assert vim.press("j", "aj", 2) == ("a", 0) and vim.mode == "normal"
    assert vim.press("escape", "a", 0) is None  # nothing to cancel: it stops Claude, as without vim
