import io
import os

from rich.console import Console

from claude_lab import ui
from claude_lab.config import get_settings
from claude_lab.menu import ENTRIES, run_menu
from claude_lab.progress import Progress


def answers(*lines):
    it = iter(lines)

    def read(prompt):
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None

    return read


def quiet_console():
    return Console(file=io.StringIO())


def test_menu_runs_the_chosen_command_sets_the_feature_and_comes_back(monkeypatch):
    monkeypatch.delenv("LAB_FEATURE", raising=False)
    ran = []
    first_sdk_ask = next(i for i, e in enumerate(ENTRIES, 1) if e.argv == ("sdk", "ask"))
    info = next(i for i, e in enumerate(ENTRIES, 1) if e.argv == ("info",))

    def run(argv):
        ran.append((argv, os.environ.get("LAB_FEATURE")))
        return 0

    read = answers("x", "99", str(first_sdk_ask), "", str(first_sdk_ask), "what is x?", str(info), "q")
    assert run_menu(run, read=read, console=quiet_console()) == 0
    assert ran == [(["sdk", "ask", "what is x?"], "sdk"), (["info"], "sdk")]  # empty message = no run
    get_settings.cache_clear()


def test_menu_leaves_on_ctrl_d():
    assert run_menu(lambda argv: 0, read=answers(), console=quiet_console()) == 0


def test_every_menu_entry_is_a_real_command():
    from claude_lab.cli import build_parser

    for e in ENTRIES:
        build_parser().parse_args([*e.argv, *(["text"] if e.asks else [])])


def test_output_is_plain_when_piped(capsys):
    ui.show_answer("**bold**")
    ui.show_table("t", [("a", "1")])
    ui.show_json('{"x": 1}')
    out = capsys.readouterr().out
    assert out == '**bold**\na: 1\n{"x": 1}\n'


def test_reader_falls_back_to_input_when_not_a_terminal():
    assert ui.make_reader(ui.ChatStatus("m"), ["/help"]) is input


def test_status_line_shows_model_turns_and_cost():
    assert ui.ChatStatus("claude-haiku-5-5", 2, 0.01234).line() == "claude-haiku-5-5  ·  2 turn(s)  ·  ~$0.0123"


def test_no_color_env_turns_styles_off(monkeypatch):
    class Tty(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setenv("NO_COLOR", "1")
    assert Progress(Tty()).color is False
    monkeypatch.delenv("NO_COLOR")
    assert Progress(Tty()).color is True


def test_spinner_runs_only_on_a_colored_terminal():
    plain = Progress(io.StringIO(), color=False)
    with plain.working():
        assert plain._status is None
    colored = Progress(io.StringIO(), color=True)
    with colored.working():
        assert colored._status is not None
    assert colored._status is None


def test_banner_is_a_panel_on_a_terminal_and_one_line_otherwise():
    out = io.StringIO()
    Progress(out, color=True).banner("title", model="m")
    assert "╭" in out.getvalue() and "model" in out.getvalue()
    out = io.StringIO()
    Progress(out, color=False).banner("title", model="m", tools="a")
    assert out.getvalue() == "title: model m, tools a\n"
