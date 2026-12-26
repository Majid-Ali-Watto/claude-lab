import io

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from claude_lab import lab, ui
from claude_lab.agent_sdk.runner import AgentEvent
from claude_lab.approvals import Answer, Mode
from claude_lab.chat import SDK_COMMANDS
from claude_lab.common.models import OLDER
from claude_lab.progress import Progress


def test_every_slash_command_is_a_real_command():
    from claude_lab.cli import build_parser

    for name, command in lab.COMMANDS.items():
        args = build_parser().parse_args(lab.command_line(name, "-x y" if command.takes else "", ui.ChatStatus("m")))
        assert not command.takes or args.text == "-x y"


def test_slash_command_keeps_the_chats_model_and_mode_and_sets_the_feature(monkeypatch, capsys):
    ran = []
    monkeypatch.setattr(lab.subprocess, "run", lambda argv, env, check: ran.append((argv[4:], env.get("LAB_FEATURE"))))
    status = ui.ChatStatus("claude-haiku-5-5", permission_mode="plan")
    lab.run_command("/web", "", status)
    lab.run_command("/web", "q", status)
    assert "usage: /web QUESTION" in capsys.readouterr().out
    expected = ["messages", "web", "--model", "claude-haiku-5-5", "--mode", "read-only", "--", "q"]
    assert ran == [(expected, "messages_api")]


@pytest.mark.parametrize(("typed", "sent"), [("/mod\r", "/model"), ("/mode\r", "/mode"), ("abc\x03/help\r", "/help")])
def test_enter_completes_a_command_and_ctrl_c_clears(monkeypatch, tmp_path, typed, sent):
    monkeypatch.setattr(ui, "is_tty", lambda: True)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
        keys.send_text(typed)
        assert ui.make_reader(ui.ChatStatus("m"), SDK_COMMANDS)("> ") == sent


def test_output_is_plain_when_piped(capsys):
    ui.show_answer("**bold**")
    ui.show_table("t", [("a", "1")])
    ui.show_json('{"x": 1}')
    out = capsys.readouterr().out
    assert out == '**bold**\na: 1\n{"x": 1}\n'


def test_reader_falls_back_to_input_when_not_a_terminal():
    assert ui.make_reader(ui.ChatStatus("m"), {"/help": ""}) is input


def test_status_line_shows_model_mode_turns_and_cost():
    line = ui.ChatStatus("claude-haiku-5-5", 2, 0.01234).line()
    assert line == "claude-haiku-5-5 (/model) · ask mode (Shift+Tab) · 2 turn(s) · ~$0.0123"


@pytest.mark.parametrize(
    ("typed", "offered"),
    [
        ("/mo", ["/model", "/mode"]),
        ("/model ", ["haiku", "sonnet", "opus", "fable", *(m.short_name for m in OLDER)]),
        ("/model opus-5-", ["opus-5-5"]),
        ("/mode re", ["read-only"]),
        ("a model", []),
    ],
)
def test_commands_and_their_values_complete(typed, offered):
    completer = ui.CommandCompleter(SDK_COMMANDS)
    assert [c.text for c in completer.get_completions(Document(typed), CompleteEvent())] == offered


def test_shift_tab_changes_the_mode_and_keeps_the_typed_text(monkeypatch, tmp_path):
    monkeypatch.setattr(ui, "is_tty", lambda: True)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    status = ui.ChatStatus("m")
    with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
        keys.send_text("hel\x1b[Zlo\r")
        assert ui.make_reader(status, SDK_COMMANDS)("> ") == "hello"
    assert status.approvals.mode is Mode.EDIT


@pytest.mark.parametrize(
    ("typed", "chosen"), [("\r", "b"), ("\x1b[B\r", "c"), ("1\r", "a"), ("\x03", None), ("\x1b", None)]
)
def test_pick_starts_on_the_current_value_and_can_be_cancelled(monkeypatch, typed, chosen):
    monkeypatch.setattr(ui, "is_tty", lambda: True)
    with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
        keys.send_text(typed)
        assert ui.pick("t", [("a", "A"), ("b", "B"), ("c", "C")], "b") == chosen


def test_approval_shows_the_whole_command_and_cancel_means_no(capsys):
    command = "echo start; " + "x" * 5000 + "\x1b[2J; rm notes"
    assert ui.ask_approval("Bash", {"command": command}, False, pick=lambda *a: None) is Answer.NO
    shown = capsys.readouterr().out
    assert "rm notes" in shown and "\x1b" not in shown


def test_edit_preview_is_a_diff():
    lines = ui.preview("Edit", {"file_path": "a.py", "old_string": "x = 1", "new_string": "x = 2"})
    assert [text for _, text in lines] == ["a.py", "- x = 1", "+ x = 2"]
    assert ui.preview("Write", {"file_path": "a", "content": "l\n" * 50})[-1][1].strip() == "... 10 more line(s)"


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


def test_step_lines_wait_while_a_question_is_open():
    out = io.StringIO()
    progress = Progress(out, color=False)
    with progress.paused():
        progress.agent_event(AgentEvent("tool_use", tool="Bash", detail="ls"))
        assert out.getvalue() == ""
    assert "Bash(ls)" in out.getvalue()


def test_banner_is_a_panel_on_a_terminal_and_one_line_otherwise():
    out = io.StringIO()
    Progress(out, color=True).banner("title", model="m")
    assert "╭" in out.getvalue() and "model" in out.getvalue()
    out = io.StringIO()
    Progress(out, color=False).banner("title", model="m", tools="a")
    assert out.getvalue() == "title: model m, tools a\n"
