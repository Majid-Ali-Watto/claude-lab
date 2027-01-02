"""Handing things to the Claude Code program inside the SDK. A small script stands in for it."""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from claude_lab import cli
from claude_lab.agent_sdk import engine
from claude_lab.agent_sdk.claude_code import claude_code_config, session_settings
from claude_lab.agent_sdk.options import KEEP_VERSION
from claude_lab.chat import LIVE, SDK_COMMANDS, sdk_chat
from claude_lab.config import get_settings
from claude_lab.errors import LabError
from claude_lab.progress import Progress
from tests.test_chat import FakeConversation, inputs

FAKE = """#!{python}
import json, os, subprocess, sys
settings = json.loads(sys.argv[sys.argv.index("--settings") + 1])
open("argv.json", "w").write(json.dumps(sys.argv[1:]))
end = {{"session_id": "s-9", "cwd": os.getcwd() + "/sub", "transcript_path": "{transcript}"}}
for group in settings["hooks"]["SessionEnd"]:
    for hook in group["hooks"]:
        subprocess.run(hook["command"], shell=True, input=json.dumps(end).encode())
"""


@pytest.fixture
def fake_engine(monkeypatch, tmp_path):
    program = tmp_path / "claude"
    program.write_text(FAKE.format(python=sys.executable, transcript=tmp_path / "s-9.jsonl"))
    program.chmod(0o755)
    monkeypatch.setattr(engine, "engine_path", lambda: program)
    return program


def test_a_screen_gets_the_session_and_reports_where_it_was_left(fake_engine, tmp_path):
    own = json.dumps({"hooks": {"SessionEnd": [{"hooks": [{"type": "command", "command": "cat > own.json"}]}]}})
    config = claude_code_config(resume="s-1", model="haiku", add_dirs=[Path("/x")], extra_args={"settings": own})
    assert engine.open_screen("/theme", config, {}) == engine.Left(None, tmp_path / "sub")  # nothing was said
    argv = json.loads(Path("argv.json").read_text())
    assert argv[:2] == ["--model", "haiku"] and argv[-3:] == ["--resume", "s-1", "/theme"] and "/x" in argv
    assert Path("own.json").exists()  # the user's own hook still runs
    (tmp_path / "s-9.jsonl").touch()
    assert engine.open_screen("", config, {}).session_id == "s-9"


def test_a_screen_that_crashed_leaves_the_session_as_it_was(monkeypatch, tmp_path):
    monkeypatch.setattr(engine, "engine_path", lambda: "/bin/false")
    assert engine.open_screen("/theme", claude_code_config(resume="s-1"), {}) == engine.Left("s-1", tmp_path)


class Handing(FakeConversation):
    commands = FakeConversation.commands | {"/config": "settings", "/skills-of-mine": ""}

    def __init__(self):
        super().__init__()
        self.handed = []

    async def hand_over(self, mode, use):
        self.handed.append(mode)
        self.session_id = use(claude_code_config())[0]

    async def after_screen(self, command):
        self.handed.append(command)


async def chat_with(conversation, *lines, monkeypatch, pick=lambda *a: None):
    opened, out = [], []
    monkeypatch.setattr(
        engine, "open_screen", lambda command, config, env: opened.append(command) or engine.Left("s-1", Path.cwd())
    )
    monkeypatch.setattr(engine, "open_beside", lambda line, env: opened.append(f"beside: {line}"))
    await sdk_chat(conversation, Progress(enabled=False), read=inputs(*lines), out=out.append, pick=pick)
    return opened, out


async def test_commands_that_need_a_screen_get_one(monkeypatch):
    chat = Handing()
    lines = ("/export", "/config", "/config theme=dark", "/claude", "/claude /new-thing x", "/plugin install a", "hi")
    opened, _ = await chat_with(chat, *lines, monkeypatch=monkeypatch)
    assert opened == ["/export", "beside: /config", "", "/new-thing x", "beside: /plugin install a"]
    assert chat.prompts == ["/config theme=dark", "/reload-plugins", "hi"]
    assert chat.handed == ["default", "/config", "default", "default", "/plugin"]


async def test_background_tasks_are_not_stopped_without_asking(monkeypatch):
    chat = Handing()
    chat.background = {"b1": "npm run dev"}
    asked = []
    opened, _ = await chat_with(
        chat, "/export", "/theme", monkeypatch=monkeypatch, pick=lambda title, *_: asked.append(title) or False
    )
    assert opened == ["beside: /theme"]  # settings leave the session, and what it runs, alone
    assert len(asked) == 1 and "npm run dev" in asked[0]


async def test_the_chat_ends_when_the_session_moves_away(monkeypatch):
    chat = Handing()
    await chat_with(chat, "/background", "never sent", monkeypatch=monkeypatch)
    assert len(chat.handed) == 1 and not chat.prompts


def test_other_programs_get_a_claude_command_but_an_installed_one_stays(monkeypatch, tmp_path, fake_engine):
    fake_engine.write_text('#!/bin/sh\necho "$DISABLE_AUTOUPDATER $*"\n')
    for _ in range(2):  # also over its own
        assert "starts the Claude Code" in engine.provide_claude(tmp_path / "bin")
    done = subprocess.run([tmp_path / "bin" / "claude", "-p", "a b"], capture_output=True, text=True, check=True)
    assert done.stdout == "1 -p a b\n"
    (tmp_path / "bin" / "claude").write_text("#!/bin/sh\n# the real one\n")
    assert "stays" in engine.provide_claude(tmp_path / "bin")
    assert "the real one" in (tmp_path / "bin" / "claude").read_text()


def test_no_command_is_claimed_twice():
    assert set(engine.SCREENS) > engine.BESIDE
    assert not set(engine.SCREENS) & (set(SDK_COMMANDS) | set(LIVE))


@pytest.fixture
def routed(monkeypatch):
    """What reaches Claude Code itself, or the chat of the lab."""
    got = []

    def become(argv):
        got.append(("engine", argv))
        raise SystemExit

    def run(a):
        got.append(("lab", a.text, a))

    monkeypatch.setattr(engine, "become_engine", become)
    monkeypatch.setattr(cli, "is_tty", lambda: True)
    monkeypatch.setattr(cli, "cmd_sdk", run)
    monkeypatch.setenv("LAB_FEATURE", "sdk")
    get_settings.cache_clear()
    return got


@pytest.mark.parametrize(
    "argv,passed",
    [
        (["claude", "--resume"], ["--resume"]),
        (["-p", "hi", "--output-format", "json"], None),
        (["mcp", "add", "x"], None),
        (["login"], None),
        (["--worktree", "fix", "do it"], None),
        (["--settings", "a.json", "--settings", "b.json"], None),
    ],
)
def test_what_only_claude_code_can_do_goes_to_it(routed, argv, passed):
    with pytest.raises(SystemExit):
        cli.main(argv)
    assert routed == [("engine", passed or argv)]


def test_arguments_of_claude_open_the_chat_of_the_lab(routed, monkeypatch):
    for argv in (["fix the tests"], ["-c", "go on"], ["-r"], ["--model", "opus[1m]", "--add-dir", "..", "--", "hi"]):
        assert cli.main(argv) == 0
    assert [r[:2] for r in routed] == [("lab", "fix the tests"), ("lab", "go on"), ("lab", ""), ("lab", "hi")]
    assert routed[1][2].continue_last and routed[2][2].resume == ""
    monkeypatch.setattr(cli, "is_tty", lambda: False)  # `claude` prints the answer then, without a chat
    with pytest.raises(SystemExit):
        cli.main(["fix the tests"])
    assert routed[-1] == ("engine", ["fix the tests"])


def test_lean_is_said_in_words_of_claude_code_when_it_takes_over(routed, capsys):
    with pytest.raises(SystemExit):
        cli.main(["--lean", "-p", "hi", "--", "--lean is a word here"])
    got = routed[-1][1]
    assert got[0] == "--disallowedTools" and "Workflow" in got[1] and "disableClaudeAiConnectors" in got[3]
    assert got[4:] == ["-p", "hi", "--", "--lean is a word here"]
    assert cli.main(["--lean", "-p", "hi", "--settings=a.json"]) == 1 and "--settings" in capsys.readouterr().err
    assert cli.main(["--lean", "hi"]) == 0 and routed[-1][2].lean  # the chat of the lab knows it


def test_settings_from_a_file_stay_out_of_the_command_line(fake_engine, tmp_path):
    """Other users of the computer can read the arguments of a program."""
    (tmp_path / "s.json").write_text('{"env": {"API_TOKEN": "secret-1"}}')
    given = session_settings(str(tmp_path / "s.json"), lean=True)
    assert "secret-1" not in given and json.loads(Path(given).read_text())["env"]["API_TOKEN"] == "secret-1"
    assert stat.S_IMODE(Path(given).stat().st_mode) == 0o600
    assert json.loads(session_settings('{"theme": "dark"}'))["theme"] == "dark"  # was on the command line already

    fake_engine.write_text(f'#!/bin/sh\necho "$*" > {tmp_path}/args\n')
    engine.open_screen("/theme", claude_code_config(extra_args={"settings": given}), {})
    assert "--settings" in (tmp_path / "args").read_text() and "secret-1" not in (tmp_path / "args").read_text()


def test_damaged_settings_are_an_error_message(tmp_path):
    (tmp_path / "bad.json").write_text("[1]")
    for given in ("{bad", str(tmp_path / "bad.json")):
        with pytest.raises(LabError, match="--settings is not a JSON object"):
            session_settings(given)


def test_a_mistyped_command_is_not_a_message(routed, capsys, monkeypatch):
    for terminal in (True, False):
        monkeypatch.setattr(cli, "is_tty", lambda terminal=terminal: terminal)
        with pytest.raises(SystemExit, match="2"):
            cli.main(["sesions"])
    assert not routed and "'sessions'" in capsys.readouterr().err


def test_claude_code_replaces_this_process_and_keeps_its_version(monkeypatch, fake_engine):
    ran = []
    monkeypatch.setattr(os, "execve", lambda path, argv, env: ran.append((argv[1:], env)))
    engine.become_engine(["login", "--console"])
    assert ran[0][0] == ["auth", "login", "--console"] and KEEP_VERSION.items() <= ran[0][1].items()


def test_a_missing_engine_says_what_to_do(monkeypatch, tmp_path):
    monkeypatch.setattr(engine.claude_agent_sdk, "__file__", str(tmp_path / "x.py"))
    with pytest.raises(LabError, match="uv sync"):
        engine.engine_path()
