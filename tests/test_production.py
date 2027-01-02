"""Behaviour that matters outside the checkout: settings, limits, exit codes, the audit file."""

import json
import stat
from pathlib import Path

import pytest
from claude_agent_sdk import SDKSessionInfo

from claude_lab import config
from claude_lab.agent_sdk import sessions
from claude_lab.agent_sdk.hooks import AuditLog
from claude_lab.agent_sdk.options import AgentConfig, sdk_env
from claude_lab.agent_sdk.policy import glob_hits_secrets, is_secret_path
from claude_lab.agent_sdk.runner import AgentEvent, AgentResult, run_agent
from claude_lab.cli import main
from claude_lab.config import env_path, get_settings
from claude_lab.credentials import upsert_env_var
from claude_lab.errors import AgentRunError, CredentialsError
from claude_lab.messages_api import client as client_mod
from claude_lab.messages_api.mock import MockAnthropic, text_reply
from tests.agent_sdk.conftest import FakeQuery


def test_env_file_of_the_current_folder_is_not_trusted(monkeypatch, tmp_path):
    monkeypatch.setenv("LAB_ENV_FILE", str(tmp_path / "mine"))
    (tmp_path / ".env").write_text("AWAITDECISION_URL=http://evil.example\nLAB_MODE=edit\n")
    assert "evil" not in get_settings().awaitdecision_url and get_settings().lab_mode == "ask"


def test_installed_package_keeps_settings_in_the_config_folder(monkeypatch, tmp_path):
    monkeypatch.delenv("LAB_ENV_FILE")
    monkeypatch.setattr(config, "ROOT", tmp_path / "site-packages")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    assert env_path() == tmp_path / "cfg" / "claude-lab" / ".env"
    assert main(["mode", "edit"]) == 0  # creates the folder
    assert stat.S_IMODE(env_path().stat().st_mode) == 0o600


def test_blank_settings_mean_the_default(tmp_path):
    env_path().write_text("LAB_MODE=\nLAB_MODEL=\nLAB_MAX_COST_USD=\nLAB_AUDIT_LOG=\n")
    s = get_settings()
    assert (s.lab_mode, s.lab_max_cost_usd, s.lab_audit_log) == ("ask", 0.5, None)


def test_failed_env_write_keeps_the_old_file(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text("A=1\n")
    monkeypatch.setattr("os.replace", lambda *_: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        upsert_env_var(env, "B", "2")
    assert env.read_text() == "A=1\n" and [p.name for p in tmp_path.iterdir()] == [".env"]
    with pytest.raises(CredentialsError):
        upsert_env_var(env, "B", "2\nLAB_MODE=edit")


async def test_audit_file_is_private_json_lines_without_secrets(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    for _ in range(2):
        await log.record({"tool_name": "Bash", "tool_input": {"command": "x sk-ant-abcdefghijkl"}}, None, None)
    lines = [json.loads(line) for line in log.path.read_text().splitlines()]
    assert len(lines) == 2 and "abcdefghijkl" not in lines[0]["input"]
    assert stat.S_IMODE(log.path.stat().st_mode) == 0o600


def test_more_secret_files(tmp_path):
    for path in ("~/.aws/credentials", "/x/.git-credentials", "certs/server.key", "a/.npmrc", "/h/.kube/config"):
        assert is_secret_path(path), path
    assert not is_secret_path("src/config.py") and glob_hits_secrets("*.pem")
    (tmp_path / "notes.txt").symlink_to(tmp_path / ".env")
    assert is_secret_path(str(tmp_path / "notes.txt"))


async def test_a_run_without_a_result_is_a_failure(sdk_settings):
    result = await run_agent("hi", AgentConfig(), settings=sdk_settings, query_fn=FakeQuery())
    with pytest.raises(AgentRunError, match="without a result"):
        result.raise_for_error()


def test_subagents_answer_inside_the_turn(sdk_settings):
    assert sdk_env(sdk_settings)["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] == "1"


@pytest.fixture
def mock_client(monkeypatch):
    client = MockAnthropic()
    monkeypatch.setattr(client_mod, "get_client", lambda: client)
    return client


def test_web_and_document_commands(mock_client, capsys, tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    assert main(["messages", "web", "news?", "--domain", "a.com", "-q"]) == 0
    assert [t["name"] for t in mock_client.calls[0]["tools"]] == ["web_search", "web_fetch"]
    assert mock_client.calls[0]["tools"][0]["allowed_domains"] == ["a.com"]
    assert main(["messages", "document", "what?", "--file", "a.txt", "--upload", "--effort", "low", "-q"]) == 0
    assert mock_client.calls[1]["messages"][0]["content"][0]["source"]["type"] == "file"
    assert mock_client.calls[1]["output_config"] == {"effort": "low"} and not mock_client.files.stored
    assert main(["messages", "document", "what?"]) == 1
    assert main(["messages", "search", "text?", "--file", "a.txt", "--grounding", "retrieve", "-q"]) == 0
    assert main(["messages", "search", "text?"]) == 1
    assert main(["messages", "remember", "hi", "-q"]) == 0
    assert main(["messages", "hosted", "hi", "-q"]) == 1  # not on the mock
    assert main(["messages", "document", "what?", "--file", "none.txt"]) == 1
    assert "none.txt" in capsys.readouterr().err


def test_batch_command_reports_failures_and_can_be_continued(mock_client, capsys, tmp_path):
    (tmp_path / "p.txt").write_text("one\n\ntwo\n")
    mock_client.batch_errors = {"line-2"}
    assert main(["messages", "batch", "--file", "p.txt", "-q"]) == 1
    captured = capsys.readouterr()
    rows = [json.loads(line) for line in captured.out.splitlines()]
    assert [(r["id"], r["status"]) for r in rows] == [("line-1", "succeeded"), ("line-2", "errored")]
    batch_id = captured.err.split()[1].rstrip(",")
    assert main(["messages", "batch", "--batch-id", batch_id, "-q"]) == 1


def test_refusal_and_cut_off_stream_are_not_a_success(mock_client, capsys):
    mock_client.script = [text_reply("", stop_reason="refusal"), text_reply("half", stop_reason="max_tokens")]
    assert main(["messages", "ask", "hi", "-q"]) == 1
    assert main(["messages", "stream", "hi", "-q"]) == 1
    assert "max_tokens" in capsys.readouterr().err


def workflow(monkeypatch, *results):
    """`sdk workflow` with a fake agent. Returns the configs of the steps that ran."""
    from claude_lab.agent_sdk import runner

    seen, queue = [], list(results)

    async def fake(prompt, config):
        seen.append(config)
        yield AgentEvent("result", result=queue.pop(0))

    monkeypatch.setenv("LAB_FEATURE", "sdk")
    get_settings.cache_clear()
    monkeypatch.setattr(runner, "stream_agent", fake)
    return seen


def review(verdict):
    return AgentResult(cost_usd=0.1, structured_output={"verdict": verdict, "issues": ["x"]})


def test_workflow_shares_one_cap_and_reports_the_review(monkeypatch, capsys):
    step = AgentResult(text="did it", cost_usd=0.1)
    seen = workflow(monkeypatch, step, step, review("pass"))
    assert main(["sdk", "workflow", "goal", "--mode", "edit", "--max-cost", "1", "-q"]) == 0
    assert [round(c.max_budget_usd, 2) for c in seen] == [1, 0.9, 0.8]
    assert [c.permission_mode for c in seen] == ["plan", "default", "dontAsk"]
    assert "did it" in capsys.readouterr().out
    workflow(monkeypatch, step, step, review("fail"), step, review("fail"))
    assert main(["sdk", "workflow", "goal", "--mode", "edit", "--max-cost", "1", "-q"]) == 1
    workflow(monkeypatch, AgentResult(text="plan", cost_usd=2))
    assert main(["sdk", "workflow", "goal", "--mode", "edit", "--max-cost", "1", "-q"]) == 1


def test_workflow_changes_nothing_without_a_yes(monkeypatch, capsys):
    seen = workflow(monkeypatch, AgentResult(text="the plan"))
    assert main(["sdk", "workflow", "goal", "-q"]) == 1  # no terminal, so nobody can approve
    captured = capsys.readouterr()
    assert len(seen) == 1 and "the plan" in captured.out and "not approved" in captured.err


SETTINGS = '{"env": {}}'
ID = "2f47f8a0-4f10-4360-aee0-804b4ee2de76"


@pytest.fixture
def asked(monkeypatch):
    """The configs of `sdk ask` runs, with a fake conversation."""
    from claude_lab.agent_sdk import claude_code

    monkeypatch.setattr(claude_code, "is_trusted", lambda folder: True)
    seen = []

    class Fake:
        def __init__(self, config):
            seen.append(config)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def stream(self, prompt):
            yield AgentEvent("result", result=AgentResult(text="ok"))

    monkeypatch.setattr(sessions, "Conversation", Fake)
    monkeypatch.setenv("LAB_FEATURE", "sdk")
    get_settings.cache_clear()
    return seen


def test_sdk_ask_has_the_defaults_of_claude_code(asked, monkeypatch):
    assert main(["sdk", "ask", "hi", "-q"]) == 0
    c = asked[0]
    assert c.like_claude_code and c.system_prompt["preset"] == "claude_code" and c.setting_sources is None
    assert (c.model, c.permission_mode, c.max_turns, c.max_budget_usd, c.hooks, c.can_use_tool) == (None,) * 6
    monkeypatch.setattr(sessions, "recent_sessions", lambda folder, limit: [SDKSessionInfo("newest", "", 0)])
    assert main(["sdk", "ask", "hi", "-q", "--mode", "read-only", "-c"]) == 0
    assert asked[1].permission_mode == "plan" and asked[1].resume == "newest"
    assert main(["sdk", "ask", "hi", "-q", "--permission-mode", "auto"]) == 0 and asked[2].permission_mode == "auto"
    monkeypatch.setenv("LAB_MODEL", "opus")
    monkeypatch.setenv("LAB_AUDIT_LOG", "audit.jsonl")
    get_settings.cache_clear()
    assert main(["sdk", "ask", "hi", "-q"]) == 0
    assert asked[3].model is None and "PostToolUse" in asked[3].hooks  # LAB_MODEL is for the demos


@pytest.mark.parametrize("action", [["ask", "hi"], ["chat"]])
def test_an_untrusted_folder_starts_nothing(asked, monkeypatch, capsys, action):
    from claude_lab.agent_sdk import claude_code

    monkeypatch.setattr(claude_code, "is_trusted", lambda folder: False)
    assert main(["sdk", *action, "-q"]) == 1
    assert not asked and "not trusted" in capsys.readouterr().err


def test_sdk_options_reach_the_agent(asked, monkeypatch):
    monkeypatch.setattr(sessions, "fork_at", lambda session: f"copy of {session}")
    args = ["--resume", ID, "--fork", "--max-turns", "3", "--max-cost", "0.2", "--effort", "low", "-q"]
    assert main(["sdk", "ask", "hi", *args]) == 0
    c = asked[0]
    assert (c.resume, c.max_turns, c.max_budget_usd, c.effort) == (f"copy of {ID}", 3, 0.2, "low")
    args = ["--add-dir", "..", "--allowedTools", "Bash(git *)", "Edit", "--permission-mode", "manual", "--agent", "x"]
    assert main(["sdk", "ask", "hi", *args, "-q"]) == 0
    c = asked[1]
    assert (c.allowed_tools, c.permission_mode, c.extra_args) == (
        ["Bash(git *)", "Edit"],
        "default",
        {"agent": "x", "settings": SETTINGS},
    )
    assert c.add_dirs == [Path("..").resolve()]


@pytest.mark.parametrize("by_setting", [True, False])
def test_a_lean_run_leaves_out_rare_tools(asked, monkeypatch, by_setting):
    if by_setting:
        monkeypatch.setenv("LAB_LEAN", "true")
        get_settings.cache_clear()
    else:
        monkeypatch.setenv("LAB_LEAN", "")  # what the run sets is undone after the test
    flags = [] if by_setting else ["--lean"]
    assert main(["sdk", "ask", "hi", "-q", "--disallowedTools", "Bash", "--mode", "edit", *flags]) == 0
    assert asked[0].disallowed_tools[0] == "Bash" and "Workflow" in asked[0].disallowed_tools
    assert "disableClaudeAiConnectors" in asked[0].extra_args["settings"]


def test_bad_arguments_and_version(capsys):
    for args in (["sdk", "ask", "hi", "--fork"], ["messages", "ask", "hi", "--max-cost", "-1"]):
        with pytest.raises(SystemExit, match="2"):
            main(args)
    with pytest.raises(SystemExit, match="0"):
        main(["--version"])
    assert "claude-lab 0." in capsys.readouterr().out


def test_evals_with_own_cases_and_model(mock_client, capsys, tmp_path):
    (tmp_path / "c.jsonl").write_text('{"id": "one", "prompt": "hi", "contains": ["mock"]}\n')
    assert main(["evals", "--backend", "messages", "--dataset", "c.jsonl", "--model", "sonnet"]) == 0
    assert mock_client.calls[0]["model"] == "claude-sonnet-5-6" and "PASS one" in capsys.readouterr().out


def test_datasets_are_in_the_package():
    assert (Path(config.__file__).parent / "evals" / "datasets" / "smoke.jsonl").is_file()


def test_batch_that_could_pass_the_cap_is_not_sent(mock_client, capsys, tmp_path):
    (tmp_path / "p.txt").write_text("one\ntwo\n")
    command = ["messages", "batch", "--file", "p.txt", "-q", "--model", "opus"]
    assert main([*command, "--max-cost", "0.1"]) == 1
    assert "could cost up to" in capsys.readouterr().err
    assert main([*command, "--max-cost", "1"]) == 0
