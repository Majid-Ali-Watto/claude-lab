import pytest

from claude_lab.cli import build_parser, main


def test_info_prints_active_feature(capsys, monkeypatch):
    monkeypatch.setenv("LAB_FEATURE", "messages_api")
    assert main(["info"]) == 0
    assert "mock" in capsys.readouterr().out


@pytest.mark.parametrize(
    "args",
    [
        ["messages", "ask", "hi"],
        ["messages", "extract", "app crashes"],
        ["messages", "tools", "2+2"],
        ["messages", "cache", "abc "],
        ["messages", "stream", "hi"],
    ],
)
def test_messages_demos_run_on_the_mock(args, capsys):
    from claude_lab.config import get_settings

    get_settings.cache_clear()
    assert main(args) == 0
    assert capsys.readouterr().out


def test_disabled_feature_is_a_clean_error(capsys, monkeypatch):
    from claude_lab.config import get_settings

    monkeypatch.setenv("LAB_FEATURE", "messages_api")
    get_settings.cache_clear()
    assert main(["sdk", "ask", "hi"]) == 1
    assert "LAB_FEATURE=sdk" in capsys.readouterr().err
    get_settings.cache_clear()


def test_parser_requires_a_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_api_errors_are_one_clean_line(capsys, monkeypatch):
    from claude_lab.messages_api import client
    from claude_lab.messages_api.mock import MockAnthropic, api_error

    monkeypatch.setattr(client, "get_client", lambda: MockAnthropic([api_error(401, message="invalid x-api-key")] * 2))
    for action in ("ask", "stream"):
        assert main(["messages", action, "hi", "-q"]) == 1
        assert capsys.readouterr().err == "error: invalid x-api-key\n"


def test_failed_evals_fail_the_command_except_on_the_mock(capsys, monkeypatch):
    from claude_lab.config import get_settings
    from claude_lab.evals import adapters
    from claude_lab.evals.graders import EvalOutput

    assert main(["evals", "--backend", "messages"]) == 0  # the echo mock fails by design
    monkeypatch.setenv("LAB_FEATURE", "sdk")
    get_settings.cache_clear()
    monkeypatch.setattr(adapters, "sdk_responder", lambda config: lambda prompt: EvalOutput("wrong"))
    assert main(["evals"]) == 1
    get_settings.cache_clear()


def test_default_model_and_mode_are_saved_and_used(capsys, monkeypatch, tmp_path):
    from claude_lab import cli
    from claude_lab.config import get_settings

    monkeypatch.setattr(cli, "ROOT", tmp_path)
    for var in ("LAB_MODEL", "LAB_MODE"):
        monkeypatch.setenv(var, "")  # restored after the test; the commands set them
        monkeypatch.delenv(var)
    get_settings.cache_clear()
    assert main(["model", "opus"]) == 0 and main(["mode", "edit"]) == 0
    assert (tmp_path / ".env").read_text() == "LAB_MODEL=claude-opus-5-6\nLAB_MODE=edit\n"
    assert main(["messages", "ask", "hi"]) == 0
    assert "model claude-opus-5-6" in capsys.readouterr().err
    assert main(["model", "sonet"]) == 1 and "Use haiku, sonnet" in capsys.readouterr().err
    assert main(["model"]) == 0 and "claude-opus-5-6" in capsys.readouterr().out  # no terminal: only shows it
    get_settings.cache_clear()


def test_sdk_calls_go_through_the_approval_policy(capsys, monkeypatch):
    from claude_lab.agent_sdk import runner
    from claude_lab.agent_sdk.runner import AgentEvent, AgentResult
    from claude_lab.config import get_settings

    seen = []

    async def fake(prompt, config):
        seen.append(config)
        yield AgentEvent("result", result=AgentResult(text="ok"))

    monkeypatch.setenv("LAB_FEATURE", "sdk")
    get_settings.cache_clear()
    monkeypatch.setattr(runner, "stream_agent", fake)
    assert main(["sdk", "ask", "hi", "--model", "sonnet", "--mode", "edit"]) == 0
    config = seen[0]
    assert (config.model, config.permission_mode, config.allowed_tools) == ("claude-sonnet-5-6", "default", [])
    policy = config.can_use_tool.__self__
    assert policy.approvals.mode == "edit" and "Read" in policy.auto_allow
    get_settings.cache_clear()


def test_bad_setting_prints_a_message_not_a_traceback(capsys, monkeypatch):
    from claude_lab.config import get_settings

    monkeypatch.setenv("LAB_FEATURE", "nope")
    get_settings.cache_clear()
    assert main(["info"]) == 1
    err = capsys.readouterr().err
    assert "lab_feature" in err and "Traceback" not in err
    get_settings.cache_clear()
