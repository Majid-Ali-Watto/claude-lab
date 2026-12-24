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
