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
