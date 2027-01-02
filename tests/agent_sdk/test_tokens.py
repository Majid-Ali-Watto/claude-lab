"""Token use: what the lab adds to a chat, and the report of where the tokens go."""

import json

import pytest

from claude_lab import cli
from claude_lab.agent_sdk import claude_code, tokens
from claude_lab.agent_sdk.claude_code import session_settings
from claude_lab.agent_sdk.options import AgentConfig
from claude_lab.config import get_settings


@pytest.mark.parametrize(
    "user,given,sent",
    [
        ({}, None, None),  # Claude Code loads them on demand by itself, and knows which proxies can't
        ({"env": {"ENABLE_TOOL_SEARCH": "auto:5"}}, None, "true"),  # they would load all at once until the limit
        ({"env": {"ENABLE_TOOL_SEARCH": "false"}}, None, None),  # the user wants them all: nothing is changed
        ({}, '{"env": {"ENABLE_TOOL_SEARCH": "false"}}', "false"),
        ({"env": {"ENABLE_TOOL_SEARCH": "auto"}}, '{"env": {"A": "b"}, "theme": "dark"}', "true"),
    ],
)
def test_tool_definitions_load_on_demand_unless_the_user_wants_them(tmp_path, user, given, sent):
    (tmp_path / "claude-config").mkdir()
    (tmp_path / "claude-config" / "settings.json").write_text(json.dumps(user))
    settings = json.loads(session_settings(given))
    assert settings["env"].get("ENABLE_TOOL_SEARCH") == sent
    if given and "theme" in given:
        assert settings["theme"] == "dark" and settings["env"]["A"] == "b"  # what the user passed stays


def test_the_folders_settings_count_before_the_users(tmp_path, monkeypatch):
    monkeypatch.setenv("ENABLE_TOOL_SEARCH", "auto")
    assert json.loads(session_settings(None))["env"] == {"ENABLE_TOOL_SEARCH": "true"}
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "settings.json").write_text('{"env": {"ENABLE_TOOL_SEARCH": "false"}}')
    assert json.loads(session_settings(None))["env"] == {}


def test_a_lean_chat_goes_without_connectors_unless_the_user_says_otherwise():
    assert "disableClaudeAiConnectors" not in json.loads(session_settings(None))
    assert json.loads(session_settings(None, lean=True))["disableClaudeAiConnectors"]
    given = '{"disableClaudeAiConnectors": false, "env": {"SLASH_COMMAND_TOOL_CHAR_BUDGET": "9"}}'
    settings = json.loads(session_settings(given, lean=True))
    assert settings["disableClaudeAiConnectors"] is False
    assert settings["env"]["SLASH_COMMAND_TOOL_CHAR_BUDGET"] == "9"


def test_damaged_settings_are_no_settings(tmp_path):
    (tmp_path / "claude-config").mkdir()
    for text in ("{", "[]"):
        (tmp_path / "claude-config" / "settings.json").write_text(text)
        assert claude_code.user_settings() == {}


USAGE = {
    "model": "claude-opus-5-6",
    "totalTokens": 30_000,
    "categories": [
        {"name": "System prompt", "tokens": 3_000},
        {"name": "System tools", "tokens": 11_000},
        {"name": "MCP tools (deferred)", "tokens": 170_000},
        {"name": "Free space", "tokens": 900_000},
    ],
    "mcpInstructions": [
        {"serverName": "claude.ai Atlassian", "tokens": 333},
        {"serverName": "claude.ai Atlassian MCP", "tokens": 986},
        {"serverName": "small", "tokens": 20},
    ],
    "skills": {"tokens": 7_000, "includedSkills": 50, "skillFrontmatter": [{"name": "dataviz", "tokens": 482}]},
    "memoryFiles": [{"tokens": 900}],
}


def test_the_report_leaves_out_what_is_not_sent_and_names_what_can_go():
    assert tokens.parts(USAGE) == [("System tools", 11_000), ("System prompt", 3_000)]
    lines = tokens.advice(USAGE, {"ENABLE_TOOL_SEARCH": "auto"})
    assert len(lines) == 4 and "twice the same service? claude.ai Atlassian MCP and claude.ai Atlassian" in lines
    assert "Atlassian MCP (986)" in lines[1] and "small" not in lines[1] and "dataviz (482)" in lines[3]
    assert tokens.advice({"categories": []}, {}) == []


async def test_it_waits_until_all_servers_are_there(monkeypatch):
    sizes, waiting = iter([10, 30, 30, 30, 30, 50, 50, 50, 50]), iter([True, True, True] + [False] * 9)

    class Chat:
        def __init__(self, config):
            assert config.can_use_tool is None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def context(self):
            return {"totalTokens": next(sizes)}

        async def connecting(self):  # a slow server: the size stands still meanwhile
            return next(waiting)

    async def no_wait(_):
        pass

    monkeypatch.setattr(tokens, "Conversation", Chat)
    monkeypatch.setattr(tokens, "SETTLED", 1.0)
    monkeypatch.setattr(tokens.asyncio, "sleep", no_wait)
    assert (await tokens.measure(AgentConfig(can_use_tool=print)))["totalTokens"] == 50


def test_a_script_can_watch_the_size(monkeypatch, capsys):
    async def measure(_):
        return USAGE

    monkeypatch.setattr(tokens, "measure", measure)
    monkeypatch.setattr(claude_code, "is_trusted", lambda folder: True)
    monkeypatch.setenv("LAB_FEATURE", "sdk")
    get_settings.cache_clear()
    assert cli.main(["tokens", "--max", "40000"]) == 0 and cli.main(["tokens", "--max", "20000"]) == 1
    assert "Total: 30,000" in capsys.readouterr().out
