import contextlib
import json

import pytest
from claude_agent_sdk.types import PermissionRuleValue, PermissionUpdate, ToolPermissionContext

from claude_lab.agent_sdk.claude_code import PermissionPrompt, claude_code_config, is_trusted, trust
from claude_lab.agent_sdk.options import KEEP_VERSION, build_options

RULE = PermissionUpdate(
    type="addRules", rules=[PermissionRuleValue("Bash", "make test")], behavior="allow", destination="localSettings"
)
EDITS = PermissionUpdate(type="setMode", mode="acceptEdits", destination="session")


class User:
    """Answers the questions in order and remembers what was offered."""

    def __init__(self, *picks, typed=""):
        self.picks, self.typed, self.offered = list(picks), typed, []

    def pick(self, title, choices, default):
        self.offered.append((title, [label for _, label in choices]))
        return self.picks.pop(0)

    async def decide(self, tool, args, **context):
        prompt = PermissionPrompt(self.pick, lambda _: self.typed, lambda *_: None, contextlib.nullcontext)
        return await prompt.decide(tool, args, ToolPermissionContext(**context))


async def test_always_saves_the_rule_claude_code_suggests():
    user = User("always")
    result = await user.decide("Bash", {"command": "make test"}, suggestions=[RULE])
    assert result.behavior == "allow" and result.updated_permissions == [RULE]
    assert "don't ask again in this project for Bash(make test)" in user.offered[0][1][1]
    user = User("yes")
    assert (await user.decide("Write", {}, suggestions=[EDITS])).updated_permissions is None
    assert "allow all edits in this session" in user.offered[0][1][1]


async def test_always_is_not_offered_without_a_rule_or_an_automatic_check():
    for context in ({}, {"suggestions": [RULE], "auto_mode_unchecked": True}):
        user = User("yes")
        await user.decide("Bash", {}, **context)
        assert len(user.offered[0][1]) == 2


async def test_no_with_a_reason_goes_on_and_without_one_stops():
    said = await User("no", typed="use uv").decide("Bash", {})
    assert "use uv" in said.message and not said.interrupt
    assert (await User("no").decide("Bash", {})).interrupt and (await User(None).decide("Bash", {})).interrupt


QUESTION = {"question": "Which?", "header": "DB", "options": [{"label": "A", "description": "a"}, {"label": "B"}]}


@pytest.mark.parametrize(
    "question,user,answer",
    [
        (QUESTION, User("B"), "B"),
        (QUESTION, User("other", typed="C"), "C"),
        ({**QUESTION, "multiSelect": True}, User(typed="1, 2"), ["A", "B"]),
        ({**QUESTION, "multiSelect": True}, User(typed="3"), "3"),  # no such number, so it is an answer in words
    ],
)
async def test_answers_to_claudes_questions(question, user, answer):
    result = await user.decide("AskUserQuestion", {"questions": [question]})
    assert result.updated_input == {"questions": [question], "answers": {"Which?": answer}}


async def test_no_answer_stops_the_turn():
    assert (await User(None).decide("AskUserQuestion", {"questions": [QUESTION]})).interrupt


async def test_a_plan_is_approved_with_a_mode_or_sent_back():
    result = await User("acceptEdits").decide("ExitPlanMode", {"plan": "p"})
    assert result.updated_permissions == [EDITS]
    assert (await User("default").decide("ExitPlanMode", {"plan": "p"})).updated_permissions[0].mode == "default"
    assert "smaller" in (await User("no", typed="smaller").decide("ExitPlanMode", {"plan": "p"})).message


def test_options_are_those_of_the_claude_command(monkeypatch, sdk_settings, tmp_path):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    o = build_options(claude_code_config(), sdk_settings)
    assert (o.setting_sources, o.strict_mcp_config) == (None, False)
    assert o.cli_path is None and o.enable_file_checkpointing  # the engine inside the SDK, never a `claude` on PATH
    assert (o.permission_mode, o.max_turns, o.max_budget_usd, o.model) == (None,) * 4
    assert o.env["CLAUDE_CODE_OAUTH_TOKEN"] == sdk_settings.sdk_token  # no login on this computer
    (tmp_path / ".credentials.json").write_text("{}")
    env = build_options(claude_code_config(), sdk_settings).env
    assert env == {"ANTHROPIC_API_KEY": "", "CLAUDE_CODE_OAUTH_TOKEN": "", **KEEP_VERSION}  # it renews its own login


def test_trust_is_read_from_claude_code(monkeypatch, tmp_path):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    assert not is_trusted(tmp_path)
    (tmp_path / ".claude.json").write_text(json.dumps({"projects": {"/a": {"hasTrustDialogAccepted": True}, "/b": {}}}))
    assert is_trusted(tmp_path.__class__("/a/sub")) and not is_trusted(tmp_path.__class__("/b"))


def test_trust_is_saved_next_to_what_is_there(monkeypatch, tmp_path):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    (tmp_path / ".claude.json").write_text(json.dumps({"theme": "dark", "projects": {str(tmp_path): {"x": 1}}}))
    trust(tmp_path)
    saved = json.loads((tmp_path / ".claude.json").read_text())
    assert saved == {"theme": "dark", "projects": {str(tmp_path): {"x": 1, "hasTrustDialogAccepted": True}}}
    assert is_trusted(tmp_path / "sub") and [p.name for p in tmp_path.iterdir()] == [".claude.json"]  # no lock left
