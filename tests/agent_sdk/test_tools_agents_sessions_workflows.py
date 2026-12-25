import asyncio
from pathlib import Path

import pytest
from pydantic import BaseModel

from claude_lab.agent_sdk import mcp_servers, subagents, tools
from claude_lab.agent_sdk.options import AgentConfig
from claude_lab.agent_sdk.runner import AgentResult
from claude_lab.agent_sdk.sessions import resume_config
from claude_lab.agent_sdk.structured import output_format_for, parse_result
from claude_lab.agent_sdk.workflows import fan_out, plan_execute_review
from claude_lab.errors import ValidationFailedError
from tests.agent_sdk.conftest import canned

ROOT = Path(__file__).resolve().parents[2]


# ---- in-process tools
async def test_tool_handlers():
    assert (await tools.word_count.handler({"text": "a b c"}))["content"][0]["text"] == "3"
    assert "open" in (await tools.get_ticket.handler({"ticket_id": "T-1"}))["content"][0]["text"]
    assert (await tools.get_ticket.handler({"ticket_id": "nope"}))["is_error"]
    assert (await tools.create_ticket.handler({"title": "  "}))["is_error"]
    tools.TICKETS.pop("T-2", None)


def test_annotations_mark_read_only_tools_and_the_server_is_built():
    assert tools.word_count.annotations.read_only_hint and tools.create_ticket.annotations.read_only_hint is False
    assert tools.lab_server()["name"] == "lab" and tools.tool_id("word_count") == "mcp__lab__word_count"


# ---- subagents and the project .claude folder
def test_subagents_are_read_only_where_it_matters():
    r = subagents.LAB_AGENTS["researcher"]
    assert set(r.tools) == {"Read", "Grep", "Glob"} and r.model == "claude-haiku-5-5"
    assert "Edit" not in subagents.REVIEWER.tools and "Agent" not in (r.tools or [])


def test_project_claude_folder_has_valid_frontmatter():
    for rel in (
        ".claude/agents/decision-researcher.md",
        ".claude/skills/summarize-diff/SKILL.md",
        ".claude/commands/review.md",
    ):
        text = (ROOT / rel).read_text()
        assert text.startswith("---\n") and "description:" in text.split("---")[1], rel
    assert (ROOT / ".claude/CLAUDE.md").exists()


# ---- MCP
def test_mcp_server_configs_and_tool_names(sdk_settings):
    cfg = mcp_servers.awaitdecision(sdk_settings)["awaitdecision-mcp"]
    assert cfg["type"] == "http" and cfg["headers"] == {}
    assert mcp_servers.http_server("http://x", "TOK")["headers"] == {"Authorization": "Bearer ${TOK}"}
    allowed = mcp_servers.allowed_tools("awaitdecision-mcp", mcp_servers.AWAITDECISION_READ_TOOLS)
    assert "mcp__awaitdecision-mcp__search_questions" in allowed and not any("create" in t for t in allowed)


# ---- structured output
class Out(BaseModel):
    n: int


def test_structured_output_parse():
    assert output_format_for(Out)["type"] == "json_schema"
    assert parse_result(AgentResult(structured_output={"n": 3}), Out).n == 3
    for bad in (AgentResult(), AgentResult(structured_output={"n": "x"})):
        with pytest.raises(ValidationFailedError):
            parse_result(bad, Out)


# ---- sessions
def test_resume_and_fork_do_not_change_the_original_config():
    base = AgentConfig()
    forked = resume_config(base, "abc", fork=True)
    assert forked.resume == "abc" and forked.fork_session and base.resume is None


# ---- workflows
PASS, FAIL = {"verdict": "pass", "issues": []}, {"verdict": "fail", "issues": ["no tests"]}


async def test_workflow_happy_path_uses_plan_mode_and_adds_costs():
    run = canned(structured=[PASS])
    out = await plan_execute_review(
        "add a feature",
        plan_config=AgentConfig(),
        execute_config=AgentConfig(),
        review_config=AgentConfig(),
        runner=run,
    )
    assert out.steps == ["plan", "approved", "execute", "review"] and out.review.verdict == "pass"
    assert run.configs[0].permission_mode == "plan" and run.configs[2].output_format
    assert out.cost_usd == pytest.approx(0.03)


async def test_workflow_stops_when_the_plan_is_not_approved():
    async def no(plan):
        return False

    run = canned()
    out = await plan_execute_review(
        "x",
        plan_config=AgentConfig(),
        execute_config=AgentConfig(),
        review_config=AgentConfig(),
        approve=no,
        runner=run,
    )
    assert not out.approved and out.steps == ["plan"] and len(run.prompts) == 1


async def test_failed_review_triggers_a_fix_attempt_with_the_issues():
    run = canned(structured=[FAIL, PASS])
    out = await plan_execute_review(
        "x", plan_config=AgentConfig(), execute_config=AgentConfig(), review_config=AgentConfig(), runner=run
    )
    assert out.attempts == 2 and "no tests" in run.prompts[3]


async def test_workflow_gives_up_after_max_attempts():
    out = await plan_execute_review(
        "x",
        plan_config=AgentConfig(),
        execute_config=AgentConfig(),
        review_config=AgentConfig(),
        runner=canned(structured=[FAIL, FAIL]),
        max_attempts=2,
    )
    assert out.review.verdict == "fail" and out.attempts == 2


async def test_fan_out_is_parallel_but_capped_and_isolates_failures():
    running, peak = 0, 0

    async def runner(prompt, config):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1
        if prompt == "bad":
            raise RuntimeError("boom")
        return AgentResult(text=prompt)

    results = await fan_out(["a", "bad", "c", "d", "e"], AgentConfig(), max_concurrency=2, runner=runner)
    assert (
        peak == 2
        and isinstance(results[1], RuntimeError)
        and [r.text for r in results if isinstance(r, AgentResult)] == ["a", "c", "d", "e"]
    )
