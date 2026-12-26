import io
import re
from pathlib import Path

import anthropic
import pytest
from claude_agent_sdk import StreamEvent, SystemMessage, TextBlock, ToolResultBlock, ToolUseBlock, UserMessage
from pydantic import BaseModel

from claude_lab.agent_sdk.options import AgentConfig
from claude_lab.agent_sdk.runner import AgentEvent, AgentResult, stream_agent, summarize_input
from claude_lab.messages_api.demo_tools import build_demo_tools
from claude_lab.messages_api.mock import MockAnthropic, api_error, text_reply, tool_calls
from claude_lab.messages_api.tools import ToolRegistry, run_tool_loop
from claude_lab.progress import Progress
from tests.agent_sdk.conftest import FakeQuery, assistant, result_message


def test_summarize_input_picks_the_telling_field_and_redacts():
    assert summarize_input({"command": "ls -la", "timeout": 5}) == "ls -la"
    assert "hunter2hunter2" not in summarize_input({"command": "echo password=hunter2hunter2"})
    assert len(summarize_input({"command": "x" * 500})) == 100
    edit = {"file_path": f"{Path.cwd()}/src/a.py", "old_string": "x", "new_string": "y\nz"}
    assert summarize_input(edit) == "src/a.py, -1 +2 lines"
    assert summarize_input({"taskId": "1", "status": "done"}) == "taskId=1, status=done"


async def test_stream_emits_start_tool_calls_results_and_subagent_flag(sdk_settings):
    fake = FakeQuery(
        SystemMessage("init", {"model": "claude-haiku-5-5", "tools": ["Read", "Grep"]}),
        assistant(TextBlock("Looking"), ToolUseBlock("1", "Grep", {"pattern": "retry"})),
        UserMessage([ToolResultBlock("1", "src/a.py:3: retry", False)]),
        AssistantMessage_from_subagent(),
        UserMessage([ToolResultBlock("2", "denied by hook", True)], parent_tool_use_id="p1"),
        result_message("done"),
    )
    events = [e async for e in stream_agent("hi", AgentConfig(), settings=sdk_settings, query_fn=fake)]
    assert [e.kind for e in events] == ["start", "text", "tool_use", "tool_result", "tool_use", "tool_result", "result"]
    assert events[2].detail == "retry" and events[3].detail.startswith("src/a.py")
    assert events[4].subagent and events[5].is_error and events[5].subagent


def AssistantMessage_from_subagent():
    from claude_agent_sdk import AssistantMessage

    return AssistantMessage(
        content=[ToolUseBlock("2", "Read", {"file_path": "x.py"})], model="m", parent_tool_use_id="p1"
    )


def render(fn, *events):
    out = io.StringIO()
    p = Progress(out, color=False)
    for e in events:
        getattr(p, fn)(e)
    return out.getvalue()


def test_agent_progress_lines():
    text = render(
        "agent_event",
        AgentEvent("tool_use", tool="Grep", detail="retry"),
        AgentEvent("tool_result", detail="3 matches"),
        AgentEvent("tool_use", tool="Read", detail="x.py", subagent=True),
        AgentEvent("tool_result", detail="blocked", is_error=True, subagent=True),
        AgentEvent("result", result=AgentResult(num_turns=2, duration_ms=1500, cost_usd=0.01)),
    )
    assert "⏺ Grep(retry)" in text and "⎿ 3 matches" in text
    assert "    ⏺ subagent Read(x.py)" in text and "✔ done: 2 turn(s), 1.5s, $0.0100" in text


def test_quiet_prints_nothing_and_color_is_only_for_terminals():
    out = io.StringIO()
    Progress(out, enabled=False).agent_event(AgentEvent("tool_use", tool="Grep", detail="x"))
    assert out.getvalue() == ""
    assert "\033[" not in render("agent_event", AgentEvent("tool_use", tool="Grep", detail="x"))
    colored = io.StringIO()
    Progress(colored, color=True).agent_event(AgentEvent("tool_use", tool="Grep", detail="x"))
    assert "\033[" in colored.getvalue()


def test_tool_loop_reports_each_step():
    mock = MockAnthropic([tool_calls(("calculator", {"expression": "2+2"})), text_reply("It is 4")])
    seen = []
    run_tool_loop(mock, ToolRegistry(build_demo_tools()), "2+2?", on_event=seen.append)
    assert [e.kind for e in seen] == ["turn", "tool_call", "tool_result", "turn", "answer", "done"]
    assert "calculator" in seen[1].text and "4" in seen[2].text
    text = render("loop_event", *seen)
    assert "⏺ calculator" in text and "✔ 2 turn(s)" in text and "~$" in text


def test_last_main_text_is_the_answer_and_is_not_repeated_as_progress():
    text = render(
        "agent_event",
        AgentEvent("text", "Let me search"),
        AgentEvent("tool_use", tool="Grep", detail="x"),
        AgentEvent("thinking", "   "),
        AgentEvent("text", "The final answer"),
        AgentEvent("result", result=AgentResult()),
    )
    assert "Let me search" in text and "final answer" not in text and "thinking" not in text


async def test_text_is_shown_while_it_is_written_and_kept_when_the_turn_is_stopped(sdk_settings):
    def piece(text, parent=None):
        event = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}}
        return StreamEvent("u", "s-1", event, parent_tool_use_id=parent)

    fake = FakeQuery(piece("Hello "), piece("from a subagent", "p1"), piece("**world**"), result_message("x"))
    events = [e async for e in stream_agent("hi", AgentConfig(), settings=sdk_settings, query_fn=fake)]
    out = io.StringIO()
    p = Progress(out, color=True)
    with p.working():
        for e in events[:-1]:
            p.agent_event(e)
        p.console.print(p._view())
        assert "Hello world" in re.sub(r"\x1b\[[0-9;]*m", "", out.getvalue()) and "writing… 0s" in out.getvalue()
    stopped = AgentEvent("result", result=AgentResult(num_turns=1, terminal_reason="aborted_streaming"))
    text = render("agent_event", *events[:-1], stopped)
    assert "● Hello **world**" in text and "interrupted" in text and "subagent" not in text


async def test_tool_output_is_cut_to_its_first_line(sdk_settings):
    fake = FakeQuery(UserMessage([ToolResultBlock("1", "\none\ntwo\nthree\n", False)]), result_message("x"))
    events = [e async for e in stream_agent("hi", AgentConfig(), settings=sdk_settings, query_fn=fake)]
    assert events[0].detail == "one (+2 lines)"


def test_session_start_is_shown_once_per_progress_object():
    out = io.StringIO()
    p = Progress(out, color=False)
    p.agent_event(AgentEvent("start", "claude-haiku-5-5", "31 tools"))
    p.agent_event(AgentEvent("start", "claude-haiku-5-5", "31 tools"))
    assert out.getvalue().count("session started") == 1


def test_assistant_reports_each_call_retries_and_refusals():
    from claude_lab.messages_api.basic import Assistant
    from claude_lab.messages_api.resilience import RetryPolicy

    mock = MockAnthropic([api_error(529), text_reply("hi")])
    seen = []
    bot = Assistant(mock, retry=RetryPolicy(base_delay=0, jitter=0), on_event=seen.append)
    assert bot.ask("hello").text == "hi"
    assert [e.kind for e in seen] == ["turn", "retry", "done"]
    assert "retry 1/3" in seen[1].text and "1 message(s) in context" in seen[0].text


def test_extract_reports_validation_feedback_attempts():
    from claude_lab.messages_api import structured

    class Item(BaseModel):
        n: int

    mock = MockAnthropic([text_reply('{"n": "x"}'), text_reply('{"n": 2}')])
    seen = []
    got = structured.extract_json_schema(mock, Item, "go", on_event=seen.append)
    assert got.attempts == 2
    assert [e.kind for e in seen] == ["turn", "note", "turn"] and seen[1].is_error


def test_failed_tool_loop_turn_is_cut_off_the_shared_history():
    history = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "ok"}]
    mock = MockAnthropic([tool_calls(("calculator", {"expression": "1+1"})), api_error(400)])
    with pytest.raises(anthropic.BadRequestError):
        run_tool_loop(mock, ToolRegistry(build_demo_tools()), "2+2?", history=history)
    assert len(history) == 2
