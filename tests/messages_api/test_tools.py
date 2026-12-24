import pytest

from claude_lab.errors import LoopLimitError, UnusableReplyError
from claude_lab.messages_api.demo_tools import build_demo_tools, safe_eval
from claude_lab.messages_api.mock import MockAnthropic, text_reply, tool_calls
from claude_lab.messages_api.tools import Tool, ToolCall, ToolRegistry, run_tool_loop


def registry(**kw):
    return ToolRegistry(build_demo_tools(kw.pop("notes", None)), **kw)


def test_loop_runs_tool_and_returns_final_text():
    mock = MockAnthropic([tool_calls(("calculator", {"expression": "2+3*4"})), text_reply("The answer is 14")])
    out = run_tool_loop(mock, registry(), "compute")
    assert out.text == "The answer is 14" and out.turns == 2 and [c.name for c in out.tool_calls] == ["calculator"]
    result = mock.calls[1]["messages"][-1]["content"][0]
    assert result["type"] == "tool_result" and "14" in result["content"] and not result["is_error"]


def test_parallel_calls_are_answered_in_one_message_in_order():
    mock = MockAnthropic(
        [tool_calls(("calculator", {"expression": "1+1"}), ("calculator", {"expression": "2+2"})), text_reply("done")]
    )
    run_tool_loop(mock, registry(), "go")
    results = mock.calls[1]["messages"][-1]["content"]
    assert len(results) == 2 and "2" in results[0]["content"] and "4" in results[1]["content"]


def test_errors_become_error_results_not_crashes():
    reg = registry()
    assert reg.execute(ToolCall("1", "nope", {})).is_error
    assert reg.execute(ToolCall("1", "calculator", {})).is_error  # missing field
    bad = reg.execute(ToolCall("1", "calculator", {"expression": "__import__('os')"}))
    assert bad.is_error and "allowed" in bad.content


def test_write_tools_need_approval():
    notes = {}
    reg = registry(notes=notes)
    call = ToolCall("1", "save_note", {"title": "t", "body": "b"})
    assert reg.execute(call).is_error and notes == {}
    assert reg.execute(call, approve=lambda c, t: False).is_error
    assert not reg.execute(call, approve=lambda c, t: True).is_error and notes == {"t": "b"}


def test_results_are_labelled_as_data_redacted_and_truncated():
    big = Tool("dump", "d", build_demo_tools()[0].input_model, lambda a: "x" * 10_000 + " password=supersecret123")
    out = ToolRegistry([big], max_output_chars=300).execute(ToolCall("1", "dump", {"expression": "1"}))
    assert "untrusted" in out.content and "supersecret" not in out.content and len(out.content) < 600


def test_handler_exception_is_redacted():
    def boom(a):
        raise RuntimeError("failed with token=abcdefgh12345")

    t = Tool("boom", "d", build_demo_tools()[0].input_model, boom)
    out = ToolRegistry([t]).execute(ToolCall("1", "boom", {"expression": "1"}))
    assert out.is_error and "abcdefgh" not in out.content


def test_loop_limit():
    mock = MockAnthropic([tool_calls(("calculator", {"expression": "1"}))] * 3)
    with pytest.raises(LoopLimitError):
        run_tool_loop(mock, registry(), "x", max_turns=3)


def test_forced_tool_choice_only_on_first_turn():
    mock = MockAnthropic([tool_calls(("calculator", {"expression": "1"})), text_reply("ok")])
    run_tool_loop(mock, registry(), "x", first_tool_choice={"type": "tool", "name": "calculator"})
    assert "tool_choice" in mock.calls[0] and "tool_choice" not in mock.calls[1]


def test_requests_are_cached():
    mock = MockAnthropic()
    run_tool_loop(mock, registry(), "x")
    assert mock.calls[0]["cache_control"] == {"type": "ephemeral"}


def test_refused_or_cut_off_tool_call_is_an_error_and_leaves_the_history_usable():
    cut = tool_calls(("save_note", {"title": "t"})).model_copy(update={"stop_reason": "max_tokens"})
    for reply in (cut, text_reply("", stop_reason="refusal")):
        history = []
        with pytest.raises(UnusableReplyError):
            run_tool_loop(MockAnthropic([reply]), registry(), "x", history=history)
        assert history == []


def test_cut_off_text_is_returned_with_a_warning():
    events = []
    out = run_tool_loop(
        MockAnthropic([text_reply("part", stop_reason="max_tokens")]), registry(), "x", on_event=events.append
    )
    assert out.text == "part" and any("cut off" in e.text for e in events)


def test_pause_turn_continues():
    mock = MockAnthropic([text_reply("working", stop_reason="pause_turn"), text_reply("final")])
    assert run_tool_loop(mock, registry(), "x").text == "final"


@pytest.mark.parametrize("expr,value", [("2**3", 8), ("-(1+2)", -3), ("10/4", 2.5)])
def test_safe_eval(expr, value):
    assert safe_eval(expr) == value


def test_safe_eval_rejects_code_and_huge_powers():
    for bad in ("__import__('os')", "2**1000", "abs(1)", "((9**99)**99)**99"):
        with pytest.raises((ValueError, SyntaxError)):
            safe_eval(bad)
