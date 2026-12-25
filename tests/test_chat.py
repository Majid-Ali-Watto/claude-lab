from typing import ClassVar

import pytest
from claude_agent_sdk import TextBlock, ToolUseBlock

from claude_lab.agent_sdk import sessions
from claude_lab.agent_sdk.options import AgentConfig
from claude_lab.agent_sdk.runner import AgentEvent, AgentResult
from claude_lab.approvals import Answer, Approvals, Mode
from claude_lab.chat import messages_chat, sdk_chat
from claude_lab.cli import main
from claude_lab.errors import AgentRunError
from claude_lab.messages_api.demo_tools import build_demo_tools
from claude_lab.messages_api.mock import MockAnthropic, api_error, text_reply, tool_calls
from claude_lab.messages_api.tools import ToolRegistry
from claude_lab.progress import Progress
from claude_lab.ui import ChatStatus
from tests.agent_sdk.conftest import assistant, result_message


def inputs(*lines):
    it = iter(lines)

    def read(prompt):
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None

    return read


class FakeConversation:
    def __init__(self):
        self.prompts, self.models = [], []

    async def stream(self, prompt):
        self.prompts.append(prompt)
        yield AgentEvent("tool_use", tool="Grep", detail="x")
        yield AgentEvent("result", result=AgentResult(text=f"answer {len(self.prompts)}", cost_usd=0.01))

    async def switch_model(self, model):
        self.models.append(model)


async def test_sdk_chat_takes_message_after_message_until_exit():
    chat, out = FakeConversation(), []
    read = inputs("first", "", "/help", "/model claude-sonnet-5-5", "second", "/exit", "never read")
    total = await sdk_chat(chat, Progress(enabled=False), read=read, out=out.append)
    assert chat.prompts == ["first", "second"] and chat.models == ["claude-sonnet-5-5"]
    assert "answer 1" in out and "answer 2" in out and total == pytest.approx(0.02)


async def test_sdk_chat_survives_a_failed_turn():
    class Failing(FakeConversation):
        async def stream(self, prompt):
            raise AgentRunError("boom")
            yield

    out = []
    await sdk_chat(Failing(), Progress(enabled=False), read=inputs("x", "y"), out=out.append)
    assert out.count("error: boom") == 2


async def test_sdk_chat_reports_a_turn_stopped_by_a_limit_and_a_rejected_model():
    class Limited(FakeConversation):
        async def stream(self, prompt):
            yield AgentEvent("result", result=AgentResult(cost_usd=0.5, is_error=True, subtype="error_max_budget_usd"))

        async def switch_model(self, model):
            raise AgentRunError("unknown model")

    out = []
    read = inputs("x", "/model claude-nope", "/model nope")
    total = await sdk_chat(Limited(), Progress(enabled=False), read=read, out=out.append)
    assert total == 0.5 and any("error_max_budget_usd" in o for o in out) and "error: unknown model" in out
    assert any(o.startswith("error: unknown model 'nope'") for o in out)


async def test_sdk_chat_picks_model_and_mode_from_a_list_and_takes_short_names():
    chat, out, status = FakeConversation(), [], ChatStatus("claude-haiku-5-5")
    picks = iter(["claude-sonnet-5-5", None, Mode.EDIT])
    read = inputs("/model", "/model", "/mode", "/model opus", "/mode nope", "/modle opus", "/etc/hosts is what?")
    await sdk_chat(chat, Progress(enabled=False), status=status, read=read, out=out.append, pick=lambda *a: next(picks))
    assert chat.models == ["claude-sonnet-5-5", "claude-opus-5-6"] and status.model == "claude-opus-5-6"
    assert "model: claude-sonnet-5-5 (not changed)" in out  # the second pick was cancelled
    assert status.approvals.mode is Mode.EDIT and any("unknown mode 'nope'" in o for o in out)
    assert chat.prompts == ["/etc/hosts is what?"]  # a typo is not sent to the model, a path is


def test_messages_chat_asks_before_a_tool_that_writes():
    save = tool_calls(("save_note", {"title": "t", "body": "b"}))
    asked = []

    def ask(tool, args, is_edit):
        asked.append((tool, is_edit))
        return Answer.ONCE

    mock = MockAnthropic([m for _ in range(3) for m in (save, text_reply("ok"))])
    status = ChatStatus("claude-haiku-5-5", approvals=Approvals(ask=ask))
    read = inputs("save", "/mode edit", "save", "/mode read-only", "save")
    messages_chat(
        mock, ToolRegistry(build_demo_tools()), Progress(enabled=False), status=status, read=read, out=lambda s: None
    )
    results = [c["messages"][-1]["content"][0]["is_error"] for c in mock.calls[1::2]]
    assert asked == [("save_note", True)] and results == [False, False, True]


async def test_sdk_chat_ends_on_ctrl_d():
    chat = FakeConversation()
    await sdk_chat(chat, Progress(enabled=False), read=inputs("only"), out=lambda s: None)
    assert chat.prompts == ["only"]


def run_messages_chat(mock, *lines):
    out = []
    ledger = messages_chat(
        mock, ToolRegistry(build_demo_tools()), Progress(enabled=False), read=inputs(*lines), out=out.append
    )
    return out, ledger


def test_messages_chat_keeps_context_and_can_clear():
    mock = MockAnthropic()
    out, ledger = run_messages_chat(mock, "one", "two", "/clear", "three")
    assert [len(c["messages"]) for c in mock.calls] == [1, 3, 1]  # context grew, then was cleared
    assert any("history cleared" in o for o in out) and any("4 message(s) in context" in o for o in out)
    assert len(ledger.calls) == 3


def test_messages_chat_runs_tools_and_switches_model():
    mock = MockAnthropic([tool_calls(("calculator", {"expression": "2+2"})), text_reply("It is 4"), text_reply("ok")])
    out, _ = run_messages_chat(mock, "2+2?", "/model claude-sonnet-5-5", "thanks")
    assert "It is 4" in out and "model: claude-sonnet-5-5" in out
    assert [c["model"] for c in mock.calls] == ["claude-haiku-5-5"] * 2 + ["claude-sonnet-5-5"]
    assert len(mock.calls[2]["messages"]) == 5  # question, tool call, result, answer, thanks


def test_messages_chat_survives_a_failed_turn_and_drops_it_from_the_context():
    mock = MockAnthropic([api_error(400, message="bad"), text_reply("fine")])
    out, _ = run_messages_chat(mock, "first", "second")
    assert any(o.startswith("error:") for o in out) and "fine" in out
    assert len(mock.calls[1]["messages"]) == 1  # the failed turn is not in the history


class FakeClient:
    """Stands in for ClaudeSDKClient: one process, several queries."""

    instances: ClassVar[list] = []

    def __init__(self, options):
        self.queries, self.connected = [], False
        FakeClient.instances.append(self)

    async def connect(self):
        self.connected = True

    async def disconnect(self):
        self.connected = False

    async def query(self, prompt):
        self.queries.append(prompt)

    async def receive_response(self):
        yield assistant(TextBlock("hmm"), ToolUseBlock("1", "Read", {"file_path": "a.py"}))
        yield result_message(f"reply to {self.queries[-1]}")


async def test_conversation_reuses_one_client_across_messages(monkeypatch, sdk_settings):
    monkeypatch.setattr(sessions, "ClaudeSDKClient", FakeClient)
    async with sessions.Conversation(AgentConfig(), sdk_settings) as chat:
        first = [e async for e in chat.stream("one")]
        second = await chat.ask("two")
        client = FakeClient.instances[-1]
        assert client.connected and client.queries == ["one", "two"]
    assert not client.connected
    assert [e.kind for e in first] == ["text", "tool_use", "result"] and second.text == "reply to two"
    assert chat.session_id == "s-1"


async def test_conversation_cost_is_per_turn(monkeypatch, sdk_settings):
    class RunningTotal(FakeClient):
        async def receive_response(self):
            yield result_message("ok", cost=0.01 * len(self.queries))  # the CLI reports the session total

    monkeypatch.setattr(sessions, "ClaudeSDKClient", RunningTotal)
    async with sessions.Conversation(AgentConfig(), sdk_settings) as chat:
        costs = [(await chat.ask(q)).cost_usd for q in ("one", "two", "three")]
    assert costs == pytest.approx([0.01] * 3)


def test_cli_needs_a_message_unless_chatting(capsys):
    with pytest.raises(SystemExit):
        main(["messages", "ask"])
    assert "needs a message" in capsys.readouterr().err


def test_long_chat_compacts_itself_and_ctrl_c_stops_only_the_turn(capsys):
    from claude_lab.messages_api.demo_tools import build_demo_tools

    def interrupt(_):
        raise KeyboardInterrupt

    client = MockAnthropic(["a", "b", "c", "the summary", interrupt, "d"])
    lines, out = iter(["1", "2", "3", "4", "5", "/exit"]), []
    messages_chat(
        client, ToolRegistry(build_demo_tools()), Progress(enabled=False), read=lambda _: next(lines), out=out.append,
        compact_at=1,
    )  # fmt: skip
    assert "compacted 6 messages to 6" in out and any("interrupted" in line for line in out)
    sent = client.calls[-2]["messages"]  # turn 5; the last call compacts again
    assert "the summary" in sent[0]["content"] and sent[-1]["content"] == "5"
    assert "4" not in [m["content"] for m in sent]
