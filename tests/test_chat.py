import asyncio
import io
import time
from typing import ClassVar

import pytest
from claude_agent_sdk import ForkSessionResult, SDKSessionInfo, SessionMessage, SystemMessage, TextBlock, ToolUseBlock
from claude_agent_sdk.types import ConversationResetMessage

from claude_lab.agent_sdk import sessions
from claude_lab.agent_sdk.options import AgentConfig
from claude_lab.agent_sdk.runner import AgentEvent, AgentResult
from claude_lab.approvals import Answer, Approvals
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
    commands: ClassVar[dict] = {"/compact": "make it shorter", "/server:tool (MCP)": ""}
    permission_mode = "default"
    session_id = "s-1"
    known_models: ClassVar[list] = []
    settings: ClassVar[dict] = {}
    effort, suggestion, version = None, "", "2.1"

    def __init__(self):
        self.background = {}
        self.prompts, self.models, self.modes, self.own_events = [], [], [], []

    async def between_turns(self, until):
        while self.own_events:
            yield self.own_events.pop(0)
        await until

    async def switch_mode(self, mode):
        if mode == "auto":
            raise AgentRunError("auto is not available")
        self.modes.append(mode)
        return mode

    async def switch_session(self, session_id, mode):
        self.session_id = session_id

    async def stream(self, prompt):
        self.prompts.append(prompt)
        yield AgentEvent("tool_use", tool="Grep", detail="x")
        yield AgentEvent("result", result=AgentResult(text=f"answer {len(self.prompts)}", cost_usd=0.01, num_turns=1))

    async def context(self):
        return {"model": self.models[-1] if self.models else "claude-sonnet-5-6[1m]", "percentage": 12.4}

    async def switch_model(self, model):
        self.models.append(model)


async def test_sdk_chat_takes_message_after_message_until_exit():
    chat, out = FakeConversation(), []
    read = inputs("first", "", "/help", "/model claude-sonnet-5-5", "second", "/exit", "never read")
    total = await sdk_chat(chat, Progress(enabled=False), read=read, out=out.append)
    assert chat.prompts == ["first", "second"] and chat.models == ["claude-sonnet-5-5"]
    assert "answer 1" in out and "answer 2" in out and total == pytest.approx(0.02)


async def test_a_chat_can_start_with_a_message():
    chat, out = FakeConversation(), []
    await sdk_chat(chat, Progress(enabled=False), first="fix it", read=inputs("then this"), out=out.append)
    assert chat.prompts == ["fix it", "then this"] and "\u276f fix it" in out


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


async def test_model_list_starts_on_the_model_in_use_before_the_first_message():
    seen = []
    await sdk_chat(
        FakeConversation(),
        Progress(enabled=False),
        read=inputs("/model"),
        out=[].append,
        pick=lambda *a: seen.append(a[2]),
    )
    assert seen == ["claude-sonnet-5-6"]


async def test_sdk_chat_picks_model_and_mode_from_a_list_and_takes_short_names():
    chat, out, status = FakeConversation(), [], ChatStatus("claude-haiku-5-5")
    picks = iter(["claude-sonnet-5-5", None, "acceptEdits"])
    read = inputs("/model", "/model", "/mode", "/model opus", "/mode auto", "/modle opus", "/etc/hosts is what?")
    await sdk_chat(chat, Progress(enabled=False), status=status, read=read, out=out.append, pick=lambda *a: next(picks))
    assert chat.models == ["claude-sonnet-5-5", "claude-opus-5-6"] and status.model == "claude-opus-5-6"
    assert "model: claude-sonnet-5-5 (not changed)" in out  # the second pick was cancelled
    assert chat.modes == ["acceptEdits"] and status.permission_mode == "acceptEdits"  # auto was refused
    assert "error: auto is not available" in out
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


async def test_sdk_chat_passes_the_commands_of_claude_code_on():
    chat, out = FakeConversation(), []
    await sdk_chat(
        chat, Progress(enabled=False), read=inputs("/compact now", "/server:tool x", "/nope"), out=out.append
    )
    assert chat.prompts == ["/compact now", "/server:tool x"] and any("unknown command /nope" in o for o in out)


async def test_shell_output_goes_with_the_next_message_but_not_before_a_command():
    chat, out = FakeConversation(), []
    read = inputs("!echo hi; echo bad >&2", "/compact", "what was that?", "next")
    await sdk_chat(chat, Progress(enabled=False), read=read, out=out.append)
    assert "hi\nbad" in out and chat.prompts[0] == "/compact" and chat.prompts[2] == "next"
    assert "<bash-stdout>hi\n</bash-stdout><bash-stderr>bad\n</bash-stderr>" in chat.prompts[1]


async def test_shift_tab_changes_the_mode_before_the_next_message():
    chat, status = FakeConversation(), ChatStatus("m")

    def read(prompt):
        if chat.prompts:
            raise EOFError
        status.next_mode()
        status.next_mode()
        return "go"

    await sdk_chat(chat, Progress(enabled=False), status=status, read=read, out=lambda s: None)
    assert chat.modes == ["plan"] and "plan mode" in status.line()


async def test_claude_can_speak_between_two_messages():
    chat, out, status = FakeConversation(), [], ChatStatus("m")
    chat.own_events = [
        AgentEvent("note", "background task completed"),
        AgentEvent("result", result=AgentResult(text="tests are green", num_turns=1, cost_usd=0.02)),
    ]
    await sdk_chat(chat, Progress(enabled=False), status=status, read=inputs(), out=out.append)
    assert "tests are green" in out and (status.turns, status.cost) == (1, 0.02)


async def test_an_interrupted_turn_is_neither_an_answer_nor_an_error():
    class Stopped(FakeConversation):
        async def stream(self, prompt):
            result = AgentResult(text="half", is_error=True, terminal_reason="aborted_streaming", num_turns=1)
            yield AgentEvent("result", result=result)

    out = []
    await sdk_chat(Stopped(), Progress(enabled=False), read=inputs("x"), out=out.append)
    assert not any("half" in o or o.startswith("error") for o in out)


async def test_the_done_line_comes_below_the_answer_and_the_status_bar_shows_the_context():
    printed, status = io.StringIO(), ChatStatus("m")
    await sdk_chat(
        FakeConversation(),
        Progress(printed, color=False),
        status=status,
        read=inputs("x"),
        out=lambda s: None,
        answer=lambda text: print(text, file=printed),
    )
    lines = printed.getvalue().splitlines()
    assert lines.index("answer 1") < next(i for i, line in enumerate(lines) if "done" in line)
    assert "context 12%" in status.line()


async def test_resume_shows_when_a_session_was_used_and_where_it_was_left(monkeypatch):
    def stored(role, content):
        return SessionMessage(type=role, uuid="u", session_id="old", message={"role": role, "content": content})

    monkeypatch.setattr(FakeConversation, "session_id", "other")
    transcript = [
        stored("user", "first question"),
        stored("assistant", [{"type": "text", "text": "first answer"}]),
        stored("user", "<bash-input>ls</bash-input>\n<bash-stdout>a</bash-stdout>\nwhat is a?"),
        stored("assistant", [{"type": "text", "text": "a file"}, {"type": "tool_use", "name": "Read"}]),
        stored("user", [{"type": "tool_result", "content": "x"}]),
    ]
    session = SDKSessionInfo("old", "my work", int((time.time() - 3 * 3600) * 1000))
    monkeypatch.setattr(sessions, "list_sessions", lambda **kw: [session])
    monkeypatch.setattr(
        sessions, "get_session_messages", lambda session_id, directory: transcript if session_id == "old" else []
    )
    out, rows = [], []

    def pick(title, options, current):
        rows.extend(label for _, label in options)
        return options[0][0]

    chat = FakeConversation()
    await sdk_chat(chat, Progress(enabled=False), read=inputs("/resume"), out=out.append, pick=pick)
    assert rows == ["3h ago   my work"] and chat.session_id == "old"
    shown = ["\u276f first question", "first answer", "\u276f what is a?", "a file"]
    assert out[-5:] == [*shown, "session: old"]


class FakeClient:
    """Stands in for ClaudeSDKClient: one process, several queries."""

    instances: ClassVar[list] = []

    def __init__(self, options):
        self.queries, self.connected, self.asked = [], False, asyncio.Queue()
        FakeClient.instances.append(self)

    async def connect(self):
        self.connected = True

    async def disconnect(self):
        self.connected = False

    async def get_server_info(self):
        return {"commands": [{"name": "compact", "description": "d"}], "current_permission_mode": "plan"}

    async def query(self, prompt):
        async for message in prompt:
            self.queries.append(message["message"]["content"])
            self.asked.put_nowait(message["uuid"])

    async def receive_messages(self):
        while uuid := await self.asked.get():
            for message in self.reply(uuid):
                yield message

    def reply(self, uuid):
        yield assistant(TextBlock("hmm"), ToolUseBlock("1", "Read", {"file_path": "a.py"}))
        yield result_message(f"reply to {self.queries[-1]}")


async def test_conversation_reuses_one_client_across_messages(monkeypatch, sdk_settings):
    monkeypatch.setattr(sessions, "ClaudeSDKClient", FakeClient)
    async with sessions.Conversation(AgentConfig(), sdk_settings) as chat:
        first = [e async for e in chat.stream("one")]
        second = await chat.ask("two")
        client = FakeClient.instances[-1]
        assert client.connected and client.queries == ["one", "two"]
        assert chat.permission_mode == "plan" and "/compact" in chat.commands
    assert not client.connected
    assert [e.kind for e in first] == ["text", "tool_use", "result"] and second.text == "reply to two"
    assert chat.session_id == "s-1"


async def test_conversation_cost_is_per_turn(monkeypatch, sdk_settings):
    class RunningTotal(FakeClient):
        def reply(self, uuid):
            yield result_message("ok", cost=0.01 * len(self.queries))  # the CLI reports the session total

    monkeypatch.setattr(sessions, "ClaudeSDKClient", RunningTotal)
    async with sessions.Conversation(AgentConfig(), sdk_settings) as chat:
        costs = [(await chat.ask(q)).cost_usd for q in ("one", "two", "three")]
    assert costs == pytest.approx([0.01] * 3)


async def test_a_turn_claude_started_itself_does_not_end_ours(monkeypatch, sdk_settings):
    class Busy(FakeClient):
        def reply(self, uuid):
            own = result_message("task done", cost=0.01)
            own.origin, own.user_message_uuids = {"kind": "task-notification"}, ["other"]
            yield own
            merged = result_message("the answer", cost=0.03)
            merged.origin, merged.user_message_uuids = {"kind": "task-notification"}, [uuid]
            yield merged

    monkeypatch.setattr(sessions, "ClaudeSDKClient", Busy)
    async with sessions.Conversation(AgentConfig(), sdk_settings) as chat:
        results = [e.result for e in [e async for e in chat.stream("q")] if e.result]
    assert [(r.text, round(r.cost_usd, 2)) for r in results] == [("task done", 0.01), ("the answer", 0.02)]


async def test_a_dead_process_fails_every_turn_and_does_not_hang(monkeypatch, sdk_settings):
    class Dead(FakeClient):
        async def receive_messages(self):
            return
            yield

    monkeypatch.setattr(sessions, "ClaudeSDKClient", Dead)
    async with sessions.Conversation(AgentConfig(), sdk_settings) as chat:
        for _ in range(2):
            assert (await asyncio.wait_for(chat.ask("q"), 5)).failed


async def test_messages_between_turns_arrive_and_clear_resets_the_cost(monkeypatch, sdk_settings):
    monkeypatch.setattr(sessions, "ClaudeSDKClient", FakeClient)
    async with sessions.Conversation(AgentConfig(), sdk_settings) as chat:
        await chat.ask("one")  # the session total is now 0.01
        for message in (ConversationResetMessage("n", "u", "s-1"), result_message("by itself", cost=0.005)):
            chat._inbox.put_nowait(message)
        typing, seen = asyncio.get_running_loop().create_future(), []
        async for event in chat.between_turns(typing):
            seen.append(event)
            if event.result:
                typing.set_result("line")
    assert seen[-1].result.text == "by itself" and seen[-1].result.cost_usd == pytest.approx(0.005)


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


def test_messages_chat_attaches_the_files_named_with_at(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "my notes.txt").write_text("hello")
    client = MockAnthropic([text_reply("ok")])
    read, registry = inputs('read @"my notes.txt" @missing'), ToolRegistry(build_demo_tools())
    messages_chat(client, registry, Progress(enabled=False), read=read, out=[].append)
    content = client.calls[0]["messages"][0]["content"]
    assert [block["type"] for block in content] == ["document", "text"]
    assert content[0]["source"]["data"] == "hello"


async def test_long_shell_output_is_cut_on_screen_but_not_for_the_model():
    chat, out = FakeConversation(), []
    await sdk_chat(chat, Progress(enabled=False), read=inputs("!seq 50", "sum?"), out=out.append)
    assert "1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n… +40 lines" in out and "\n50\n" in chat.prompts[0]


def system(subtype, **data):
    return SystemMessage(subtype=subtype, data=data)


async def test_a_message_sent_during_a_turn_is_waited_for(monkeypatch, sdk_settings):
    class Slow(FakeClient):
        """Answers the first message alone; what came in meanwhile gets a turn of its own."""

        def reply(self, uuid):
            done = result_message(f"reply {len(self.queries)}")
            done.user_message_uuids = [uuid]
            yield done

    monkeypatch.setattr(sessions, "ClaudeSDKClient", Slow)
    async with sessions.Conversation(AgentConfig(), sdk_settings) as chat:
        turn = chat.stream("one")
        sending = asyncio.ensure_future(anext(turn))
        await asyncio.sleep(0)
        await chat.steer("two")
        results = [(await sending).result.text] + [e.result.text async for e in turn]
        assert len(results) == 2 and (await chat.ask("three")).text == "reply 3"

        monkeypatch.setattr(sessions, "NEXT_TURN_SECONDS", 0.01)
        turn = chat.stream("four")
        await anext(turn)
        chat._waiting.add("lost")  # a message that Claude Code drops must not hang the chat
        assert [e async for e in turn] == []


async def test_only_background_tasks_and_hooks_are_reported(monkeypatch, sdk_settings):
    class Noisy(FakeClient):
        def reply(self, uuid):
            yield system("task_notification", task_id="fg", status="completed", summary="a long command")
            yield system("informational", content="Stop says: run the tests")
            yield system("background_tasks_changed", tasks=[{"task_id": "bg", "description": "dev server"}])
            yield system("task_notification", task_id="bg", status="failed", summary="dev server")
            yield result_message("ok")

    monkeypatch.setattr(sessions, "ClaudeSDKClient", Noisy)
    async with sessions.Conversation(AgentConfig(), sdk_settings) as chat:
        notes = [e.text async for e in chat.stream("q") if e.kind == "note"]
        assert notes == ["Stop says: run the tests", "background task failed: dev server"]
        assert chat.background == {"bg": "dev server"}


async def test_effort_and_folders_change_without_a_new_process(monkeypatch, sdk_settings, tmp_path):
    sent = []

    class Controlled(FakeClient):
        @property
        def _query(self):
            return self

        async def _send_control_request(self, request):
            sent.append(request)
            if request["subtype"] == "side_question":
                raise Exception("token=" + "abcdefgh" * 2 + " refused")

    monkeypatch.setattr(sessions, "ClaudeSDKClient", Controlled)
    async with sessions.Conversation(AgentConfig(), sdk_settings) as chat:
        processes = len(FakeClient.instances)
        await chat.switch_effort("high")
        await chat.add_folder(tmp_path / "a")
        await chat.add_folder(tmp_path / "b")
        with pytest.raises(AgentRunError, match="refused") as error:
            await chat.aside("why?")
        assert len(FakeClient.instances) == processes and "abcdefgh" not in str(error.value)
    sent = [r for r in sent if r["subtype"] != "get_settings"]
    assert sent[0]["settings"] == {"effortLevel": "high"}
    assert sent[2]["settings"]["permissions"]["additionalDirectories"] == [str(tmp_path / "a"), str(tmp_path / "b")]


class Rewinding(FakeConversation):
    files: ClassVar[list] = ["/p/a.py"]

    def __init__(self):
        super().__init__()
        self.undone = []

    async def files_since(self, message_id):
        return self.files

    async def rewind_files(self, message_id):
        self.undone.append(("files", message_id))

    async def rewind(self, message_id):
        self.undone.append(("conversation", message_id))


@pytest.mark.parametrize(
    "what,undone", [("both", ["files", "conversation"]), ("files", ["files"]), ("conversation", ["conversation"])]
)
async def test_rewind_takes_back_a_message_and_the_files(monkeypatch, what, undone):
    past = [sessions.Exchange("one", "1", "id-1"), sessions.Exchange("two", "2", "id-2")]
    monkeypatch.setattr(sessions, "exchanges", lambda session_id: past)
    chat, out, returned, picks = Rewinding(), [], [], iter([1, what])
    await sdk_chat(
        chat, Progress(enabled=False), read=inputs("/rewind"), out=out.append, pick=lambda *_: next(picks),
        give_back=returned.append,
    )  # fmt: skip
    assert chat.undone == [(kind, "id-2") for kind in undone]
    assert returned == (["two"] if "conversation" in undone else []) and "back to before: two" in out[-1]


async def test_going_back_is_kept_when_another_program_gets_the_session(monkeypatch, sdk_settings, tmp_path):
    answers = {"rewound": True, "precedingAssistantUuid": "a-1"}

    class Controlled(FakeClient):
        async def get_context_usage(self):
            return {"model": "m", "percentage": 1}

        @property
        def _query(self):
            return self

        async def _send_control_request(self, request):
            return answers

    monkeypatch.setattr(sessions, "ClaudeSDKClient", Controlled)
    monkeypatch.setattr(sessions, "get_session_info", lambda session_id, folder: session_id)
    copies = []

    def copy(session_id, folder, up_to_message_id):
        copies.append((session_id, up_to_message_id))
        return ForkSessionResult("shorter")

    monkeypatch.setattr(sessions, "fork_session", copy)
    given = []

    def use(config):
        given.append(config.resume)
        return config.resume, tmp_path

    async with sessions.Conversation(AgentConfig(), sdk_settings) as chat:
        await chat.ask("one")
        await chat.rewind("u-2")
        await chat.hand_over("default", use)  # Claude Code has not stored the shorter conversation yet
        assert given == ["shorter"] and copies == [("s-1", "a-1")]
        await chat.ask("two")
        await chat.hand_over("default", use)
        assert len(copies) == 1
        answers["rewound"], answers["error"] = False, "stale target"
        with pytest.raises(AgentRunError, match="stale target"):
            await chat.rewind("u-9")


async def test_moving_to_the_background_waits_until_the_command_can_be_moved(monkeypatch, sdk_settings):
    asked = []

    class Controlled(FakeClient):
        @property
        def _query(self):
            return self

        async def _send_control_request(self, request):
            if request["subtype"] == "background_tasks":
                asked.append(request["subtype"])
            if len(asked) == 3:
                chat.background["b1"] = "a long command"

    monkeypatch.setattr(sessions, "ClaudeSDKClient", Controlled)
    monkeypatch.setattr(sessions, "BACKGROUND_RETRY_SECONDS", 0)
    async with sessions.Conversation(AgentConfig(), sdk_settings) as chat:
        chat._waiting.add("running turn")
        await chat.to_background()
        assert asked == ["background_tasks"] * 3
        with pytest.raises(AgentRunError, match="nothing is running"):
            await chat.to_background()


@pytest.mark.parametrize(
    "settings,modes",
    [
        ({}, ["auto"]),
        ({"permissions": {"defaultMode": "default"}}, []),
        ({"disableAutoMode": "disable"}, []),
        ({"permissions": {"disableAutoMode": "disable"}}, []),
    ],
)
async def test_a_terminal_chat_starts_in_auto_mode_unless_a_setting_says_otherwise(
    monkeypatch, sdk_settings, settings, modes
):
    asked = []

    class Controlled(FakeClient):
        @property
        def _query(self):
            return self

        async def _send_control_request(self, request):
            return {"effective": settings, "applied": {"effort": "xhigh"}}

        async def set_permission_mode(self, mode):
            asked.append(mode)

    monkeypatch.setattr(sessions, "ClaudeSDKClient", Controlled)
    async with sessions.Conversation(AgentConfig(), sdk_settings) as chat:
        await chat.start_like_terminal()
        assert asked == modes and chat.effort == "xhigh"
        assert chat.permission_mode == ("auto" if modes else "plan")


async def test_a_suggestion_is_caught_before_the_sdk_drops_it(monkeypatch, sdk_settings):
    class Raw:
        async def receive_messages(self):
            yield {"type": "prompt_suggestion", "suggestion": "run the tests"}

    class Suggesting(FakeClient):
        def __init__(self, options):
            super().__init__(options)
            self._query = Raw()

        async def receive_messages(self):
            async for _ in self._query.receive_messages():
                pass
            async for message in super().receive_messages():
                yield message

    monkeypatch.setattr(sessions, "ClaudeSDKClient", Suggesting)
    async with sessions.Conversation(AgentConfig(), sdk_settings) as chat:
        await asyncio.sleep(0.01)
        assert chat.suggestion == "run the tests"
        await chat.ask("something else")
        assert chat.suggestion == ""


async def test_a_continued_session_does_not_count_its_old_cost_again(monkeypatch, sdk_settings):
    class Continued(FakeClient):
        """Claude Code reports the total of the session, with what earlier processes spent on it."""

        @property
        def _query(self):
            return self

        async def _send_control_request(self, request):
            return {"session": {"total_cost_usd": 2.0}} if request["subtype"] == "get_usage" else {}

        def reply(self, uuid):
            yield result_message("ok", cost=2.0 + 0.1 * len(self.queries))

    monkeypatch.setattr(sessions, "ClaudeSDKClient", Continued)
    config = AgentConfig(resume="s-1", max_budget_usd=0.5)
    async with sessions.Conversation(config, sdk_settings) as chat:
        assert [round((await chat.ask(q)).cost_usd, 2) for q in ("one", "two")] == [0.1, 0.1]
        await chat.switch_session("s-2", "default")
        assert chat._config.max_budget_usd == pytest.approx(0.3)  # what this chat spent, not the session before it
