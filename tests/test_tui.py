"""The full-screen chat, driven with keys and clicks. The chat loops behind it are the real ones."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest
from claude_agent_sdk.types import ToolPermissionContext

from claude_lab import cli, tui
from claude_lab.agent_sdk import sessions
from claude_lab.agent_sdk.claude_code import PermissionPrompt
from claude_lab.agent_sdk.options import AgentConfig
from claude_lab.agent_sdk.runner import AgentEvent, AgentResult
from claude_lab.approvals import Approvals
from claude_lab.chat import messages_chat, sdk_chat
from claude_lab.cli import main
from claude_lab.errors import AgentRunError
from claude_lab.messages_api.demo_tools import build_demo_tools
from claude_lab.messages_api.mock import MockAnthropic, text_reply, tool_calls
from claude_lab.messages_api.tools import ToolRegistry
from claude_lab.ui import ChatStatus
from tests.test_chat import FakeClient, FakeConversation


@pytest.fixture(autouse=True)
def quick(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(tui, "ANSWER_DELAY", 0)


class Talking(FakeConversation):
    """Answers in pieces. "wait" goes on until it is stopped, "edit" asks for permission first."""

    commands: ClassVar[dict] = {"/compact": "make it shorter", "/clear": "start again"}
    session_id = None

    def __init__(self):
        super().__init__()
        self.stopped, self.decisions, self.efforts, self.ask = asyncio.Event(), [], [], None
        self.steered = []

    async def interrupt(self):
        self.stopped.set()

    async def switch_effort(self, effort):
        self.efforts.append(effort)

    async def steer(self, text):
        self.steered.append(text)

    async def aside(self, question):
        return f"aside: {question}"

    async def stream(self, prompt):
        self.prompts.append(prompt)
        self.stopped.clear()
        if prompt == "edit":
            args = {"file_path": "a.py", "old_string": "old", "new_string": "new"}
            yield AgentEvent("tool_use", tool="Edit", detail="a.py", args=args, tool_id="e")
            self.decisions.append(await self.ask.decide("Edit", args, ToolPermissionContext()))
        if prompt == "wait":
            yield AgentEvent("delta", "half an ans")
            await self.stopped.wait()
            yield AgentEvent("result", result=AgentResult(terminal_reason="aborted_streaming", num_turns=1))
            return
        yield AgentEvent("tool_use", tool="Bash", detail="ls", args={"command": "ls"}, tool_id="1")
        yield AgentEvent("tool_use", tool="Read", detail="gone.py", args={"file_path": "gone.py"}, tool_id="2")
        yield AgentEvent("tool_result", detail="no such file", output="no such file", is_error=True, tool_id="2")
        yield AgentEvent("tool_result", detail="a.py (+1 lines)", output="a.py\nb.py", tool_id="1")
        answer = f"answer to **{prompt}**"
        for piece in (answer[:6], answer[6:]):
            yield AgentEvent("delta", piece)
        yield AgentEvent("text", answer)
        usage = {"input_tokens": 4000, "cache_read_input_tokens": 64000, "output_tokens": 212}
        yield AgentEvent(
            "result", result=AgentResult(text=answer, num_turns=1, duration_ms=3200, cost_usd=0.01, usage=usage)
        )


@asynccontextmanager
async def opened(conversation, status=None):
    async def chat(app):
        conversation.ask = PermissionPrompt(app.pick, app.write, app.show, app.progress.paused)
        await sdk_chat(
            conversation, app.progress, status=status or ChatStatus("claude-opus-5-6"), out=app.out,
            answer=app.answer, pick=app.choose, reader=app.reader, run=app.run_lab,
        )  # fmt: skip

    app = tui.ChatApp(chat, sessions=True)
    async with app.run_test(size=(100, 40)) as pilot:
        await until(lambda: app.composer.completer)
        yield app, pilot


async def until(condition, seconds=5.0):
    async with asyncio.timeout(seconds):
        while not condition():
            await asyncio.sleep(0.01)


async def say(pilot, text):
    pilot.app.composer.set_text(text)
    await pilot.pause()  # the menu follows the text
    await pilot.press("enter")


def shown(app, selector):
    return [str(w.content) for w in app.query(selector)]


async def test_a_turn_shows_its_steps_one_answer_and_the_tokens():
    chat = Talking()
    async with opened(chat) as (app, pilot):
        await say(pilot, "hello")
        await until(lambda: app.query(tui.Footnote) and app.query("Reply MarkdownBlock"))
        assert [r.text for r in app.query(tui.Reply)] == ["answer to **hello**"]  # not once more from the result
        assert "68k in (94% cached) · 212 out · 3.2s · $0.0100" in shown(app, "Footnote")[0]
        assert shown(app, ".user") == ["hello"] and shown(app, "#title") == ["hello"]
        bash, read = app.query(tui.Step)
        assert not bash.has_class("open") and read.has_class("open")  # a failure shows itself
        await pilot.click(bash.query_one(".head"))
        assert bash.has_class("open") and "a.py\nb.py" in str(bash.query_one(".body").content)
        await pilot.press("ctrl+d")
        await until(lambda: not app.is_running)


async def test_a_message_typed_while_claude_works_reaches_the_running_turn():
    chat = Talking()
    async with opened(chat) as (app, pilot):
        await say(pilot, "wait")
        await until(lambda: chat.prompts == ["wait"])
        await say(pilot, "also this")
        await until(lambda: chat.steered == ["also this"])
        await say(pilot, "/btw which file?")
        await until(lambda: "btw, which file?\naside: which file?" in shown(app, ".notice"))
        assert shown(app, ".user") == ["wait", "also this"] and not app._queued and chat.prompts == ["wait"]
        await pilot.press("escape")
        await until(lambda: not app._busy)


async def test_commands_typed_while_claude_works_wait_their_turn_and_esc_gives_them_back():
    chat = Talking()
    async with opened(chat) as (app, pilot):
        await say(pilot, "wait")
        await until(lambda: chat.prompts == ["wait"])
        await say(pilot, "/compact")
        await say(pilot, "next")  # stays behind the command
        assert chat.prompts == ["wait"] and "queued: next" in shown(app, "#queued")[0] and not chat.steered
        await pilot.press("escape")
        await until(lambda: not app._busy)
        assert chat.prompts == ["wait"] and app.composer.text == "/compact\nnext"
        assert any("Stopped" in text for text in shown(app, ".notice"))
        app.composer.set_text("next")
        await pilot.press("enter")
        await until(lambda: chat.prompts == ["wait", "next"])


async def test_permission_is_answered_by_key_and_not_by_an_enter_meant_for_the_message():
    chat = Talking()
    async with opened(chat) as (app, pilot):
        await say(pilot, "edit")
        await until(lambda: app.focused in app.query("Question OptionList"))
        assert "+ new" in shown(app, ".call")[0]
        await pilot.press("1")
        await until(lambda: chat.decisions)
        assert chat.decisions[0].behavior == "allow" and any("Allow Edit? → Yes" in t for t in shown(app, ".notice"))
        await until(lambda: not app._busy)

        app.submit("edit")
        await pilot.press("a", "b")  # typing when the question comes up
        await until(lambda: app.query(tui.Question))
        await pilot.press("enter")
        await pilot.pause()
        assert len(chat.decisions) == 1 and chat.steered == ["ab"]
        await pilot.press("tab")
        await pilot.press("escape")
        await until(lambda: len(chat.decisions) == 2)
        assert chat.decisions[1].behavior == "deny" and chat.decisions[1].interrupt


async def test_a_new_question_takes_no_answer_for_a_moment(monkeypatch):
    monkeypatch.setattr(tui, "ANSWER_DELAY", 60)
    chat = Talking()
    async with opened(chat) as (app, pilot):
        await say(pilot, "edit")
        await until(lambda: app.focused in app.query("Question OptionList"))
        await pilot.press("enter", "1")
        assert not chat.decisions


async def test_leaving_does_not_hang_on_an_open_question_or_a_running_turn():
    for prompt in ("edit", "wait"):
        chat = Talking()
        async with opened(chat) as (app, pilot):
            await say(pilot, prompt)
            await until(lambda chat=chat: chat.prompts)
            await pilot.pause()
            await pilot.press("ctrl+q")
            await until(lambda app=app: not app.is_running)
        assert app.error is None


async def test_the_status_timer_may_still_fire_while_the_app_closes():
    async with opened(Talking()) as (app, pilot):
        await pilot.pause()
    app._draw_status()  # the widgets are gone


async def test_the_menu_completes_commands_and_files(tmp_path):
    (tmp_path / "notes.md").touch()
    chat = Talking()
    async with opened(chat) as (app, pilot):
        await say(pilot, "/comp")
        await until(lambda: chat.prompts == ["/compact"])
        await say(pilot, "/workf")  # needs a goal, so it is not sent yet
        assert app.composer.text == "/workflow " and chat.prompts == ["/compact"]
        app.composer.clear()
        await say(pilot, "read @no")
        assert app.composer.text == "read @notes.md"
        await pilot.press("shift+enter", "x", "enter")
        await until(lambda: len(chat.prompts) == 2)
        assert chat.prompts[1] == "read @notes.md\nx"
        await pilot.press("up", "up", "up")  # through the two lines of the last message first
        assert app.composer.text == "/compact"


async def test_the_chips_change_mode_model_and_effort():
    chat, status = Talking(), ChatStatus("claude-opus-5-6")
    async with opened(chat, status) as (app, pilot):
        await until(lambda: shown(app, "#model") == ["sonnet-5-6[1m]"])  # its new width moves the chips after it
        await pilot.pause()
        await pilot.click("#effort")
        await until(lambda: app.focused in app.query("Question OptionList"))
        await pilot.press("4")
        await until(lambda: chat.efforts == ["high"])
        await until(lambda: shown(app, "#effort") == ["high effort"])
        await pilot.press("shift+tab")
        assert shown(app, "#mode") == ["acceptEdits mode"]
        await say(pilot, "hello")
        await until(lambda: chat.modes == ["acceptEdits"])


async def test_an_open_list_of_settings_never_holds_up_the_chat():
    chat = Talking()
    async with opened(chat) as (app, pilot):

        def titles():
            return [str(q.query_one(".title").content).split()[0] for q in app.query(tui.Question)]

        async def click(chip, wanted):
            await pilot.click(chip)
            await until(lambda: titles() == wanted)

        await click("#mode", ["Mode"])
        await click("#effort", ["Effort"])  # another chip replaces the list
        await click("#effort", [])  # the same one closes it
        await click("#mode", ["Mode"])
        app.composer.focus()
        await pilot.press("escape")  # also from the message box
        await until(lambda: not titles())
        await click("#mode", ["Mode"])
        await pilot.click("Chip")  # "+ New"
        await until(lambda: chat.prompts == ["/clear"] and not titles())
        await until(lambda: "new chat started" in shown(app, ".notice"))


async def test_new_chat_empties_the_screen():
    chat = Talking()
    async with opened(chat) as (app, pilot):
        await say(pilot, "hello")
        await until(lambda: app.query(tui.Footnote))
        await pilot.click("Chip")
        await until(lambda: chat.prompts == ["hello", "/clear"])
        await until(lambda: "hello" not in shown(app, ".user") and shown(app, "#title") == ["New chat"])


async def test_an_error_that_ends_the_chat_reaches_the_caller():
    async def chat(app):
        raise AgentRunError("no login")

    app = tui.ChatApp(chat)
    async with app.run_test():
        await until(lambda: app.error)
    assert str(app.error) == "no login"


async def test_the_messages_api_chat_runs_on_the_same_screen():
    save = tool_calls(("save_note", {"title": "t", "body": "b"}))
    mock, approvals = MockAnthropic([save, text_reply("saved it")]), Approvals()

    async def chat(app):
        approvals.ask = app.approve
        await asyncio.to_thread(
            messages_chat, mock, ToolRegistry(build_demo_tools()), app.progress, out=app.out, answer=app.answer,
            pick=app.pick, reader=app.reader, run=app.run_lab,
            status=ChatStatus("claude-haiku-5-5", approvals=approvals),
        )  # fmt: skip

    app = tui.ChatApp(chat)
    async with app.run_test(size=(100, 40)) as pilot:
        await until(lambda: app.composer.completer)
        await say(pilot, "save")
        await until(lambda: app.focused in app.query("Question OptionList"))
        await pilot.press("enter")
        await until(lambda: app.query(tui.Footnote))
        assert [r.text for r in app.query(tui.Reply)] == ["saved it"]
        assert mock.calls[1]["messages"][-1]["content"][0]["is_error"] is False
        await pilot.press("ctrl+d")
        await until(lambda: not app.is_running)


def test_the_full_screen_is_for_terminals_and_can_be_turned_off(monkeypatch):
    opened, plain = [], []
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setattr(tui, "run_chat", lambda chat: opened.append(chat))
    monkeypatch.setattr("claude_lab.chat.messages_chat", lambda *a, **kw: plain.append(a))
    main(["messages", "chat"])  # piped
    monkeypatch.setattr(cli, "is_tty", lambda: True)
    main(["messages", "chat", "--plain"])
    assert (len(opened), len(plain)) == (0, 2)
    main(["messages", "chat"])
    assert (len(opened), len(plain)) == (1, 2)


async def test_another_screen_gets_the_session_and_the_chat_goes_on_where_it_was_left(
    monkeypatch, sdk_settings, tmp_path
):
    built = []

    class Client(FakeClient):
        def __init__(self, options):
            super().__init__(options)
            built.append(options)

        async def set_model(self, model):
            pass

    monkeypatch.setattr(sessions, "ClaudeSDKClient", Client)
    monkeypatch.setattr(sessions, "get_session_info", lambda session_id, folder: session_id)
    given = []

    def use(config):
        assert not FakeClient.instances[-1].connected  # two programs on one session would lose each other's work
        given.append(config)
        return "s-2", tmp_path / "moved"

    (tmp_path / "moved").mkdir()
    async with sessions.Conversation(AgentConfig(max_budget_usd=0.5), sdk_settings) as chat:
        await chat.ask("one")  # costs 0.01
        await chat.switch_model("claude-opus-5-6")
        await chat.hand_over("plan", use)
        assert chat.session_id == "s-2" and tmp_path.cwd() == tmp_path / "moved"
        assert (await chat.ask("two")).text == "reply to two"
    assert (given[0].resume, given[0].model, given[0].permission_mode) == ("s-1", "claude-opus-5-6", "plan")
    new = built[-1]
    assert (new.resume, new.model, new.permission_mode) == ("s-2", "claude-opus-5-6", "plan")
    assert new.max_budget_usd == pytest.approx(0.49)


async def test_keys_search_put_aside_and_go_back():
    chat = Talking()
    async with opened(chat) as (app, pilot):
        for text in ("fix the tests", "read the docs", "fix the build"):
            app.composer.remember(text)
        app.composer.set_text("fix")
        await pilot.press("ctrl+r")
        assert app.composer.text == "fix the build"
        await pilot.press("ctrl+r")
        assert app.composer.text == "fix the tests"
        await pilot.press("ctrl+s")
        assert app.composer.text == ""
        await pilot.press("ctrl+s")
        assert app.composer.text == "fix the tests"
        await pilot.press("escape", "escape")  # empties the box
        assert app.composer.text == ""
        await pilot.press("a", "backslash", "enter", "b")
        assert app.composer.text == "a\nb"
        app.composer.clear()
        sent = []
        app.submit = sent.append
        await asyncio.sleep(tui.ESC_TWICE)
        await pilot.press("escape", "escape")
        assert sent == ["/rewind"]


async def test_a_pasted_picture_is_attached_as_a_file(monkeypatch):
    png = b"\x89PNG..."
    monkeypatch.setattr(tui.shutil, "which", lambda name: name == "wl-paste")
    monkeypatch.setattr(tui.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=png))
    async with opened(Talking()) as (app, pilot):
        app.composer.set_text("what is")
        await pilot.press("ctrl+v")
        before, _, path = app.composer.text.partition(" @")  # not "is@/tmp": that is no file for Claude Code
        assert before == "what is" and Path(path.strip()).read_bytes() == png


async def test_copy_takes_the_last_answer_or_an_earlier_one(monkeypatch):
    copied = []
    monkeypatch.setattr(tui.ChatApp, "copy_to_clipboard", lambda self, text: copied.append(text))
    async with opened(Talking()) as (app, pilot):
        for n, text in enumerate(("one", "two"), 1):
            await say(pilot, text)
            await until(lambda n=n: len(app.query(tui.Footnote)) == n and not app._busy)
        app.submit("/copy")
        app.submit("/copy 2")
        app.submit("/copy 9")
        assert copied == ["answer to **two**", "answer to **one**"]


async def test_the_file_picker_takes_several_files_from_outside_the_folder(tmp_path, monkeypatch):
    project, other = tmp_path / "project", tmp_path / "other"
    project.mkdir()
    other.mkdir()
    for path in (project / "notes.md", other / "a.txt", other / "b c.txt"):
        path.touch()
    monkeypatch.chdir(project)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    chat = Talking()
    async with opened(chat) as (app, pilot):
        app.submit("/attach")
        await until(lambda: app.focused in app.query("FilePicker Input"))
        await pilot.press(*"../other/")
        await until(lambda: app.query_one(tui.FilePicker).folder == other)
        await pilot.press("tab", "enter")  # marks a.txt, then takes the marked ones
        await until(lambda: not app.query(tui.FilePicker))
        assert app.composer.text == f"@{other}/a.txt "
        app.composer.clear()

        app.submit("/attach")
        await until(lambda: app.focused in app.query("FilePicker Input"))
        await pilot.press("enter")  # the first file of this folder
        await until(lambda: not app.query(tui.FilePicker))
        assert app.composer.text == "@notes.md " and not chat.prompts


async def test_a_long_chat_keeps_only_the_newest_messages_on_the_screen(monkeypatch):
    monkeypatch.setattr(tui, "SHOWN_ITEMS", 3)
    async with opened(Talking()) as (app, pilot):
        for n in range(5):
            app.notice(str(n))
        await pilot.pause()
        assert shown(app, ".notice") == ["2", "3", "4"] and app.query_one("#older").display


async def test_mode_and_model_change_while_claude_works_without_being_echoed():
    chat = Talking()
    async with opened(chat) as (app, pilot):
        await say(pilot, "wait")
        await until(lambda: chat.prompts)
        await pilot.press("shift+tab")
        app.submit("/model claude-sonnet-5-5")
        await until(lambda: chat.modes and chat.models)
        assert not app._queued and not chat.stopped.is_set()
        assert [str(w.content) for w in app.query(".user")] == ["wait"]
        await pilot.press("escape")


async def test_the_screen_follows_the_settings_of_claude_code(tmp_path, monkeypatch):
    chat = Talking()
    chat.settings = {
        "theme": "light-daltonized",
        "editorMode": "vim",
        "statusLine": {"type": "command", "command": "printf 'my \\033[32mline\\033[0m'"},
    }
    config = tmp_path / "claude-config"
    config.mkdir(exist_ok=True)
    (config / "keybindings.json").write_text(
        '{"bindings": [{"context": "Chat", "bindings": {"ctrl+e": "chat:stash", "ctrl+s": null}}]}'
    )
    async with opened(chat) as (app, pilot):
        await until(lambda: shown(app, "#statusline") == ["my line"])
        assert app.look["back"] == tui.LIGHT["back"] and app.look["good"] == tui.COLORBLIND["good"]
        assert str(app.screen.styles.background.hex).lower() == tui.LIGHT["back"]
        await pilot.press(*"one two", "escape", "b", "d", "w")
        assert app.composer.text == "one " and "-- NORMAL --" in shown(app, "#meter")[0]
        await pilot.press("u", "v", "0")
        assert app.composer.selected_text == "one t"
        await pilot.press("escape", "ctrl+s")
        assert app.composer.text == "one two"  # the user took this key away
        await pilot.press("ctrl+e")
        assert app.composer.text == ""
        await pilot.press("k")
        chat.settings = {}  # changed on another screen
        await until(lambda: not app.composer.vim and not app.query_one("#statusline").display)
        assert app.look == tui.DARK


async def test_a_suggestion_waits_in_the_empty_box():
    chat = Talking()
    async with opened(chat) as (app, pilot):
        await pilot.press("tab")
        chat.suggestion = "write the README"
        await until(lambda: "write the README" in str(app.composer.placeholder))
        app.composer.focus()
        await pilot.press("tab")
        assert app.composer.text == "write the README" and not chat.prompts
        await pilot.press("enter")
        await until(lambda: chat.prompts == ["write the README"])


async def test_keys_change_the_effort_step_by_step():
    chat, status = Talking(), ChatStatus("claude-opus-5-6", effort="high")
    async with opened(chat, status) as (_, pilot):
        await pilot.press("shift+up")
        await until(lambda: chat.efforts == ["xhigh"])
        await pilot.press("ctrl+x", "minus")
        await until(lambda: chat.efforts == ["xhigh", "high"])
