"""Sessions: continue, resume, fork and rewind a conversation."""

import asyncio
import contextlib
import os
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, replace
from pathlib import Path
from types import TracebackType
from typing import Any
from uuid import uuid4

from claude_agent_sdk import (
    ClaudeSDKClient,
    ResultMessage,
    SystemMessage,
    fork_session,
    get_session_info,
    get_session_messages,
    list_sessions,
)
from claude_agent_sdk.types import ConversationResetMessage

from claude_lab.agent_sdk.options import AgentConfig, build_options
from claude_lab.agent_sdk.runner import AgentEvent, AgentResult, MessageTranslator, sdk_errors
from claude_lab.common.safety import redact
from claude_lab.config import Settings
from claude_lab.errors import AgentRunError


@dataclass
class _End:
    """The Claude Code process ended; nothing more will come."""

    error: Exception | None


async def _message(prompt: str, uuid: str) -> AsyncIterator[dict[str, Any]]:
    """With an id of our own, the result can be matched to this message."""
    yield {
        "type": "user",
        "message": {"role": "user", "content": prompt},
        "parent_tool_use_id": None,
        "uuid": uuid,
    }


NEXT_TURN_SECONDS = 15.0  # Claude Code starts on a waiting message at once; after this it will not come


BACKGROUND_RETRY_SECONDS = 1.0


class Conversation:
    """A multi-turn conversation that keeps context between asks (one Claude Code process).

    async with Conversation(config) as chat:
        await chat.ask("Read the README")
        await chat.ask("Now summarize it")      # remembers the first turn
        await chat.switch_model("claude-sonnet-5-6")
    """

    def __init__(self, config: AgentConfig, settings: Settings | None = None):
        self._config, self._settings = config, settings
        self.commands: dict[str, str] = {}  # the slash commands of Claude Code: name -> description
        self.session_id = None if config.fork_session else config.resume
        self._model: str | None = None  # the one chosen in this session
        self._waiting: set[str] = set()  # ids of our messages that have no answer yet
        self.suggestion = ""  # what the user could say next, by Claude Code
        self._cut: tuple[str | None] | None = None  # went back to after this message; only the next turn stores that

    async def __aenter__(self) -> "Conversation":
        await self._open()
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self._close()

    async def _open(self) -> None:
        self._client = ClaudeSDKClient(build_options(self._config, self._settings))
        self._inbox: asyncio.Queue[Any] = asyncio.Queue()
        self._cost_so_far = 0.0
        with sdk_errors():
            await self._client.connect()
            info = await self._client.get_server_info() or {}
        self.commands = {f"/{c['name']}": c.get("description", "") for c in info.get("commands", [])}
        self.known_models: list[dict[str, Any]] = info.get("models", [])  # those this account can use
        self.background: dict[str, str] = {}  # running background tasks: id -> description
        self.permission_mode: str = info.get("current_permission_mode") or "default"
        self.version = str(info.get("claude_code_version") or "")
        self.settings: dict[str, Any] = {}
        self.effort: str | None = None  # the one in use
        await self.read_settings()
        if self._config.resume:  # its total goes on from that of the earlier processes
            with contextlib.suppress(AgentRunError):
                session = (await self._control(subtype="get_usage")).get("session") or {}
                self._cost_so_far = session.get("total_cost_usd") or 0.0
        self._cost_before = self._cost_so_far
        self._catch_suggestions()
        self._pump = asyncio.create_task(self._receive())

    async def _close(self) -> None:
        self._pump.cancel()
        await self._client.disconnect()

    async def _reopen(self, **changes: Any) -> None:
        """Go on in a new process, with what was chosen so far and the rest of the budget: it counts from zero."""
        cap = self._config.max_budget_usd
        if cap is not None:
            changes["max_budget_usd"] = max(cap - (self._cost_so_far - self._cost_before), 0.0001)
        await self._close()
        self._config = replace(self._config, fork_session=False, continue_last=False, **changes)
        await self._open()
        self.session_id, self._cut = self._config.resume, None

    async def read_settings(self) -> None:
        """The settings of Claude Code that are in force, from all its files."""
        with contextlib.suppress(AgentRunError):
            found = await self._control(subtype="get_settings")
            self.settings = found.get("effective") or {}
            self.effort = (found.get("applied") or {}).get("effort")

    async def start_like_terminal(self) -> None:
        """In a terminal, Claude Code starts in auto mode if no setting says otherwise. Over the SDK it never does."""
        permissions = self.settings.get("permissions") or {}
        off = "disable" in (self.settings.get("disableAutoMode"), permissions.get("disableAutoMode"))
        if not off and not permissions.get("defaultMode"):
            with contextlib.suppress(AgentRunError):  # not every model and account has it
                self.permission_mode = await self.switch_mode("auto")

    def _catch_suggestions(self) -> None:
        """The SDK drops messages it does not know, and a suggestion is one. So look at them before it does."""
        query = getattr(self._client, "_query", None)
        if not (read := getattr(query, "receive_messages", None)):
            return

        async def watched() -> AsyncIterator[dict[str, Any]]:
            async for message in read():
                if isinstance(message, dict) and message.get("type") == "prompt_suggestion":
                    self.suggestion = str(message.get("suggestion") or "")
                yield message

        query.receive_messages = watched  # type: ignore[union-attr]

    async def switch_session(self, session_id: str, mode: str) -> None:
        """Leave this session and continue another one, in the same mode."""
        self._model = None
        await self._reopen(resume=session_id, permission_mode=mode)

    async def after_screen(self, command: str) -> None:
        """Take over what was changed on a screen beside this session. Most settings are followed without this."""
        await self.read_settings()
        if command == "/mcp":
            with sdk_errors():
                servers = (await self._client.get_mcp_status()).get("mcpServers", [])
            for server in servers:
                if server.get("status") in ("needs-auth", "failed"):  # maybe signed in now
                    with contextlib.suppress(Exception):
                        await self._client.reconnect_mcp_server(server["name"])

    def _stored_session(self) -> str | None:
        """The session for another program: none before the first message, a shorter copy after going back."""
        folder = str(Path.cwd())
        if not self.session_id or not get_session_info(self.session_id, folder):
            return None
        if self._cut is None:
            return self.session_id
        keep = self._cut[0]
        return fork_session(self.session_id, folder, up_to_message_id=keep).session_id if keep else None

    async def hand_over(self, mode: str, use: Callable[[AgentConfig], tuple[str | None, Path]]) -> None:
        """Let another program have this session, then go on with the session and folder it was left in."""
        stored = self._stored_session()
        chosen: dict[str, Any] = {"model": self._model or self._config.model, "permission_mode": mode}
        await self._close()
        session, folder = use(replace(self._config, resume=stored, **chosen))
        os.chdir(folder)
        await self._reopen(resume=session, **chosen)

    async def _control(self, **request: Any) -> dict[str, Any]:
        """A request that Claude Code knows and the SDK has no method for."""
        try:
            return await self._client._query._send_control_request(request) or {}  # type: ignore[union-attr]
        except Exception as exc:  # the SDK raises a plain Exception when Claude Code says no
            raise AgentRunError(redact(str(exc))) from exc

    async def switch_effort(self, effort: str | None) -> None:
        await self._control(subtype="apply_flag_settings", settings={"effortLevel": effort})
        self._config = replace(self._config, effort=effort)
        await self.read_settings()

    async def add_folder(self, folder: Path) -> None:
        folders = [*self._config.add_dirs, folder]
        permissions = {"additionalDirectories": [str(f) for f in folders]}
        await self._control(subtype="apply_flag_settings", settings={"permissions": permissions})
        self._config = replace(self._config, add_dirs=folders)

    async def files_since(self, message_id: str) -> list[str]:
        """The files that Claude changed from that message on, as far as they can be restored."""
        found = await self._control(subtype="rewind_files", user_message_id=message_id, dry_run=True)
        return found.get("filesChanged") or []

    async def rewind(self, message_id: str) -> None:
        """Take back that message and everything after it. rewind_files() does the same for files."""
        done = await self._control(subtype="rewind_conversation", target_message_uuid=message_id)
        if not done.get("rewound"):
            await self.context()  # this reads a continued session, which is otherwise done by its first turn
            done = await self._control(subtype="rewind_conversation", target_message_uuid=message_id)
        if not done.get("rewound"):
            raise AgentRunError(f"could not go back: {done.get('error') or 'Claude Code refused'}")
        self._cut = (done.get("precedingAssistantUuid"),)

    async def aside(self, question: str) -> str:
        """Ask about the conversation without adding to it. Works during a turn too."""
        return (await self._control(subtype="side_question", question=question)).get("response") or "(no answer)"

    async def to_background(self) -> None:
        """Running commands and subagents go on in the background, and the turn goes on without them."""
        before = set(self.background)
        for _ in range(6):  # a command can be moved only after its first seconds
            await self._control(subtype="background_tasks")
            await asyncio.sleep(BACKGROUND_RETRY_SECONDS)
            if set(self.background) - before or not self._waiting:
                return
        raise AgentRunError("nothing is running that can go on in the background")

    async def stop_task(self, task_id: str) -> None:
        with sdk_errors():
            await self._client.stop_task(task_id)

    async def _receive(self) -> None:
        """Read all the time: Claude also speaks between turns, for example when a background task ends."""
        end: Exception | None = None
        try:
            async for message in self._client.receive_messages():
                self._inbox.put_nowait(message)
        except Exception as exc:
            end = exc
        self._inbox.put_nowait(_End(end))

    def _note(self, message: Any) -> None:
        """Keep up with changes that Claude Code reports."""
        if isinstance(message, ConversationResetMessage):  # /clear: the running total starts again
            self._cost_so_far = self._cost_before = 0.0
        elif isinstance(message, SystemMessage) and message.subtype == "init":
            for name in message.data.get("slash_commands", []):
                self.commands.setdefault(f"/{name}", "")

    async def _send(self, text: str) -> None:
        sent = str(uuid4())
        self._waiting.add(sent)
        self._cut, self.suggestion = None, ""
        with sdk_errors():
            await self._client.query(_message(text, sent))

    async def steer(self, text: str) -> None:
        """A message for the running turn. Claude reads it after the tool call at hand, or answers it right after."""
        await self._send(text)

    def _answered(self, message: ResultMessage) -> bool:
        """Is this the last result to wait for? Claude may still be busy with a turn it started by itself."""
        ids = set(message.user_message_uuids or [message.user_message_uuid or ""])
        by_itself = message.origin is not None and message.origin.get("kind") == "task-notification"
        if ids == {""} and not by_itself:  # it does not say which message this answers
            self._waiting.clear()
        self._waiting -= ids
        return not self._waiting

    async def stream(self, prompt: str) -> AsyncIterator[AgentEvent]:
        """Send one message and yield events until it is answered. Context carries over to the next call."""
        translator, between = MessageTranslator(self.background), False
        self._waiting.clear()
        await self._send(prompt)
        with sdk_errors():
            while True:
                try:
                    message = await asyncio.wait_for(self._inbox.get(), NEXT_TURN_SECONDS if between else None)
                except TimeoutError:
                    return
                between = False
                if isinstance(message, _End):
                    self._inbox.put_nowait(message)  # the next turn has to find it too
                    if message.error:
                        raise message.error
                    break
                self._note(message)
                for event in translator.feed(message):
                    yield event
                self.session_id = translator.result.session_id or self.session_id
                if isinstance(message, ResultMessage):
                    if self._answered(message):
                        break
                    yield self._result(translator)
                    translator, between = MessageTranslator(self.background), True
        yield self._result(translator)

    async def between_turns(self, until: asyncio.Future) -> AsyncIterator[AgentEvent]:
        """What Claude does by itself while the user types."""
        translator = MessageTranslator(self.background)
        while not until.done():
            get = asyncio.create_task(self._inbox.get())
            await asyncio.wait({get, until}, return_when=asyncio.FIRST_COMPLETED)
            if not get.done():
                get.cancel()  # a message that arrives now stays in the queue
                return
            message = get.result()
            if isinstance(message, _End):
                self._inbox.put_nowait(message)
                await asyncio.wait({until})
                return
            self._note(message)
            for event in translator.feed(message):
                yield event
            if isinstance(message, ResultMessage):
                yield self._result(translator)
                translator = MessageTranslator(self.background)

    def _result(self, translator: MessageTranslator) -> AgentEvent:
        """The CLI reports the running total of the session; a result here is the cost of this turn only."""
        result = translator.finish()
        total = max(result.cost_usd, self._cost_so_far)  # a crashed turn can report 0
        result.cost_usd, self._cost_so_far = total - self._cost_so_far, total
        return AgentEvent("result", result=result)

    async def ask(self, prompt: str) -> AgentResult:
        result = AgentResult()
        async for event in self.stream(prompt):
            result = event.result or result
        return result

    async def interrupt(self) -> None:
        await self._client.interrupt()

    async def switch_mode(self, mode: str) -> str:
        """Returns the mode that is now active: Claude Code can refuse one, or choose another."""
        try:
            got = await self._client.set_permission_mode(mode)  # type: ignore[arg-type]
        except Exception as exc:  # the SDK raises a plain Exception when Claude Code says no
            raise AgentRunError(redact(str(exc))) from exc
        return got["mode"] if got else mode

    async def context(self) -> dict[str, Any]:
        """The model in use and how full its context is. Known before the first message, takes a second."""
        with sdk_errors():
            return dict(await self._client.get_context_usage())

    async def connecting(self) -> bool:
        """Is an MCP server still on its way? Its tools and instructions are not in the prompt yet."""
        with sdk_errors():
            servers = (await self._client.get_mcp_status()).get("mcpServers", [])
        return any(server.get("status") == "pending" for server in servers)

    async def switch_model(self, model: str) -> None:
        with sdk_errors():
            await self._client.set_model(model)
        self._model = model
        await self.read_settings()  # the effort can depend on it

    async def rewind_files(self, user_message_id: str) -> None:
        """Restore files to how they were at that message. Needs AgentConfig(checkpoints=True)."""
        try:
            await self._client.rewind_files(user_message_id)
        except Exception as exc:  # the SDK raises a plain Exception when Claude Code says no
            raise AgentRunError(redact(str(exc))) from exc


def resume_config(config: AgentConfig, session_id: str, *, fork: bool = False) -> AgentConfig:
    """Continue an earlier session. With fork=True the original stays untouched and a copy continues."""
    return replace(config, resume=session_id, fork_session=fork)


def recent_sessions(directory: str | None = None, limit: int = 5):
    return list_sessions(directory=directory, limit=limit)


@dataclass
class Exchange:
    """A question of the user and the last thing Claude said to it."""

    question: str
    answer: str = ""
    message_id: str = ""  # of the question


def exchanges(session_id: str | None) -> list[Exchange]:
    """What a stored session of this folder holds, to show where it was left and to go back in it."""
    found: list[Exchange] = []
    for stored in get_session_messages(session_id, directory=str(Path.cwd())) if session_id else ():
        content = stored.message.get("content") or ""
        if not isinstance(content, str):
            content = "\n".join(b["text"] for b in content if b.get("type") == "text")
        # Claude Code adds blocks such as <system-reminder>, and this chat adds <bash-input>
        text = re.sub(r"<([a-z]+-[a-z-]+)>.*?</\1>", "", content, flags=re.DOTALL).strip()
        if text and stored.type == "user":
            found.append(Exchange(text, message_id=stored.uuid))
        elif text and found:
            found[-1].answer = text
    return found


def fork_at(session_id: str, title: str | None = None) -> str:
    """A copy of a stored session under a new id."""
    return fork_session(session_id, title=title).session_id
