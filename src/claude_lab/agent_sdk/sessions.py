"""Sessions: continue, resume, fork and rewind a conversation."""

import asyncio
import re
from collections.abc import AsyncIterator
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


def _is_own_turn(message: ResultMessage, sent: str) -> bool:
    """True for a turn Claude started by itself, before it got to our message."""
    by_itself = message.origin is not None and message.origin.get("kind") == "task-notification"
    return by_itself and sent not in (message.user_message_uuids or [message.user_message_uuid or ""])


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
        self.permission_mode: str = info.get("current_permission_mode") or "default"
        self._pump = asyncio.create_task(self._receive())

    async def _close(self) -> None:
        self._pump.cancel()
        await self._client.disconnect()

    async def switch_session(self, session_id: str) -> None:
        """Leave this session and continue another one."""
        await self._close()
        self._config = replace(self._config, resume=session_id, fork_session=False, continue_last=False)
        await self._open()
        self.session_id, self._model = session_id, None

    async def switch_effort(self, effort: str | None, mode: str) -> None:
        """Claude Code takes the effort only at its start, so the session goes on in a new process."""
        cap = self._config.max_budget_usd
        if cap is not None:  # the new process counts from zero
            cap = max(cap - self._cost_so_far, 0.0001)
        await self._close()
        self._config = replace(
            self._config,
            effort=effort,
            max_budget_usd=cap,
            model=self._model or self._config.model,
            permission_mode=mode,  # type: ignore[arg-type]
        )
        if self.session_id:
            self._config = replace(self._config, resume=self.session_id, fork_session=False, continue_last=False)
        await self._open()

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
            self._cost_so_far = 0.0
        elif isinstance(message, SystemMessage) and message.subtype == "init":
            for name in message.data.get("slash_commands", []):
                self.commands.setdefault(f"/{name}", "")

    async def stream(self, prompt: str) -> AsyncIterator[AgentEvent]:
        """Send one message and yield events until the answer is complete. Context carries over to the next call."""
        translator, sent = MessageTranslator(), str(uuid4())
        with sdk_errors():
            await self._client.query(_message(prompt, sent))
            while True:
                message = await self._inbox.get()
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
                    if not _is_own_turn(message, sent):
                        break
                    yield self._result(translator)  # Claude was busy with a background task; ours comes next
                    translator = MessageTranslator()
        yield self._result(translator)

    async def between_turns(self, until: asyncio.Future) -> AsyncIterator[AgentEvent]:
        """What Claude does by itself while the user types."""
        translator = MessageTranslator()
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
                translator = MessageTranslator()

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

    async def context(self) -> tuple[str, float]:
        """The model in use and how full its context is, in percent. Known before the first message, takes a second."""
        with sdk_errors():
            usage = await self._client.get_context_usage()
        return usage["model"], usage["percentage"]

    async def switch_model(self, model: str) -> None:
        with sdk_errors():
            await self._client.set_model(model)
        self._model = model

    async def rewind_files(self, user_message_id: str) -> None:
        """Restore files to how they were at that message. Needs AgentConfig(checkpoints=True)."""
        await self._client.rewind_files(user_message_id)


def resume_config(config: AgentConfig, session_id: str, *, fork: bool = False) -> AgentConfig:
    """Continue an earlier session. With fork=True the original stays untouched and a copy continues."""
    return replace(config, resume=session_id, fork_session=fork)


def recent_sessions(directory: str | None = None, limit: int = 5):
    return list_sessions(directory=directory, limit=limit)


def last_exchange(session_id: str) -> tuple[str, str]:
    """The last question in a stored session of this folder and its answer, to show where it was left."""
    question = answer = ""
    for stored in get_session_messages(session_id, directory=str(Path.cwd())):
        content = stored.message.get("content") or ""
        if not isinstance(content, str):
            content = "\n".join(b["text"] for b in content if b.get("type") == "text")
        # Claude Code adds blocks such as <system-reminder>, and this chat adds <bash-input>
        text = re.sub(r"<([a-z]+-[a-z-]+)>.*?</\1>", "", content, flags=re.DOTALL).strip()
        if text and stored.type == "user":
            question, answer = text, ""
        elif text:
            answer = text
    return question, answer


def fork_at(session_id: str, title: str | None = None) -> str:
    """A copy of a stored session under a new id."""
    return fork_session(session_id, title=title).session_id
