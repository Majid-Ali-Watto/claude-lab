"""Sessions: continue, resume, fork and rewind a conversation."""

from collections.abc import AsyncIterator
from dataclasses import replace
from types import TracebackType

from claude_agent_sdk import ClaudeSDKClient, fork_session, list_sessions

from claude_lab.agent_sdk.options import AgentConfig, build_options
from claude_lab.agent_sdk.runner import AgentEvent, AgentResult, MessageTranslator, sdk_errors
from claude_lab.config import Settings


class Conversation:
    """A multi-turn conversation that keeps context between asks (one Claude Code process).

    async with Conversation(config) as chat:
        await chat.ask("Read the README")
        await chat.ask("Now summarize it")      # remembers the first turn
        await chat.switch_model("claude-sonnet-5-6")
    """

    def __init__(self, config: AgentConfig, settings: Settings | None = None):
        self._client = ClaudeSDKClient(build_options(config, settings))
        self.session_id: str | None = None
        self._cost_so_far = 0.0

    async def __aenter__(self) -> "Conversation":
        with sdk_errors():
            await self._client.connect()
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self._client.disconnect()

    async def stream(self, prompt: str) -> AsyncIterator[AgentEvent]:
        """Send one message and yield events until the answer is complete. Context carries over to the next call."""
        translator = MessageTranslator()
        with sdk_errors():
            await self._client.query(prompt)
            async for message in self._client.receive_response():
                for event in translator.feed(message):
                    yield event
                self.session_id = translator.result.session_id or self.session_id
        # The CLI reports the running total of the session; a result here is the cost of this turn only.
        result = translator.finish()
        total = max(result.cost_usd, self._cost_so_far)  # a crashed turn can report 0
        result.cost_usd, self._cost_so_far = total - self._cost_so_far, total
        yield AgentEvent("result", result=result)

    async def ask(self, prompt: str) -> AgentResult:
        result = AgentResult()
        async for event in self.stream(prompt):
            result = event.result or result
        return result

    async def interrupt(self) -> None:
        await self._client.interrupt()

    async def switch_model(self, model: str) -> None:
        with sdk_errors():
            await self._client.set_model(model)

    async def rewind_files(self, user_message_id: str) -> None:
        """Restore files to how they were at that message. Needs AgentConfig(checkpoints=True)."""
        await self._client.rewind_files(user_message_id)


def resume_config(config: AgentConfig, session_id: str, *, fork: bool = False) -> AgentConfig:
    """Continue an earlier session. With fork=True the original stays untouched and a copy continues."""
    return replace(config, resume=session_id, fork_session=fork)


def recent_sessions(directory: str | None = None, limit: int = 5):
    return list_sessions(directory=directory, limit=limit)


def fork_at(session_id: str, title: str | None = None) -> str:
    """A copy of a stored session under a new id."""
    return fork_session(session_id, title=title).session_id
