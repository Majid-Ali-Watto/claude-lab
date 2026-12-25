"""Run an agent and turn the message stream into one result (or a stream of events)."""

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeSDKError,
    CLIConnectionError,
    CLINotFoundError,
    ProcessError,
    ResultMessage,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    query,
)

from claude_lab.agent_sdk.options import AgentConfig, build_options
from claude_lab.common.safety import redact
from claude_lab.config import Settings
from claude_lab.errors import AgentRunError


@dataclass
class AgentResult:
    text: str = ""
    session_id: str | None = None
    cost_usd: float = 0.0
    num_turns: int = 0
    duration_ms: int = 0
    usage: dict[str, Any] = field(default_factory=dict)
    structured_output: Any = None
    is_error: bool = False
    subtype: str = ""
    errors: list[str] = field(default_factory=list)
    permission_denials: list[Any] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return self.is_error or self.subtype.startswith("error")

    def raise_for_error(self) -> "AgentResult":
        """subtypes like error_max_turns and error_max_budget_usd mean a limit stopped the run."""
        if self.failed:
            raise AgentRunError(f"Agent stopped ({self.subtype or 'error'}): {'; '.join(self.errors) or self.text}")
        return self


@dataclass(frozen=True)
class AgentEvent:
    kind: str  # start, text, thinking, tool_use, tool_result or result
    text: str = ""
    tool: str | None = None
    detail: str = ""  # tool input (tool_use) or first line of the output (tool_result)
    is_error: bool = False
    subagent: bool = False  # the event came from a subagent, not the main agent
    result: AgentResult | None = None


_INPUT_KEYS = ("command", "file_path", "pattern", "path", "url", "description", "prompt", "query", "text")


def summarize_input(tool_input: dict[str, Any], limit: int = 100) -> str:
    """One short line describing a tool call, with secrets removed."""
    key = next((k for k in _INPUT_KEYS if k in tool_input), None)
    text = str(tool_input[key]) if key else str(tool_input)
    return redact(" ".join(text.split()))[:limit]


def _first_line(content: Any, limit: int = 100) -> str:
    if isinstance(content, list):
        content = " ".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
    return redact(" ".join(str(content or "").split()))[:limit]


def _as_stream(prompt: str):
    """can_use_tool and hooks need the prompt as a stream of messages, not a plain string."""

    async def gen():
        yield {
            "type": "user",
            "message": {"role": "user", "content": prompt},
            "parent_tool_use_id": None,
            "session_id": "default",
        }

    return gen()


class MessageTranslator:
    """Turns SDK messages into AgentEvents and builds the AgentResult. Shared by one-shot runs and chats."""

    def __init__(self) -> None:
        self.result = AgentResult()
        self._last_text = ""
        self._finished = False

    def finish(self) -> AgentResult:
        """The result once the stream has ended. A stream without a result message is a failure, not an empty answer."""
        if not self._finished:
            self.result.is_error = True
            self.result.errors = ["the session ended without a result"]
        return self.result

    def feed(self, message: Any) -> list[AgentEvent]:
        events: list[AgentEvent] = []
        if isinstance(message, SystemMessage) and message.subtype == "init":
            data = message.data
            self.result.session_id = data.get("session_id")
            events.append(
                AgentEvent("start", text=str(data.get("model", "")), detail=f"{len(data.get('tools', []))} tools")
            )
        elif isinstance(message, AssistantMessage):
            sub = message.parent_tool_use_id is not None
            for block in message.content:
                if isinstance(block, TextBlock):
                    self._last_text = self._last_text if sub else block.text
                    events.append(AgentEvent("text", block.text, subagent=sub))
                elif isinstance(block, ThinkingBlock):
                    events.append(AgentEvent("thinking", block.thinking, subagent=sub))
                elif isinstance(block, ToolUseBlock):
                    self.result.tools_used.append(block.name)
                    events.append(
                        AgentEvent("tool_use", tool=block.name, detail=summarize_input(block.input), subagent=sub)
                    )
        elif isinstance(message, UserMessage) and isinstance(message.content, list):
            for block in message.content:
                if isinstance(block, ToolResultBlock):
                    events.append(
                        AgentEvent(
                            "tool_result",
                            detail=_first_line(block.content),
                            is_error=bool(block.is_error),
                            subagent=message.parent_tool_use_id is not None,
                        )
                    )
        elif isinstance(message, ResultMessage):
            self._finished = True
            r = self.result
            r.text = message.result or self._last_text
            r.session_id = message.session_id
            r.cost_usd = message.total_cost_usd or 0.0
            r.num_turns = message.num_turns
            r.duration_ms = message.duration_ms
            r.usage = message.usage or {}
            r.structured_output = message.structured_output
            r.is_error = message.is_error
            r.subtype = message.subtype
            r.errors = message.errors or []
            r.permission_denials = message.permission_denials or []
        return events


@contextmanager
def sdk_errors() -> Iterator[None]:
    """Turn SDK and CLI failures into AgentRunError, with secrets removed from the message."""
    try:
        yield
    except CLINotFoundError as exc:
        raise AgentRunError("Claude Code CLI not found. Install it: npm i -g @anthropic-ai/claude-code") from exc
    except ProcessError as exc:
        raise AgentRunError(redact(f"Claude Code exited with code {exc.exit_code}: {exc.stderr or exc}")) from exc
    except (CLIConnectionError, ClaudeSDKError) as exc:
        raise AgentRunError(redact(f"Agent SDK error: {exc}")) from exc


async def stream_agent(
    prompt: str,
    config: AgentConfig,
    *,
    settings: Settings | None = None,
    query_fn: Callable[..., AsyncIterator[Any]] = query,
) -> AsyncIterator[AgentEvent]:
    """Yield text and tool-use events as they happen, then one final 'result' event.

    query_fn is a parameter so tests can replace the Claude Code process with a fake.
    """
    options = build_options(config, settings)
    source = _as_stream(prompt) if (config.can_use_tool or config.hooks) else prompt
    translator = MessageTranslator()
    with sdk_errors():
        async for message in query_fn(prompt=source, options=options):
            for event in translator.feed(message):
                yield event
    yield AgentEvent("result", result=translator.finish())


async def run_agent(prompt: str, config: AgentConfig, **kwargs: Any) -> AgentResult:
    """Run to the end and return the result. Raises AgentRunError if the SDK or CLI fails."""
    result = AgentResult()
    async for event in stream_agent(prompt, config, **kwargs):
        if event.result:
            result = event.result
    return result


def run_agent_sync(prompt: str, config: AgentConfig, **kwargs: Any) -> AgentResult:
    return asyncio.run(run_agent(prompt, config, **kwargs))
