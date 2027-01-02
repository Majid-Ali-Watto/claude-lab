"""Run an agent and turn the message stream into one result (or a stream of events)."""

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeSDKError,
    CLIConnectionError,
    CLINotFoundError,
    ProcessError,
    ResultMessage,
    StreamEvent,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    query,
)

from claude_lab.agent_sdk.options import AgentConfig, build_options
from claude_lab.common.safety import redact, truncate_middle
from claude_lab.config import Settings
from claude_lab.errors import AgentRunError

MAX_OUTPUT_CHARS = 20_000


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
    terminal_reason: str = ""
    errors: list[str] = field(default_factory=list)
    permission_denials: list[Any] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)

    @property
    def interrupted(self) -> bool:
        return self.terminal_reason.startswith("aborted")

    @property
    def failed(self) -> bool:
        return self.is_error or self.subtype.startswith("error")

    def raise_for_error(self) -> "AgentResult":
        """subtypes like error_max_turns and error_max_budget_usd mean a limit stopped the run."""
        if self.failed:
            reason = self.subtype if self.subtype.startswith("error") else "error"  # an API error says "success"
            raise AgentRunError(f"Agent stopped ({reason}): {'; '.join(self.errors) or self.text}")
        return self


@dataclass(frozen=True)
class AgentEvent:
    kind: str  # start, mode, note, delta (a piece of the next text), text, thinking, tool_use, tool_result or result
    text: str = ""
    tool: str | None = None
    detail: str = ""  # tool input (tool_use) or first line of the output (tool_result)
    is_error: bool = False
    mode: str = ""  # permission mode (start, mode)
    subagent: bool = False  # the event came from a subagent, not the main agent
    result: AgentResult | None = None
    tool_id: str = ""  # the same in a tool_use and its tool_result
    args: dict[str, Any] = field(default_factory=dict)  # the whole tool input (tool_use), secrets included
    output: str = ""  # the output (tool_result), cut and with secrets removed


_INPUT_KEYS = ("command", "file_path", "pattern", "path", "url", "subject", "description", "prompt", "query", "text")


def summarize_input(tool_input: dict[str, Any], limit: int = 100) -> str:
    """One short line describing a tool call, with secrets removed."""
    key = next((k for k in _INPUT_KEYS if k in tool_input), None)
    text = str(tool_input[key]) if key else ", ".join(f"{k}={v}" for k, v in tool_input.items())
    short = redact(" ".join(text.removeprefix(f"{Path.cwd()}/").split()))[:limit]
    if "new_string" in tool_input:
        removed, added = (len(str(tool_input.get(k, "")).splitlines()) for k in ("old_string", "new_string"))
        short += f", -{removed} +{added} lines"
    return short


def _output(content: Any) -> str:
    if isinstance(content, list):
        content = "\n".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
    return redact(str(content or ""))


def _first_line(output: str, limit: int = 100) -> str:
    rows = [" ".join(row.split()) for row in output.splitlines() if row.strip()]
    return rows[0][:limit] + (f" (+{len(rows) - 1} lines)" if len(rows) > 1 else "") if rows else ""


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


def _system_event(subtype: str, data: dict[str, Any]) -> list[AgentEvent]:
    match subtype:
        case "status" if data.get("permissionMode"):
            return [AgentEvent("mode", mode=data["permissionMode"])]
        case "compact_boundary":
            return [AgentEvent("note", "conversation compacted")]
        case "informational":  # what a hook has to say
            return [AgentEvent("note", str(data.get("content", "")).strip())]
        case "api_retry":
            return [AgentEvent("note", f"retrying ({data.get('error')}, attempt {data.get('attempt')})")]
    return []


class MessageTranslator:
    """Turns SDK messages into AgentEvents and builds the AgentResult. Shared by one-shot runs and chats."""

    def __init__(self, background: dict[str, str] | None = None) -> None:
        self.background = {} if background is None else background  # running tasks, kept up to date here
        self.result = AgentResult()
        self._last_text = ""
        self.finished = False

    def finish(self) -> AgentResult:
        """The result once the stream has ended. A stream without a result message is a failure, not an empty answer."""
        if not self.finished:
            self.result.is_error = True
            self.result.errors = ["the session ended without a result"]
        return self.result

    def feed(self, message: Any) -> list[AgentEvent]:
        events: list[AgentEvent] = []
        if isinstance(message, SystemMessage) and message.subtype == "init":
            data = message.data
            self.result.session_id = data.get("session_id")
            events.append(
                AgentEvent(
                    "start",
                    text=str(data.get("model", "")),
                    detail=f"{len(data.get('tools', []))} tools",
                    mode=str(data.get("permissionMode", "")),
                )
            )
        elif isinstance(message, SystemMessage) and message.subtype == "background_tasks_changed":
            self.background.clear()
            self.background.update({t["task_id"]: t["description"] for t in message.data.get("tasks", [])})
        elif isinstance(message, SystemMessage) and message.subtype == "task_notification":
            if message.data.get("task_id") in self.background:  # every long command sends one, also in the foreground
                text = f"background task {message.data.get('status')}: {message.data.get('summary', '')}"
                events.append(AgentEvent("note", text))
        elif isinstance(message, SystemMessage):
            events += _system_event(message.subtype, message.data)
        elif isinstance(message, StreamEvent):
            delta = message.event.get("delta") or {}
            if delta.get("type") == "text_delta" and message.parent_tool_use_id is None:
                events.append(AgentEvent("delta", delta["text"]))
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
                        AgentEvent(
                            "tool_use",
                            tool=block.name,
                            detail=summarize_input(block.input),
                            subagent=sub,
                            tool_id=block.id,
                            args=block.input,
                        )
                    )
        elif isinstance(message, UserMessage) and isinstance(message.content, list):
            for block in message.content:
                if isinstance(block, ToolResultBlock):
                    output = _output(block.content)
                    events.append(
                        AgentEvent(
                            "tool_result",
                            detail=_first_line(output),
                            is_error=bool(block.is_error),
                            subagent=message.parent_tool_use_id is not None,
                            tool_id=block.tool_use_id,
                            output=truncate_middle(output, MAX_OUTPUT_CHARS),
                        )
                    )
        elif isinstance(message, ResultMessage):
            self.finished = True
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
            r.terminal_reason = message.terminal_reason or ""
            r.errors = message.errors or []
            r.permission_denials = message.permission_denials or []
        return events


@contextmanager
def sdk_errors() -> Iterator[None]:
    """Turn SDK and CLI failures into AgentRunError, with secrets removed from the message."""
    try:
        yield
    except CLINotFoundError as exc:
        raise AgentRunError("Claude Code not found inside the Agent SDK. Run `uv sync` again") from exc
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
    try:
        with sdk_errors():
            async for message in query_fn(prompt=source, options=options):
                for event in translator.feed(message):
                    yield event
    except AgentRunError:
        if not translator.finished:
            raise  # otherwise the SDK repeats what the result says, which has the cost too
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
