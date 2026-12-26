"""Claude Managed Agents (beta): Anthropic runs the agent loop and the sandbox its tools work in.

You write no loop here, only the agent's settings and a reader for the session's events. In return the session
history stays on Anthropic's side until you delete it, and running time is billed on top of the tokens.
Needs a real API key: the mock does not have this API.
"""

import contextlib
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import anthropic

from claude_lab.errors import LabError
from claude_lab.messages_api.events import Emit, LoopEvent, no_emit

Approve = Callable[[str, dict[str, Any]], bool]
MAX_RECONNECTS = 5

SYSTEM = "You work in an empty sandbox. Finish the task, check the result, then report it briefly."
TOOLS = [
    {
        "type": "agent_toolset_20260401",
        "default_config": {"enabled": True, "permission_policy": {"type": "auto"}},
        "configs": [{"name": "web_fetch", "enabled": False}, {"name": "web_search", "enabled": False}],
    }
]


@dataclass(frozen=True)
class HostedAgent:
    agent_id: str
    version: int
    environment_id: str


@dataclass
class HostedResult:
    session_id: str
    text: str = ""
    stop_reason: str = ""  # end_turn, budget_reached, terminated, ...
    tools_used: list[str] = field(default_factory=list)


def setup(client: Any, *, model: str, saved: Path) -> HostedAgent:
    """Create the agent and its environment once and reuse them: they are stored objects, not part of a request.

    The version is pinned, so somebody's change to the agent does not reach your sessions by itself.
    """
    if saved.exists():
        stored = json.loads(saved.read_text())
        if stored.pop("model") == model:
            return HostedAgent(**stored)
    environment = client.beta.environments.create(
        name="claude-lab",
        config={"type": "cloud", "networking": {"type": "limited"}},  # the sandbox cannot send data anywhere
    )
    agent = client.beta.agents.create(name="claude-lab", model=model, system=SYSTEM, tools=TOOLS)
    hosted = HostedAgent(agent.id, agent.version, environment.id)
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps({"model": model, **asdict(hosted)}))
    return hosted


def run(
    client: Any,
    hosted: HostedAgent,
    task: str,
    *,
    max_cost_usd: float,
    approve: Approve | None = None,
    on_event: Emit = no_emit,
    sleep: Callable[[float], None] = time.sleep,
) -> HostedResult:
    """One task in a new session. Without `approve` every call that asks for permission is denied."""
    session = client.beta.sessions.create(
        agent={"type": "agent", "id": hosted.agent_id, "version": hosted.version},
        environment_id=hosted.environment_id,
        async_tools={"type": "enabled"},  # it goes on working while a tool runs; "disabled" makes it wait
        budget={"type": "limit", "max_list_cost": {"amount": str(max(int(max_cost_usd * 100), 1)), "currency": "USD"}},
    )
    on_event(LoopEvent("note", f"session {session.id}"))
    result = HostedResult(session.id)
    try:
        _follow(client, result, task, approve, on_event, sleep)
    except BaseException:  # also Ctrl-C: the session is not in this process and would go on, and cost money
        with contextlib.suppress(anthropic.APIError):
            client.beta.sessions.events.send(session.id, events=[{"type": "user.interrupt"}])
        raise
    return result


def _follow(
    client: Any,
    result: HostedResult,
    task: str,
    approve: Approve | None,
    on_event: Emit,
    sleep: Callable[[float], None],
) -> None:
    events, seen = client.beta.sessions.events, set()
    message = {"type": "user.message", "content": [{"type": "text", "text": task}]}
    problem = "it ended early"
    for attempt in range(MAX_RECONNECTS + 1):
        try:
            with events.stream(result.session_id) as stream:  # opened first: it only delivers what happens from now on
                if attempt == 0:
                    events.send(result.session_id, events=[message])
                missed = [] if attempt == 0 else [e for e in events.list(result.session_id) if e.processed_at]
                for batch in (missed, stream):
                    for event in batch:
                        event_id = getattr(event, "id", None)
                        if event_id is None or event_id in seen:
                            continue
                        if _handle(client, event, result, approve, on_event):
                            return
                        seen.add(event_id)  # last: an answer that could not be sent is sent after the reconnect
        except (anthropic.APIConnectionError, anthropic.InternalServerError) as exc:
            if attempt == 0 and not seen:
                raise  # the task may not have been sent, so do not wait for an answer
            problem = type(exc).__name__
        on_event(LoopEvent("retry", f"event stream: {problem}, connecting again"))
        sleep(min(2.0**attempt, 20))
    raise LabError(f"lost the event stream of session {result.session_id}: {problem}")


def _handle(client: Any, event: Any, result: HostedResult, approve: Approve | None, on_event: Emit) -> bool:
    """True when the turn is over. "idle" alone is not the end: the agent may be waiting for our decision."""
    match event.type:
        case "agent.message":
            result.text = "".join(b.text for b in event.content if b.type == "text")  # the last message is the answer
        case "agent.tool_use" | "agent.mcp_tool_use":
            if event.evaluated_permission == "ask":
                allowed = bool(approve and approve(event.name, event.input))
                answer = {
                    "type": "user.tool_confirmation",
                    "tool_use_id": event.id,
                    "result": "allow" if allowed else "deny",
                }
                client.beta.sessions.events.send(result.session_id, events=[answer])
            result.tools_used.append(event.name)
            on_event(LoopEvent("tool_call", event.name))
        case "session.error":
            on_event(LoopEvent("note", str(getattr(event.error, "message", event.error)), True))
        case "session.status_terminated":
            result.stop_reason = "terminated"
            return True
        case "session.status_idle" if event.stop_reason.type != "requires_action":
            result.stop_reason = event.stop_reason.type
            return True
    return False
