"""Progress events of the Messages API modules. The CLI shows them live (the SDK side has AgentEvent)."""

import time
from collections.abc import Callable
from dataclasses import dataclass

from claude_lab.common.usage import UsageLedger


@dataclass(frozen=True)
class LoopEvent:
    kind: str  # start, turn, retry, note, tool_call, tool_result, answer or done
    text: str = ""
    is_error: bool = False


Emit = Callable[[LoopEvent], None]


def no_emit(_: LoopEvent) -> None:
    pass


def retry_notifier(emit: Emit) -> Callable[[str], None]:
    return lambda text: emit(LoopEvent("retry", text))


def done_event(ledger: UsageLedger, started: float, *, turns: int | None = None) -> LoopEvent:
    """The closing line of a task: time, tokens and cost. `started` comes from time.monotonic()."""
    turn_text = f"{turns} turn(s), " if turns is not None else ""
    return LoopEvent("done", f"{turn_text}{time.monotonic() - started:.1f}s, {ledger.summary()}")
