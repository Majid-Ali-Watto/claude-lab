"""Where did a run go wrong? Read the recorded messages before you change the prompt.

Three layers: integration (our code), agent (the loop and its tools) and model (the answer itself). Only the last
one is helped by a better prompt or a bigger model. The checks find what code can see; read the trace for the rest.
"""

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SAMPLES = Path(__file__).parent / "datasets" / "traces"
MAX_SAME_CALLS = 3


@dataclass(frozen=True)
class Finding:
    layer: str  # integration, agent or model
    problem: str
    fix: str


def _blocks(messages: list[dict[str, Any]], role: str, kind: str) -> list[dict[str, Any]]:
    content = [b for m in messages if m["role"] == role and isinstance(m["content"], list) for b in m["content"]]
    return [b for b in content if b["type"] == kind]


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,.]*", text)}


def diagnose(trace: dict[str, Any]) -> list[Finding]:
    """trace: {"stop_reason": ..., "messages": [...]}, the messages as the API takes them."""
    messages, stop = trace["messages"], trace.get("stop_reason")
    calls, results = _blocks(messages, "assistant", "tool_use"), _blocks(messages, "user", "tool_result")
    found = []

    if stop == "max_tokens":
        found.append(Finding("integration", "the reply was cut off at max_tokens", "raise max_tokens or continue it"))
    if stop == "refusal":
        found.append(Finding("model", "the model refused", "show it as a refusal, a retry gives the same"))
    if open_calls := {c["id"] for c in calls} - {r["tool_use_id"] for r in results}:
        names = ", ".join(c["name"] for c in calls if c["id"] in open_calls)
        found.append(
            Finding("integration", f"no result was sent for {names}", "answer every tool_use, also failed ones")
        )
    for (name, args), times in Counter((c["name"], json.dumps(c["input"], sort_keys=True)) for c in calls).items():
        if times >= MAX_SAME_CALLS:
            found.append(
                Finding("agent", f"{name} was called {times} times with {args}",
                        "return an error that says what to do instead, and keep a turn limit")
            )  # fmt: skip

    last = messages[-1]
    if last["role"] == "assistant" and stop == "end_turn":
        answer = last["content"] if isinstance(last["content"], str) else "".join(
            b["text"] for b in last["content"] if b["type"] == "text")  # fmt: skip
        if results and results[-1].get("is_error"):
            found.append(
                Finding("agent", "the last tool call failed, and the run ended anyway",
                        "check that the answer admits it; block the end with a Stop hook if the step is required")
            )  # fmt: skip
        known = _numbers(json.dumps([m for m in messages if m["role"] == "user"], ensure_ascii=False))
        if results and (invented := _numbers(answer) - known):
            found.append(
                Finding("model", f"numbers that are in no tool result: {', '.join(sorted(invented))}",
                        "ask for quotes and allow 'not found'; a calculated number is fine")
            )  # fmt: skip
    return found
