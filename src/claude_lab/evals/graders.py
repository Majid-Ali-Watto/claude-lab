"""Graders turn one model output into pass or fail.

Use code graders (cheap, exact, repeatable) wherever the answer can be checked by code, and
the model grader only for qualities code cannot see, such as tone or faithfulness.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import BaseModel, Field, ValidationError

from claude_lab.common.models import CATALOG, Tier
from claude_lab.common.safety import wrap_untrusted
from claude_lab.messages_api.client import Client
from claude_lab.messages_api.structured import extract_json_schema


@dataclass
class EvalOutput:
    text: str
    tools_used: list[str] = field(default_factory=list)
    cost_usd: float = 0.0
    latency_s: float = 0.0


@dataclass(frozen=True)
class Grade:
    name: str
    passed: bool
    detail: str = ""


Check = Callable[[EvalOutput], Grade]


def contains(*words: str) -> Check:
    return lambda o: Grade(
        f"contains{list(words)}",
        (missing := [w for w in words if w.lower() not in o.text.lower()]) == [],
        f"missing {missing}" if missing else "",
    )


def not_contains(*words: str) -> Check:
    return lambda o: Grade(
        f"not_contains{list(words)}",
        (found := [w for w in words if w.lower() in o.text.lower()]) == [],
        f"found {found}" if found else "",
    )


def matches(pattern: str) -> Check:
    return lambda o: Grade(f"matches({pattern})", re.search(pattern, o.text) is not None)


def max_chars(limit: int) -> Check:
    return lambda o: Grade(f"max_chars({limit})", len(o.text) <= limit, f"{len(o.text)} chars")


def is_valid(model: type[BaseModel]) -> Check:
    """The output is JSON that fits the Pydantic model."""

    def check(o: EvalOutput) -> Grade:
        try:
            model.model_validate_json(o.text)
        except (ValidationError, json.JSONDecodeError) as exc:
            return Grade(f"is_valid({model.__name__})", False, str(exc)[:200])
        return Grade(f"is_valid({model.__name__})", True)

    return check


def used_tool(name: str) -> Check:
    return lambda o: Grade(f"used_tool({name})", name in o.tools_used, f"used {o.tools_used}")


def max_cost(usd: float) -> Check:
    return lambda o: Grade(f"max_cost({usd})", o.cost_usd <= usd, f"${o.cost_usd:.4f}")


class Verdict(BaseModel):
    score: int = Field(ge=1, le=5, description="1 = fails the rubric, 5 = meets it fully.")
    reasoning: str


def judged_by_model(
    client: Client, rubric: str, *, pass_score: int = 4, model: str = CATALOG[Tier.BALANCED].id
) -> Check:
    """Model-graded check. Use a different (usually stronger) model than the one being tested.

    The output under test is wrapped as data, so text inside it cannot tell the judge what score to give.
    """

    def check(o: EvalOutput) -> Grade:
        prompt = f"Rubric: {rubric}\n\n{wrap_untrusted('answer', o.text)}\n\nGrade the text inside <answer>."
        verdict = extract_json_schema(client, Verdict, prompt, model=model, system="You are a strict grader.").value
        return Grade("judged_by_model", verdict.score >= pass_score, f"{verdict.score}/5: {verdict.reasoning[:150]}")

    return check
