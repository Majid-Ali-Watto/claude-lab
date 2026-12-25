"""Multi-step agent workflows: plan, approve, execute, review; and parallel fan-out.

Every step goes through a `runner`, so the workflow works with the real SDK or a test fake.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Literal

from pydantic import BaseModel

from claude_lab.agent_sdk.options import AgentConfig
from claude_lab.agent_sdk.runner import AgentResult, run_agent
from claude_lab.agent_sdk.structured import output_format_for, parse_result
from claude_lab.common.safety import wrap_untrusted

Runner = Callable[[str, AgentConfig], Awaitable[AgentResult]]
Approval = Callable[[str], Awaitable[bool]]


class Review(BaseModel):
    verdict: Literal["pass", "fail"]
    issues: list[str] = []


@dataclass
class WorkflowResult:
    plan: str = ""
    output: str = ""
    review: Review | None = None
    approved: bool = True
    attempts: int = 0
    cost_usd: float = 0.0
    steps: list[str] = field(default_factory=list)


async def plan_execute_review(
    goal: str,
    *,
    plan_config: AgentConfig,
    execute_config: AgentConfig,
    review_config: AgentConfig,
    approve: Approval | None = None,
    max_attempts: int = 2,
    runner: Runner = run_agent,
) -> WorkflowResult:
    """Three agents in sequence with a human gate after the plan and a retry when the review fails.

    plan:    read-only, in plan mode: it proposes, it cannot change anything
    gate:    a person (or a policy) approves the plan, otherwise the workflow stops here
    execute: has the tools to do the work, gets the plan as untrusted-by-default context
    review:  a separate agent judges the result and returns a structured verdict
    """
    out = WorkflowResult()
    plan = await runner(f"Write a short numbered plan for: {goal}", replace(plan_config, permission_mode="plan"))
    plan.raise_for_error()  # an unfinished plan must not reach the gate or the executor
    out.plan, out.cost_usd = plan.text, plan.cost_usd
    out.steps.append("plan")

    if approve and not await approve(plan.text):
        out.approved = False
        return out
    out.steps.append("approved")

    feedback = ""
    for attempt in range(1, max_attempts + 1):
        out.attempts = attempt
        task = f"Goal: {goal}\n{wrap_untrusted('plan', plan.text)}\n{feedback}Carry out the plan."
        done = (await runner(task, execute_config)).raise_for_error()
        out.output, out.cost_usd = done.text, out.cost_usd + done.cost_usd
        out.steps.append("execute")

        checked = await runner(
            f"Review whether this meets the goal '{goal}'.\n{wrap_untrusted('work', done.text)}",
            replace(review_config, output_format=output_format_for(Review)),
        )
        out.cost_usd += checked.cost_usd
        out.review = parse_result(checked, Review)
        out.steps.append("review")
        if out.review.verdict == "pass":
            break
        feedback = "A reviewer found these problems, fix them: " + "; ".join(out.review.issues) + "\n"
    return out


async def fan_out(
    prompts: list[str],
    config: AgentConfig,
    *,
    max_concurrency: int = 3,
    runner: Runner = run_agent,
) -> list[AgentResult | BaseException]:
    """Run independent tasks in parallel. One failure is returned in its slot and does not cancel the others."""
    gate = asyncio.Semaphore(max_concurrency)

    async def one(prompt: str) -> AgentResult:
        async with gate:
            return await runner(prompt, config)

    return await asyncio.gather(*(one(p) for p in prompts), return_exceptions=True)
