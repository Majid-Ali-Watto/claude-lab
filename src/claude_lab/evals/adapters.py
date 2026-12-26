"""Turn either backend into a Responder, so one eval set can score both."""

import time
from dataclasses import replace

from claude_lab.agent_sdk.options import AgentConfig
from claude_lab.agent_sdk.runner import run_agent_sync
from claude_lab.common.usage import UsageLedger
from claude_lab.errors import BudgetExceededError
from claude_lab.evals.graders import EvalOutput
from claude_lab.evals.runner import Responder
from claude_lab.messages_api.basic import Assistant
from claude_lab.messages_api.client import Client


def messages_responder(
    client: Client, *, model: str, system: str | None = None, max_cost_usd: float | None = None
) -> Responder:
    """max_cost_usd caps the whole run: the cases after it fail without a request."""
    ledger = UsageLedger(max_cost_usd=max_cost_usd)

    def respond(prompt: str) -> EvalOutput:
        start = time.perf_counter()
        reply = Assistant(client, model=model, system=system, ledger=ledger).ask(prompt)  # fresh history per case
        return EvalOutput(reply.text, [], reply.usage.cost_usd, time.perf_counter() - start)

    return respond


def sdk_responder(config: AgentConfig) -> Responder:
    """config.max_budget_usd caps the whole run, not each case."""
    spent = 0.0

    def respond(prompt: str) -> EvalOutput:
        nonlocal spent
        cap = config.max_budget_usd
        if cap is not None and spent >= cap:
            raise BudgetExceededError(f"Spending cap reached: ~${spent:.4f} of ${cap:.2f}.")
        result = run_agent_sync(prompt, replace(config, max_budget_usd=None if cap is None else cap - spent))
        spent += result.cost_usd
        result.raise_for_error()
        return EvalOutput(result.text, result.tools_used, result.cost_usd, result.duration_ms / 1000)

    return respond
