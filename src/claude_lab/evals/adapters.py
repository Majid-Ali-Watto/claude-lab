"""Turn either backend into a Responder, so one eval set can score both."""

import time

from claude_lab.agent_sdk.options import AgentConfig
from claude_lab.agent_sdk.runner import run_agent_sync
from claude_lab.evals.graders import EvalOutput
from claude_lab.evals.runner import Responder
from claude_lab.messages_api.basic import Assistant
from claude_lab.messages_api.client import Client


def messages_responder(client: Client, *, model: str, system: str | None = None) -> Responder:
    def respond(prompt: str) -> EvalOutput:
        start = time.perf_counter()
        reply = Assistant(client, model=model, system=system).ask(prompt)  # fresh history per case
        return EvalOutput(reply.text, [], reply.usage.cost_usd, time.perf_counter() - start)

    return respond


def sdk_responder(config: AgentConfig) -> Responder:
    def respond(prompt: str) -> EvalOutput:
        result = run_agent_sync(prompt, config).raise_for_error()
        return EvalOutput(result.text, result.tools_used, result.cost_usd, result.duration_ms / 1000)

    return respond
