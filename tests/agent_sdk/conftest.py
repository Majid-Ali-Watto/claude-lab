import pytest
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock, ToolUseBlock

from claude_lab.agent_sdk.runner import AgentResult


def result_message(text="done", *, is_error=False, subtype="success", structured=None, cost=0.01):
    return ResultMessage(
        subtype=subtype,
        duration_ms=5,
        duration_api_ms=3,
        is_error=is_error,
        num_turns=2,
        session_id="s-1",
        total_cost_usd=cost,
        result=text,
        structured_output=structured,
    )


class FakeQuery:
    """Replaces claude_agent_sdk.query: no process, no network. Records what it was called with."""

    def __init__(self, *messages, error: Exception | None = None):
        self.messages, self.error, self.calls = messages, error, []

    async def __call__(self, *, prompt, options=None, **kw):
        self.calls.append({"prompt": prompt, "options": options})
        if self.error:
            raise self.error
        for m in self.messages:
            yield m


def assistant(*blocks):
    return AssistantMessage(content=list(blocks), model="m")


@pytest.fixture
def fake_ok():
    return FakeQuery(
        assistant(TextBlock("thinking"), ToolUseBlock("1", "Grep", {})),
        assistant(TextBlock("final words")),
        result_message("final words"),
    )


def canned(text="ok", cost=0.01, structured=None, is_error=False, subtype="success"):
    """A runner replacement for workflow tests."""

    async def runner(prompt, config):
        runner.prompts.append(prompt)
        runner.configs.append(config)
        out = structured.pop(0) if isinstance(structured, list) and config.output_format else None
        return AgentResult(text=text, cost_usd=cost, structured_output=out, is_error=is_error, subtype=subtype)

    runner.prompts, runner.configs = [], []
    return runner
