"""Structured output from an agent: a JSON schema in, a validated Pydantic object out."""

from pydantic import BaseModel, ValidationError

from claude_lab.agent_sdk.runner import AgentResult
from claude_lab.errors import ValidationFailedError


def output_format_for(model: type[BaseModel]) -> dict:
    return {"type": "json_schema", "schema": model.model_json_schema()}


def parse_result[M: BaseModel](result: AgentResult, model: type[M]) -> M:
    """The agent's structured_output as a model. A missing or invalid value is an error, not a guess."""
    if result.structured_output is None:
        raise ValidationFailedError(f"No structured output (run ended with {result.subtype or 'no result'}).")
    try:
        return model.model_validate(result.structured_output)
    except ValidationError as exc:
        raise ValidationFailedError(str(exc)) from exc
