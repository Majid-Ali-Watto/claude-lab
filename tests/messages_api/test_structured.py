from typing import Literal

import pytest
from pydantic import BaseModel, Field

from claude_lab.errors import ValidationFailedError
from claude_lab.messages_api.mock import MockAnthropic, text_reply, tool_calls
from claude_lab.messages_api.structured import extract_json_schema, extract_with_tool, parse_json_text


class Ticket(BaseModel):
    category: Literal["bug", "feature"]
    priority: int


class Outer(BaseModel):
    inner: Ticket


class Scored(BaseModel):
    score: int = Field(ge=1, le=5)


def test_schema_closes_every_object_and_drops_what_the_api_rejects():
    mock = MockAnthropic([text_reply('{"inner":{"category":"bug","priority":1}}'), text_reply('{"score":3}')])
    extract_json_schema(mock, Outer, "x")
    extract_json_schema(mock, Scored, "x")
    outer, scored = (c["output_config"]["format"]["schema"] for c in mock.calls)
    assert outer["additionalProperties"] is False and outer["$defs"]["Ticket"]["additionalProperties"] is False
    assert "minimum" not in scored["properties"]["score"]  # still checked by Pydantic on the reply


def test_json_schema_extraction_default_mock():
    got = extract_json_schema(MockAnthropic(), Ticket, "text")
    assert got.value.category == "bug" and got.attempts == 1


def test_invalid_output_is_fed_back_and_retried():
    mock = MockAnthropic(
        [text_reply('{"category":"nonsense","priority":1}'), text_reply('{"category":"bug","priority":2}')]
    )
    got = extract_json_schema(mock, Ticket, "text")
    assert got.attempts == 2 and got.value.priority == 2
    assert "failed validation" in mock.calls[1]["messages"][-1]["content"]


def test_gives_up_after_max_attempts():
    mock = MockAnthropic([text_reply("not json")] * 3)
    with pytest.raises(ValidationFailedError, match="3 attempts"):
        extract_json_schema(mock, Ticket, "text", max_attempts=3)


@pytest.mark.parametrize("stop", ["max_tokens", "refusal"])
def test_unusable_stop_reasons_fail_immediately(stop):
    with pytest.raises(ValidationFailedError, match=stop):
        extract_json_schema(MockAnthropic([text_reply("{", stop_reason=stop)]), Ticket, "text")


def test_tool_extraction_and_error_feedback():
    mock = MockAnthropic(
        [
            text_reply("I would file this as a bug."),
            tool_calls(("record_ticket", {"category": "x", "priority": 1})),
            tool_calls(("record_ticket", {"category": "feature", "priority": 3})),
        ]
    )
    got = extract_with_tool(mock, Ticket, "text")
    assert got.value.category == "feature" and got.attempts == 3
    # a forced tool_choice is a 400 on Sonnet, Opus and Fable
    assert "tool_choice" not in mock.calls[0] and mock.calls[0]["tools"][0]["strict"]
    assert "was not called" in mock.calls[1]["messages"][-1]["content"]
    result = mock.calls[2]["messages"][-1]["content"][0]
    assert result["type"] == "tool_result" and result["is_error"]


def test_parse_json_text_accepts_code_fences():
    assert parse_json_text('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_text('```{"a": 1}```') == {"a": 1}


def test_parse_json_text_ignores_prose_around_the_json():
    assert parse_json_text('Based on [1], here it is:\n```json\n[{"a": 1}]\n```\nDone.') == [{"a": 1}]
    with pytest.raises(ValueError):
        parse_json_text("There is no JSON in {this} reply.")
