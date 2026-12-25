from types import SimpleNamespace

import pytest
from anthropic.types import (
    CitationCharLocation,
    CitationsWebSearchResultLocation,
    TextBlock,
    WebSearchToolResultBlock,
    WebSearchToolResultError,
)

from claude_lab.errors import InputError
from claude_lab.messages_api import multimodal, server_tools
from claude_lab.messages_api.basic import as_param
from claude_lab.messages_api.mock import MockAnthropic, text_reply
from claude_lab.messages_api.tools import ToolRegistry, run_tool_loop

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 8


def web_reply(url="https://example.com/a", stop_reason="end_turn"):
    citation = CitationsWebSearchResultLocation(
        type="web_search_result_location", cited_text="x", encrypted_index="e", title="Example", url=url
    )
    message = text_reply("It is so.", stop_reason=stop_reason)
    return message.model_copy(update={"content": [TextBlock(type="text", text="It is so.", citations=[citation])]})


def test_paused_server_tool_resumes_in_the_same_container():
    paused = web_reply(stop_reason="pause_turn").model_copy(update={"container": SimpleNamespace(id="cont_1")})
    client = MockAnthropic([paused, web_reply()])
    result = run_tool_loop(client, ToolRegistry([]), "q", server_tools=[server_tools.web_search()])
    first, second = client.calls
    assert first["tools"][0]["name"] == "web_search" and "container" not in first
    assert second["container"] == "cont_1"
    assert [m["role"] for m in second["messages"]] == ["user", "assistant"]  # resent as is, no "continue" message
    assert server_tools.sources(result.messages) == [("Example", "https://example.com/a")]


def test_server_tool_errors_are_found_in_a_normal_reply():
    error = WebSearchToolResultError(type="web_search_tool_result_error", error_code="max_uses_exceeded")
    block = WebSearchToolResultBlock(type="web_search_tool_result", tool_use_id="t", content=error)
    message = text_reply("x").model_copy(update={"content": [block]})
    assert server_tools.errors([as_param(message)]) == ["web_search: max_uses_exceeded"]


def test_domains_are_only_sent_when_given():
    assert "allowed_domains" not in server_tools.web_fetch()
    assert server_tools.web_search(allowed_domains=["a.com"])["allowed_domains"] == ["a.com"]


def test_file_block_by_content(tmp_path):
    for name, data, kind in [("a.txt", b"hello", "document"), ("b", PNG, "image"), ("c", b"%PDF-1.7", "document")]:
        (tmp_path / name).write_bytes(data)
        block = multimodal.file_block(tmp_path / name)
        assert block["type"] == kind and ("citations" in block) == (kind == "document")
    (tmp_path / "d.bin").write_bytes(b"\xff\x00\xfe")
    with pytest.raises(InputError, match=r"d\.bin"):
        multimodal.file_block(tmp_path / "d.bin")


def test_uploaded_file_is_deleted_also_after_a_failure(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    client = MockAnthropic()
    with pytest.raises(RuntimeError), multimodal.uploaded(client, tmp_path / "a.txt") as block:
        assert block["source"]["file_id"] in client.files.stored
        raise RuntimeError
    assert client.files.stored == {}


def test_citations_name_the_document():
    location = CitationCharLocation(
        type="char_location", cited_text="hello\nworld", document_index=0, document_title="a.txt",
        start_char_index=0, end_char_index=5,
    )  # fmt: skip
    block = TextBlock(type="text", text="x", citations=[location, location])
    assert multimodal.citations(SimpleNamespace(content=[block])) == ['a.txt: "hello world"']
