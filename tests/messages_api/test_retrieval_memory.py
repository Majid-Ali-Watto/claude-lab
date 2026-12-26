import pytest

from claude_lab.errors import InputError, LabError
from claude_lab.messages_api import retrieval as r
from claude_lab.messages_api.memory import free_to_read, memory_tool
from claude_lab.messages_api.mock import MockAnthropic, text_reply, tool_calls
from claude_lab.messages_api.tools import ToolRegistry, run_tool_loop

HANDBOOK = """# Travel
Flights are booked by the office.

# Expenses
Send receipts within 30 days. Error E-4711 means a receipt is missing.
"""


def test_size_and_freshness_decide_between_full_text_and_retrieval():
    assert r.choose_mode(50_000) == "full"
    assert r.choose_mode(500_000) == "retrieve" == r.choose_mode(50_000, changes_often=True)


def test_passages_keep_their_heading():
    assert [p.title for p in r.split_passages("h.md", HANDBOOK)] == ["Travel", "Expenses"]
    parts = r.split_passages("h.md", "# Rules\n" + "word " * 100 + "\n\n" + "more " * 100, max_chars=300)
    assert len(parts) == 2 and all(p.text.lstrip("# ").startswith("Rules") for p in parts)


def test_search_finds_exact_words_and_nothing_else():
    passages = r.split_passages("h.md", HANDBOOK)
    assert r.search(passages, "what is E-4711?")[0].title == "Expenses"
    assert r.search(passages, "zebra") == [] == r.search([], "x")


def test_full_text_is_cached_and_cited():
    mock = MockAnthropic(["ok"])
    assert r.answer(mock, {"a": HANDBOOK, "b": "text"}, "q").mode == "full"
    first, second, question = mock.calls[0]["messages"][0]["content"]
    assert first["citations"]["enabled"] and "cache_control" not in first and second["cache_control"]
    assert question["text"] == "q"


def test_retrieval_sends_only_the_passages_that_fit():
    mock = MockAnthropic(["ok"])
    r.answer(mock, {"h.md": HANDBOOK}, "receipts?", mode="retrieve")
    sent = [b for b in mock.calls[0]["messages"][0]["content"] if b["type"] == "search_result"]
    assert [b["title"] for b in sent] == ["Expenses"]


def test_not_found_is_recognised_and_needs_no_request_without_a_passage():
    mock = MockAnthropic(["NOT FOUND."])
    assert not r.answer(mock, {"h.md": HANDBOOK}, "receipts?").found
    assert not r.answer(mock, {"h.md": HANDBOOK}, "zebra", mode="retrieve").found and len(mock.calls) == 1


def test_unusable_answers_and_empty_documents_are_errors():
    with pytest.raises(LabError, match="refusal"):
        r.answer(MockAnthropic([text_reply("", stop_reason="refusal")]), {"a": "x"}, "q")
    with pytest.raises(InputError):
        r.answer(MockAnthropic(), {"a": " "}, "q")


def test_quotes_are_checked_word_for_word():
    assert r.quote_is_real("receipts  within\n30 days", HANDBOOK)
    assert not r.quote_is_real("within 60 days", HANDBOOK) and not r.quote_is_real(" ", HANDBOOK)


def test_memory_survives_the_conversation_and_stays_in_its_folder(tmp_path):
    def session(*calls):
        mock = MockAnthropic([*(tool_calls(("memory", c)) for c in calls), "done"])
        result = run_tool_loop(mock, ToolRegistry([memory_tool(tmp_path / "m")]), "hi", approve=lambda *_: True)
        assert mock.calls[0]["tools"] == [{"type": "memory_20250818", "name": "memory"}]
        return [
            b for m in result.messages if m["role"] == "user" and isinstance(m["content"], list) for b in m["content"]
        ]

    session({"command": "create", "path": "/memories/user.md", "file_text": "Prefers Python"})
    seen, escape = session(
        {"command": "view", "path": "/memories/user.md"},
        {"command": "view", "path": "/memories/../../secret"},
    )
    assert "Prefers Python" in seen["content"] and "untrusted" in seen["content"]
    assert escape["is_error"]


def test_only_changing_the_notes_needs_a_yes(tmp_path):
    save = {"command": "create", "path": "/memories/a.md", "file_text": "x"}
    mock = MockAnthropic([tool_calls(("memory", {"command": "view", "path": "/memories"})), tool_calls(("memory", save)), "ok"])  # fmt: skip  # noqa: E501
    run_tool_loop(mock, ToolRegistry([memory_tool(tmp_path)]), "hi", approve=free_to_read(lambda *_: False))
    seen, refused = (m["content"][0] for m in mock.calls[2]["messages"] if m["role"] == "user" and m["content"] != "hi")
    assert not seen.get("is_error") and refused["is_error"]
