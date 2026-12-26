import base64

import pytest

from claude_lab.common.usage import CallUsage
from claude_lab.errors import UnusableReplyError
from claude_lab.messages_api import batches, caching, context, multimodal
from claude_lab.messages_api.mock import MockAnthropic, api_error, text_reply

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 20
USER = {"role": "user", "content": "q"}


# ---- caching
def test_cached_system_marks_only_the_last_block():
    blocks = caching.cached_system("rules", "document", ttl="1h")
    assert "cache_control" not in blocks[0] and blocks[1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_document_questions_hit_the_cache_after_the_first():
    replies, ledger = caching.ask_about_document(MockAnthropic(), "word " * 2000, ["a?", "b?", "c?"])
    reports = [caching.cache_report(r.usage) for r in replies]
    assert reports[0].written_tokens > 0 and not reports[0].hit
    assert reports[1].hit and reports[2].hit and reports[1].saved_usd > 0
    assert ledger.cache_hit_ratio > 0.5


def test_each_layer_is_reused_at_its_own_pace():
    mock = MockAnthropic()

    def ask(document, *messages):
        request = caching.layered_request(
            model="claude-sonnet-5-6", instructions="rules " * 500, document=document, messages=list(messages)
        )
        return CallUsage.from_message("claude-sonnet-5-6", mock.messages.create(**request))

    first = ask("customer a " * 500, USER)
    assert first.cache_read_tokens == 0 and first.cache_write_tokens > 0
    other_customer = ask("customer b " * 500, USER)  # reads the shared layer, writes only its own document
    assert 0 < other_customer.cache_read_tokens < other_customer.cache_write_tokens
    follow_up = ask("customer a " * 500, USER, {"role": "assistant", "content": "a"}, USER)
    assert follow_up.cache_read_tokens >= first.cache_write_tokens > follow_up.cache_write_tokens


def test_a_long_cache_layer_cannot_follow_a_short_one():
    layers = {"model": "m", "instructions": "i", "document": "d", "messages": [USER]}
    assert caching.layered_request(**layers, shared_ttl="1h")["system"][0]["cache_control"]["ttl"] == "1h"
    with pytest.raises(ValueError, match="1-hour"):
        caching.layered_request(**layers, document_ttl="1h")


def test_one_hour_cache_writes_cost_more():
    def first_call(ttl):
        replies, _ = caching.ask_about_document(MockAnthropic(), "word " * 2000, ["a?"], ttl=ttl)
        return replies[0].usage

    assert first_call("1h").cache_write_1h_tokens == first_call("1h").cache_write_tokens > 0
    assert first_call(None).cache_write_1h_tokens == 0
    assert first_call("1h").cost_usd > first_call(None).cost_usd


def test_changed_prefix_misses_the_cache():
    mock = MockAnthropic()
    caching.ask_about_document(mock, "doc one " * 500, ["q"])
    replies, _ = caching.ask_about_document(mock, "doc two " * 500, ["q"])
    assert not caching.cache_report(replies[0].usage).hit


def test_cache_report_without_cache_use():
    assert caching.cache_report(CallUsage("claude-haiku-5-5", 100, 10)).saved_usd == 0
    assert caching.cache_report(CallUsage("not-in-the-catalog", 100, 10)).saved_usd is None


# ---- context
def turns(n):
    out = []
    for i in range(n):
        out += [
            {"role": "user", "content": f"question {i} " + "x" * 400},
            {"role": "assistant", "content": f"answer {i}"},
        ]
    return out


def tool_turn():
    return [
        {"role": "user", "content": "use a tool"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "n", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "r"}]},
        {"role": "assistant", "content": "done"},
    ]


def test_split_turns_keeps_tool_pairs_together():
    groups = context.split_turns(tool_turn() + turns(1))
    assert [len(g) for g in groups] == [4, 2]


def test_fit_history_drops_oldest_whole_turns_and_keeps_the_newest():
    msgs = tool_turn() + turns(5)
    count = lambda m: sum(len(str(x)) for x in m) // 4  # noqa: E731
    fitted = context.fit_history(msgs, 300, count)
    assert fitted[-1] == msgs[-1] and fitted[0]["role"] == "user" and len(fitted) < len(msgs)
    assert context.fit_history(msgs, 0, count) == msgs[-2:]  # never drops the last turn


def test_compact_replaces_old_turns_with_a_summary():
    mock = MockAnthropic(["They discussed five topics."])
    out = context.compact(mock, turns(5), keep_last_turns=2)
    assert "discussed five topics" in out[0]["content"] and out[1]["role"] == "assistant" and len(out) == 2 + 4
    assert context.compact(mock, turns(1), keep_last_turns=2) == turns(1)


@pytest.mark.parametrize("stop,text", [("max_tokens", "half a sum"), ("refusal", ""), ("end_turn", " ")])
def test_compact_never_replaces_history_with_an_unusable_summary(stop, text):
    with pytest.raises(UnusableReplyError):
        context.compact(MockAnthropic([text_reply(text, stop_reason=stop)]), turns(5))


def test_thinking_is_dropped_only_when_the_start_of_the_history_changes():
    thinking = {"type": "thinking", "thinking": "", "signature": "s"}
    msgs = [*turns(4), USER, {"role": "assistant", "content": [thinking, {"type": "text", "text": "a"}]}]
    count = lambda m: len(m)  # noqa: E731
    assert context.fit_history(msgs, 100, count) == msgs
    cut = [{"role": "assistant", "content": [{"type": "text", "text": "a"}]}]
    assert context.fit_history(msgs, 2, count)[1:] == cut
    assert context.compact(MockAnthropic(["sum"]), msgs, keep_last_turns=1)[-1:] == cut


def test_count_tokens_and_paginate():
    assert context.count_tokens(MockAnthropic(), model="x", messages=[USER], system="s") > 0
    page = context.paginate(list(range(45)), page=3, size=20)
    assert page["items"] == [40, 41, 42, 43, 44] and page["next_page"] is None
    assert context.paginate(list(range(45)), 1, 20)["next_page"] == 2


# ---- multimodal
def test_image_block_detects_type_from_bytes():
    block = multimodal.image_block(PNG)
    assert block["source"]["media_type"] == "image/png" and base64.b64decode(block["source"]["data"]) == PNG


def test_rejects_wrong_or_oversized_files(tmp_path):
    with pytest.raises(ValueError):
        multimodal.image_block(b"<html>not an image</html>")
    with pytest.raises(ValueError, match="limit"):
        multimodal.image_block(PNG + b"0" * multimodal.MAX_IMAGE_BYTES)
    with pytest.raises(ValueError):
        multimodal.pdf_block(b"nope")
    with pytest.raises(ValueError):
        multimodal.image_url_block("http://insecure/x.png")
    (tmp_path / "a.png").write_bytes(PNG)
    assert multimodal.image_block(tmp_path / "a.png")["type"] == "image"


def test_media_comes_before_the_question():
    msg = multimodal.user_message("what is this?", multimodal.image_block(PNG), multimodal.pdf_block(b"%PDF-1.4 x"))
    assert [b["type"] for b in msg["content"]] == ["image", "document", "text"]


# ---- batches
def items():
    return [
        batches.BatchItem(f"c{i}", {"model": "x", "max_tokens": 5, "messages": [{"role": "user", "content": f"q{i}"}]})
        for i in range(3)
    ]


def test_batch_polls_until_ended_and_collects(no_sleep):
    mock = MockAnthropic(batch_polls_until_done=3)
    report = batches.run_batch(mock, items(), sleep=no_sleep, poll_seconds=0)
    assert report.ok and set(report.succeeded) == {"c0", "c1", "c2"}


def test_batch_reports_failures_per_item(no_sleep):
    report = batches.run_batch(MockAnthropic(batch_errors={"c1"}), items(), sleep=no_sleep)
    assert report.failed == {"c1": "errored"} and len(report.succeeded) == 2


def test_refused_and_cut_off_items_are_failures():
    mock = MockAnthropic(
        [text_reply("a"), text_reply("", stop_reason="refusal"), text_reply("b", stop_reason="max_tokens")]
    )
    report = batches.run_batch(mock, items(), sleep=lambda s: None)
    assert report.succeeded == {"c0": "a"} and report.failed == {"c1": "refusal", "c2": "max_tokens"}


def test_a_failed_poll_is_retried(monkeypatch):
    mock = MockAnthropic()
    real, errors = mock.messages.batches.retrieve, [api_error(529)]
    monkeypatch.setattr(
        mock.messages.batches, "retrieve", lambda i: (_ for _ in ()).throw(errors.pop()) if errors else real(i)
    )
    assert batches.run_batch(mock, items(), sleep=lambda s: None).ok and not errors


def test_duplicate_ids_rejected_and_timeout_cancels():
    with pytest.raises(ValueError, match="unique"):
        batches.submit(MockAnthropic(), [items()[0], items()[0]])
    mock = MockAnthropic(batch_polls_until_done=10**9)
    batch_id = batches.submit(mock, items())
    with pytest.raises(TimeoutError):
        batches.wait(mock, batch_id, poll_seconds=10, timeout_seconds=30, sleep=lambda s: None)
    assert mock.messages.batches.retrieve(batch_id).processing_status == "canceling"


def test_text_reply_used_by_batches_is_a_message():
    assert text_reply("x").stop_reason == "end_turn"
