from concurrent.futures import ThreadPoolExecutor

from claude_lab.approvals import Answer, Approvals, Mode


def test_always_turns_edit_mode_on_for_edits_and_frees_one_tool_otherwise():
    asked = []

    def ask(tool, args, is_edit):
        asked.append(tool)
        return Answer.ALWAYS

    a = Approvals(ask=ask)
    assert a.refusal("Bash", {}, is_edit=False) is None and a.mode is Mode.ASK
    assert a.refusal("Bash", {}, is_edit=False) is None and a.refusal("WebFetch", {}, is_edit=False) is None
    assert a.refusal("Edit", {}, is_edit=True) is None and a.mode is Mode.EDIT
    assert a.refusal("Write", {}, is_edit=True) is None
    assert asked == ["Bash", "WebFetch", "Edit"]
    a.mode = Mode.READ_ONLY  # wins over everything allowed before
    assert "Read-only" in a.refusal("Bash", {}, is_edit=False)


def test_parallel_calls_ask_once_when_the_answer_is_always():
    asked = []

    def ask(tool, args, is_edit):
        asked.append(tool)
        return Answer.ALWAYS

    a = Approvals(ask=ask)
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda _: a.refusal("Bash", {}, is_edit=False), range(4))) == [None] * 4
    assert asked == ["Bash"]


def test_mode_cycles():
    assert [Mode.READ_ONLY.next(), Mode.ASK.next(), Mode.EDIT.next()] == [Mode.ASK, Mode.EDIT, Mode.READ_ONLY]
