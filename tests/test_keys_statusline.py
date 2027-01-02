import json

from claude_lab import keys, statusline
from claude_lab.ui import ChatStatus
from tests.test_chat import FakeConversation


def test_names_of_keys_are_the_same_whoever_writes_them():
    assert keys.normal("Meta+P") == keys.normal("opt+p") == "alt+p"
    assert keys.normal("shift+ctrl+a") == keys.normal("ctrl+shift+a") == "ctrl+shift+a"
    assert keys.normal("ctrl+_") == "ctrl+underscore" and keys.normal("esc") == "escape" and keys.normal("-") == "minus"


def test_two_keys_after_each_other_and_a_wrong_second_one(monkeypatch):
    k = keys.Keys()
    assert (k.press("ctrl+x"), k.press("ctrl+e")) == ("", "box:edit_outside")
    assert (k.press("ctrl+x"), k.press("q"), k.press("q")) == ("", "", None)
    k.press("ctrl+x")
    monkeypatch.setattr(keys, "CHORD_SECONDS", 0)
    assert k.press("ctrl+e") is None  # too late


def test_own_keys_replace_remove_and_run_commands(tmp_path):
    file = tmp_path / "keybindings.json"
    chat = {"ctrl+g": None, "ctrl+k ctrl+s": "chat:stash", "alt+c": "command:compact", "alt+z": "chat:unknown"}
    blocks = [{"context": "Chat", "bindings": chat}, {"context": "Settings", "bindings": {"ctrl+r": "x:y"}}]
    file.write_text(json.dumps({"bindings": blocks}))
    k, problem = keys.load(file)
    assert not problem and k.press("ctrl+g") is None and k.press("alt+z") is None
    assert (k.press("ctrl+k"), k.press("ctrl+s")) == ("", "box:stash") and k.press("alt+c") == "submit:/compact"
    assert k.press("ctrl+r") == "box:search"  # other screens have their own keys
    file.write_text("{")
    k, problem = keys.load(file)
    assert "is not used" in problem and k.press("ctrl+g") == "box:edit_outside"
    assert keys.load(tmp_path / "none")[1] == ""


async def test_the_status_line_command_gets_json_and_a_failing_one_shows_nothing(tmp_path, monkeypatch):
    chat = FakeConversation()
    chat.known_models = [{"value": "opus", "resolvedModel": "claude-opus-5-6", "displayName": "Opus 5.6"}]
    usage = {"percentage": 12, "maxTokens": 1000, "totalTokens": 120}
    status = ChatStatus("claude-opus-5-6", cost=0.5, conversation=chat, usage=usage, effort="high")
    data = statusline.describe(status, "normal")
    assert data["model"]["display_name"] == "Opus 5.6" and data["context_window"]["remaining_percentage"] == 88
    assert data["vim"] == {"mode": "NORMAL"} and data["transcript_path"].endswith("/s-1.jsonl")
    assert json.loads(await statusline.run("cat", data, 80)) == data
    assert await statusline.run('echo "$COLUMNS"', data, 80) == "80"
    assert await statusline.run("echo no; exit 1", data, 80) == ""
    monkeypatch.setattr(statusline, "SECONDS", 0.05)
    assert await statusline.run("sleep 5", data, 80) == ""
