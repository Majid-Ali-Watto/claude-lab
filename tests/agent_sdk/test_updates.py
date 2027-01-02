import json
import subprocess
from types import SimpleNamespace

import pytest

from claude_lab.agent_sdk import updates
from claude_lab.errors import LabError


@pytest.fixture(autouse=True)
def own_state(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("DISABLE_AUTOUPDATER", raising=False)
    monkeypatch.setattr(updates, "version", lambda name: "0.2.9")


def test_a_newer_version_is_looked_up_once_a_day(monkeypatch):
    asked = []

    def get(url, **_):
        asked.append(url)
        return SimpleNamespace(raise_for_status=lambda: SimpleNamespace(json=lambda: {"info": {"version": "0.2.10"}}))

    monkeypatch.setattr(updates.httpx, "get", get)
    assert updates.newer_version() == updates.newer_version() == "0.2.10" and len(asked) == 1
    monkeypatch.setattr(updates, "version", lambda name: "0.2.10")
    assert updates.newer_version() is None
    monkeypatch.setenv("DISABLE_AUTOUPDATER", "1")
    monkeypatch.setattr(updates, "CHECK_EVERY", -1)
    assert updates.newer_version() is None and len(asked) == 1


def test_no_network_is_not_an_error(monkeypatch):
    def get(url, **_):
        raise updates.httpx.ConnectError("offline")

    monkeypatch.setattr(updates.httpx, "get", get)
    assert updates.newer_version() is None


@pytest.mark.parametrize("in_checkout", [True, False])
def test_an_update_that_breaks_the_lab_is_taken_back(monkeypatch, tmp_path, in_checkout):
    lock, ran, versions = tmp_path / "uv.lock", [], iter(["2.1", "2.2"])
    if in_checkout:
        lock.write_text("old")
    monkeypatch.setattr(updates, "LOCK", lock)
    monkeypatch.setattr(updates, "engine_version", lambda: next(versions))

    def run(argv, **_):
        ran.append(argv)
        if "lock" in argv:
            lock.write_text("new")
        return subprocess.CompletedProcess(argv, 0, stdout="side_question\n" if "-c" in argv else "", stderr="")

    monkeypatch.setattr(updates.subprocess, "run", run)
    with pytest.raises(LabError, match=r"no longer knows side_question.*2\.1 is back"):
        updates.update()
    if in_checkout:
        assert lock.read_text() == "old" and ran[-1] == ["uv", "sync"]
    else:
        assert ran[-1][-1] == "claude-agent-sdk==0.2.9"


def test_a_good_update_stays(monkeypatch, tmp_path):
    versions = iter(["2.1", "2.2"])
    monkeypatch.setattr(updates, "LOCK", tmp_path / "none")
    monkeypatch.setattr(updates, "engine_version", lambda: next(versions))
    monkeypatch.setattr(
        updates.subprocess, "run", lambda argv, **_: subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
    )
    assert updates.update() == "2.1 -> 2.2"


def test_the_saved_answer_can_be_damaged(monkeypatch):
    updates.history_file().with_name("newest-sdk.json").write_text(json.dumps(None))
    assert updates.newer_version() is None
