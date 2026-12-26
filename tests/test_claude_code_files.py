"""The files Claude Code reads: .claude/, the plugin and the marketplace."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


def run_hook(script, payload):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return subprocess.run([sys.executable, ROOT / script], input=text, capture_output=True, text=True).returncode


@pytest.mark.parametrize(
    "payload,code",
    [
        ({"tool_name": "Read", "tool_input": {"file_path": "/x/.env"}}, 2),
        ({"tool_name": "Bash", "tool_input": {"command": "git push --force"}}, 2),
        ({"tool_name": "Bash", "tool_input": {"command": "make check"}}, 0),
        ("not json", 2),  # only 2 blocks: a crash must not let the call through
    ],
)
def test_guard_hook(payload, code):
    assert run_hook(".claude/hooks/guard.py", payload) == code


def test_plugin_hook_protects_lock_files():
    script = "plugins/lab-tools/hooks/lock_files.py"
    assert run_hook(script, {"tool_input": {"file_path": "/x/uv.lock"}}) == 2
    assert run_hook(script, {"tool_input": {"file_path": "/x/app.py"}}) == 0


def test_files_point_to_things_that_exist():
    settings = json.loads((ROOT / ".claude/settings.json").read_text())
    assert "Read(./.env)" in settings["permissions"]["deny"]
    market = json.loads((ROOT / ".claude-plugin/marketplace.json").read_text())
    for plugin in market["plugins"]:
        manifest = json.loads((ROOT / plugin["source"] / ".claude-plugin/plugin.json").read_text())
        assert manifest["name"] == plugin["name"]
