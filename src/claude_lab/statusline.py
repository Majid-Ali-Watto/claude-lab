"""The user's own status line: the `statusLine` command in Claude Code's settings gets JSON and prints the line."""

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from claude_lab.credentials import default_credentials_path
from claude_lab.ui import ChatStatus

SECONDS = 10.0  # for a command that hangs


def describe(status: ChatStatus, vim: str | None) -> dict[str, Any]:
    """What Claude Code tells the command, as far as the lab knows it."""
    chat, folder, usage = status.conversation, str(Path.cwd()), status.usage
    session = chat.session_id or ""
    project = default_credentials_path().parent / "projects" / re.sub(r"[^A-Za-z0-9]", "-", folder)
    size, used = usage.get("maxTokens"), usage.get("percentage")
    names = {m.get("resolvedModel"): m.get("displayName") for m in chat.known_models if m["value"] != "default"}
    data: dict[str, Any] = {
        "cwd": folder,
        "session_id": session,
        "transcript_path": str(project / f"{session}.jsonl"),
        "version": chat.version,
        "model": {"id": status.model, "display_name": names.get(status.model) or status.model},
        "workspace": {"current_dir": folder, "project_dir": folder, "added_dirs": []},
        "output_style": {"name": chat.settings.get("outputStyle") or "default"},
        "cost": {"total_cost_usd": status.cost, "total_duration_ms": int((time.monotonic() - status.started) * 1000)},
        "context_window": {
            "total_input_tokens": usage.get("totalTokens", 0),
            "context_window_size": size,
            "used_percentage": used,
            "remaining_percentage": None if used is None else 100 - used,
            "current_usage": usage.get("apiUsage"),
        },
        "exceeds_200k_tokens": usage.get("totalTokens", 0) > 200_000,
    }
    if status.effort:
        data["effort"] = {"level": status.effort}
    if vim:
        data["vim"] = {"mode": vim.upper()}
    return data


async def run(command: str, data: dict[str, Any], columns: int) -> str:
    """What the command prints. Nothing when it fails, as in Claude Code."""
    process = await asyncio.create_subprocess_shell(
        command,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env=os.environ | {"COLUMNS": str(columns)},
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(json.dumps(data).encode()), SECONDS)
    except TimeoutError:
        return ""
    finally:
        if process.returncode is None:  # too slow, or something newer to show
            process.kill()
    return "" if process.returncode else output.decode(errors="replace").rstrip()
