"""A newer Claude Code for the lab: it comes with the Agent SDK."""

import contextlib
import json
import os
import subprocess
import sys
import time
from importlib.metadata import version

import httpx2 as httpx

from claude_lab.agent_sdk.engine import engine_version
from claude_lab.config import ROOT
from claude_lab.errors import LabError
from claude_lab.ui import history_file

PACKAGE = "claude-agent-sdk"
CHECK_EVERY = 24 * 3600  # seconds
LOCK = ROOT / "uv.lock"  # only in a checkout; installed as a tool there is none


def _numbers(text: str) -> list[int]:
    return [int(part) for part in text.split(".")]


def newer_version() -> str | None:
    """The newest SDK if it is newer than ours. Asks PyPI once a day; not at all with DISABLE_AUTOUPDATER."""
    if os.environ.get("DISABLE_AUTOUPDATER"):
        return None
    saved = history_file().with_name("newest-sdk.json")
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError, httpx.HTTPError):
        if not saved.exists() or time.time() - saved.stat().st_mtime > CHECK_EVERY:
            reply = httpx.get(f"https://pypi.org/pypi/{PACKAGE}/json", timeout=10, follow_redirects=True)
            saved.write_text(json.dumps(reply.raise_for_status().json()["info"]["version"]))
        newest = json.loads(saved.read_text())
        if _numbers(newest) > _numbers(version(PACKAGE)):
            return newest
    return None


def _uv(*args: str) -> None:
    env = {name: value for name, value in os.environ.items() if name != "VIRTUAL_ENV"}  # of another project
    try:
        done = subprocess.run(["uv", *args], cwd=ROOT if LOCK.is_file() else None, env=env, check=False)
    except FileNotFoundError:
        raise LabError("`uv` is not installed: https://docs.astral.sh/uv/") from None
    if done.returncode:
        raise LabError(f"`uv {' '.join(args)}` failed, see above")


def _problem() -> str:
    """Why the lab cannot work with the engine it has now. In a new process: this one still has the old SDK."""
    code = "import asyncio, claude_lab.agent_sdk.engine as e; print(*asyncio.run(e.dropped_requests()))"
    done = subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True, check=False)
    if done.returncode:
        return (done.stderr.strip().splitlines() or ["it does not start"])[-1]
    return f"it no longer knows {done.stdout.strip()}" if done.stdout.strip() else ""


def update() -> str:
    """Install the newest SDK and keep it only if the lab works with it. Returns what happened."""
    before, old = engine_version(), version(PACKAGE)
    old_lock = LOCK.read_bytes() if LOCK.is_file() else None
    try:
        if old_lock is None:
            _uv("pip", "install", "--python", sys.executable, "--upgrade-package", PACKAGE, PACKAGE)
        else:
            _uv("lock", "--upgrade-package", PACKAGE)
            _uv("sync")
        problem = _problem()
    except LabError:
        if old_lock is not None:  # otherwise the next `uv sync` would install what was never tried
            LOCK.write_bytes(old_lock)
        raise
    if problem:
        if old_lock is None:
            _uv("pip", "install", "--python", sys.executable, f"{PACKAGE}=={old}")
        else:
            LOCK.write_bytes(old_lock)
            _uv("sync")
        raise LabError(f"the newest Claude Code does not work with the lab ({problem}). {before} is back")
    after = engine_version()
    return f"{before} is the newest" if after == before else f"{before} -> {after}"
