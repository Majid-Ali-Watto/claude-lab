"""PreToolUse hook: a lock file is written by the package manager. Exit code 2 blocks the edit."""

import json
import sys
from pathlib import PurePath

LOCK_FILES = {"uv.lock", "poetry.lock", "package-lock.json", "pnpm-lock.yaml", "yarn.lock", "Cargo.lock"}

if PurePath(json.load(sys.stdin)["tool_input"].get("file_path", "")).name in LOCK_FILES:
    print("Change a lock file with its package manager (for example `uv add`), not by hand.", file=sys.stderr)
    sys.exit(2)
