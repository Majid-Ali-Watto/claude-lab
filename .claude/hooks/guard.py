"""PreToolUse hook: the same rules as the Agent SDK side. Exit code 2 blocks the call and stderr goes to Claude."""

import json
import sys
from pathlib import Path

try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from claude_lab.agent_sdk.policy import blocked_reason

    call = json.load(sys.stdin)
    reason = blocked_reason(call["tool_name"], call["tool_input"])
except Exception as exc:  # any other exit code would let the call through
    reason = f"The guard hook failed ({type(exc).__name__}: {exc})."
if reason:
    print(reason, file=sys.stderr)
    sys.exit(2)
