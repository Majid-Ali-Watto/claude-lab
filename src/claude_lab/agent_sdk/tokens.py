"""What a chat costs before its first message: the parts of the prompt, by size. Asks Claude Code, not the model."""

import asyncio
import re
from dataclasses import replace
from typing import Any

from claude_lab.agent_sdk.options import AgentConfig
from claude_lab.agent_sdk.sessions import Conversation

SETTLED, LONGEST = 1.5, 30.0  # seconds without a change, and at most: MCP servers connect one by one
NOT_SENT = ("Free space", "Autocompact buffer", "deferred")
BIG_INSTRUCTIONS, BIG_SKILLS, BIG_MEMORY = 300, 5_000, 2_000  # tokens


async def measure(config: AgentConfig) -> dict[str, Any]:
    """Claude Code's own count, once all servers are there."""
    async with Conversation(replace(config, resume=None, can_use_tool=None)) as chat:
        usage, same = await chat.context(), 0.0
        for _ in range(int(LONGEST / 0.5)):
            await asyncio.sleep(0.5)
            now = await chat.context()
            still = now["totalTokens"] == usage["totalTokens"] and not await chat.connecting()
            same = same + 0.5 if still else 0.0
            usage = now
            if same >= SETTLED:
                break
        return usage


def parts(usage: dict[str, Any]) -> list[tuple[str, int]]:
    sent = [(c["name"], c["tokens"]) for c in usage["categories"] if not any(n in c["name"] for n in NOT_SENT)]
    return sorted(sent, key=lambda part: -part[1])


def _instructions(usage: dict[str, Any]) -> list[tuple[str, int]]:
    return sorted(((s["serverName"], s["tokens"]) for s in usage.get("mcpInstructions") or []), key=lambda s: -s[1])


def advice(usage: dict[str, Any], env: dict[str, str]) -> list[str]:
    """What the user could turn off. Nothing here is done for them: only they know what they need."""
    found = []
    if str(env.get("ENABLE_TOOL_SEARCH", "")).startswith("auto"):
        found.append(
            'ENABLE_TOOL_SEARCH is "auto" in your Claude Code settings: a first message sent quickly carries all tool '
            'definitions. The lab uses "true" instead; set that for `claude` and VS Code too'
        )
    big = [f"{name} ({tokens:,})" for name, tokens in _instructions(usage) if tokens >= BIG_INSTRUCTIONS]
    if big:
        found.append(
            f"instructions of MCP servers, in every prompt: {', '.join(big)}. /mcp turns one off in this folder"
        )
    families: dict[str, list[str]] = {}
    for name, _ in _instructions(usage):
        families.setdefault(re.sub(r"^claude\.ai |\W*MCP$", "", name), []).append(name)
    found += [f"twice the same service? {' and '.join(names)}" for names in families.values() if len(names) > 1]
    skills = usage.get("skills") or {}
    if skills.get("tokens", 0) >= BIG_SKILLS:
        listed = sorted(skills.get("skillFrontmatter") or [], key=lambda s: -s["tokens"])[:5]
        names = ", ".join(f"{s['name']} ({s['tokens']})" for s in listed)
        found.append(f"{skills['includedSkills']} skills are described: {names}, … /skills hides those you never use")
    memory = sum(f["tokens"] for f in usage.get("memoryFiles") or [])
    if memory >= BIG_MEMORY:
        found.append(f"CLAUDE.md files take {memory:,}: move what is needed only sometimes into a skill")
    return found
