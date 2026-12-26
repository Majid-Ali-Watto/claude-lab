---
name: pick-mechanism
description: Choose between CLAUDE.md, a rules file, a skill, a hook, a subagent, a custom tool, an MCP server and a plugin. Use when asked how to extend Claude, or where an instruction or integration belongs.
---
Go down the list and stop at the first match.

1. Must it happen every time, whatever the model decides? **Hook** (or a permission rule to forbid something). A prompt is only a request.
2. Does it reach another system or run code?
   - Only your own app needs it: **custom tool** in that app.
   - Several clients need it, or another team runs it: **MCP server** (stdio on one machine, HTTP with sign-in for others).
   - A command-line tool for it exists already: let Claude call that with Bash, and describe it in a skill.
3. Is it a fact or rule for every task in the repository? **CLAUDE.md**, short. Only for some files: **`.claude/rules/`** with `paths`.
4. Is it a procedure for some tasks? **Skill**: only its description is loaded until it is needed.
5. Would the work fill the context with text nobody needs later, or need fewer tools? **Subagent**.
6. Is it one of the above, but for many repositories? Put it into a **plugin** with a version.

Answer with the choice, the reason in one sentence, and the closest alternative with why it loses.
