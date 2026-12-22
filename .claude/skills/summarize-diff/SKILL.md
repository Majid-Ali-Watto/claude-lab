---
name: summarize-diff
description: Summarize a code diff for a reviewer. Use when asked to summarize or describe a change.
---
1. Run `git diff --stat`, then read the changed files one at a time.
2. Write: one sentence on what changed, then bullets for risks and for tests that are missing.
3. Keep it under 120 words and quote file paths, not code.
