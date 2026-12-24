# Claude Lab

A small lab for the two ways to build on Claude from code, with tests that run offline:

| Module | What it is | Needs |
|---|---|---|
| `messages_api` | The raw Messages API (`anthropic` SDK): requests, tools, structured output, caching, batches | `ANTHROPIC_API_KEY`, or nothing (a built-in mock is used) |
| `agent_sdk` | The Claude Agent SDK: an agent loop with built-in tools, subagents, hooks, sessions | A Claude subscription login (`CLAUDE_CODE_OAUTH_TOKEN`) |

Only one is active at a time, chosen by `LAB_FEATURE` in `.env`.

## Quick start

```bash
make install
cp .env.example .env          # then edit LAB_FEATURE
make sync-token               # copies your Claude login token into .env (for the SDK)
make sync-awaitdecision-token # copies the AwaitDecision token into .env (only for `sdk decisions`)
make check                    # ruff + the offline tests
uv run claude-lab info        # shows what is active
```

| `.env` variable | Meaning |
|---|---|
| `LAB_FEATURE` | `messages_api` (default) or `sdk`. The other module refuses to run. |
| `ANTHROPIC_API_KEY` | Pay-as-you-go API key. Empty means the Messages API uses the mock. |
| `CLAUDE_CODE_OAUTH_TOKEN` | Subscription token for the SDK. `make sync-token` reads it from `~/.claude/.credentials.json`. |

Notes on the token: it expires after a few hours; run any `claude` command, then `make sync-token` again. For a long-lived one use `claude setup-token` and paste it. `.env` is git-ignored and set to owner-only (600). The SDK run blanks `ANTHROPIC_API_KEY` so it never bills the API account by accident.

## Try it

`make help` lists every target. The `sdk-*` and `messages-*` targets set `LAB_FEATURE` themselves, so `.env` does not need editing. Pass a message with `Q="..."`.

```bash
# Messages API (mock unless ANTHROPIC_API_KEY is set)
make messages-ask Q="What is a context window?"
make messages-chat                       # many messages, history kept (/help inside)
make messages-stream Q="Count to five"
make messages-extract Q="The export button does nothing since v2"
make messages-tools Q="What is (12+8)*3?"
make messages-cache Q="some long text. "
make evals

# Agent SDK (uses your Claude subscription)
make sdk-ask Q="List the Python files in src"
make sdk-chat                            # many messages, context kept
make sdk-subagents Q="Find where retries are handled and review it"
make sdk-decisions Q="Search open questions about authentication"
make evals-sdk
```

The same commands without make: `uv run claude-lab messages ask "..."`, `uv run claude-lab sdk chat`, and so on (`claude-lab --help`).

`make menu` (or `claude-lab` with no arguments) shows a numbered list of everything and returns to it after each command.

In a terminal the chats have a spinner, a boxed header, answers rendered as Markdown, and an input line with history (arrow keys), Tab completion of `/commands` and model ids, a status bar (model, turns, cost) and Alt+Enter for a new line. Piped or redirected, the output is plain text; `NO_COLOR=1` turns colors off.

Both modules print live progress (turns, tool calls, retries, tokens, cost) to stderr and only the answer to stdout. Use `-q` to hide progress and `--model <id>` to pick a model. In `messages chat` the demo tools are available and a failed turn does not end the chat.

## Layout

```
src/claude_lab/
  config.py, credentials.py, errors.py   settings, feature flag, token sync
  cli.py                                 `claude-lab` command
  common/        models + cost, usage ledger, prompts, safety (redaction, untrusted data)
  messages_api/  client + mock, basic, streaming, structured, tools, caching,
                 context, multimodal, batches, resilience
  agent_sdk/     options, runner, tools, subagents, hooks, permissions, policy,
                 sessions, mcp_servers, structured, workflows
  evals/         graders, runner, adapters (score either module), datasets/
.claude/         project agents, skill, command and CLAUDE.md the SDK can load
tests/           mirrors src/, no network
docs/ccdv-f-topics.md                    exam topic -> file map
```

## Design rules

- **One factory per backend.** `messages_api.client.get_client()` picks real or mock; `agent_sdk.options.build_options()` builds every SDK run. Nothing else creates clients.
- **The mock returns real `anthropic` objects**, so tests follow the same code paths as production.
- **Safe by default.** The SDK runs in `dontAsk` mode with a turn and budget cap. Tool output is labelled as data, redacted and truncated. Write tools need approval.
- **Costs are visible.** Every call lands in a `UsageLedger`. Prices in `common/models.py` are from December 2026: check anthropic.com/pricing.
