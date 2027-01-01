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
make check                    # ruff, mypy and the offline tests
uv run claude-lab info        # shows what is active
```

| `.env` variable | Meaning |
|---|---|
| `LAB_FEATURE` | `messages_api` (default) or `sdk`. The other module refuses to run. |
| `LAB_MODEL`, `LAB_MODE` | Default model and approval mode. Change them with `make model` and `make mode`. |
| `LAB_MAX_COST_USD` | Spending cap for one command, eval run or Messages API chat (default 0.50), but not for `sdk chat` and `sdk ask`. `--max-cost` overrides it. A batch can't be stopped once sent, so it is refused when its highest possible cost is over the cap. |
| `LAB_AUDIT_LOG` | Optional file that records every tool an agent used, as JSON lines with secrets removed. |
| `LAB_MCP_TOKEN`, `LAB_PROXY_TOKEN` | Optional tokens that clients of `mcp-server --http` and `proxy` must send. Make one with `openssl rand -hex 32`. |
| `ANTHROPIC_API_KEY` | Pay-as-you-go API key. Empty means the Messages API uses the mock. |
| `CLAUDE_CODE_OAUTH_TOKEN` | Subscription token for the SDK (`sdk chat` and `sdk ask` prefer the login of the `claude` CLI). Empty means the login of the `claude` CLI is used. `make sync-token` reads it from `~/.claude/.credentials.json`. |

Settings come from environment variables, then from one `.env`: the file named by `LAB_ENV_FILE`, else the one in this repository, else (installed as a package) `~/.config/claude-lab/.env`. A `.env` in the folder you happen to be in is ignored on purpose.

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
make messages-web Q="What changed in Python 3.14?"     # web search with sources
make messages-document F=report.pdf Q="Main risks?"     # image, PDF or text, with citations
make messages-batch F=prompts.txt        # one prompt per line, half price
make messages-search F=notes.md Q="Who approves refunds?"  # only from the file, or NOT FOUND
make messages-remember Q="I prefer short answers"  # keeps notes between sessions
make messages-hosted Q="Write and test a sort in Go"  # Claude Managed Agents: real key only, billed
make evals
make judge                               # does the model judge agree with people?
make traces                              # broken sample runs and what went wrong

# Agent SDK (uses your Claude subscription)
make sdk-ask Q="List the Python files in src"
make sdk-chat                            # like `claude`, in the current folder
make sdk-subagents Q="Find where retries are handled and review it"
make sdk-decisions Q="Search open questions about authentication"
make sdk-workflow Q="Add a docstring to cli.py"  # plan, your approval, execute, review
make sessions                            # then: claude-lab sdk chat --resume ID
make evals-sdk
```

The same commands without make: `uv run claude-lab messages ask "..."`, `uv run claude-lab sdk chat`, and so on (`claude-lab --help`).

`make menu` (or `claude-lab` with no arguments) opens a chat like `claude` (the backend follows `LAB_FEATURE`). Type `/` to pick any demo or setting, such as `/web`, `/workflow` or `/info`; `/api-chat` and `/agent-chat` open the other chat.

### Model and approvals

| | In a chat | For one command | As the default |
|---|---|---|---|
| Model | `/model` (list), `/model opus` or `/model opus-5-5` | `--model opus` | `make model` |
| Mode | Shift+Tab, `/mode` (list) or `/mode edit` | `--mode edit` | `make mode` |

These modes are for the Messages API and for `sdk subagents`, `decisions` and `workflow`. In `sdk chat` and `sdk ask` they mean `plan`, `default` and `acceptEdits`, and a chat's `/mode` lists all modes of Claude Code.

| Mode | File edits | Shell and other tools |
|---|---|---|
| `read-only` | refused | refused |
| `ask` (default) | shows the diff and asks | shows the command and asks |
| `edit` | go through | asks |

A question can be answered with yes, yes for the rest of the session, or no (Esc). Without a terminal nobody can answer, so what needs a yes is refused. Reading files and harmless shell commands such as `ls` never ask. In every mode secrets files, file edits outside the current folder and dangerous commands stay blocked.

In a terminal the chats fill the screen, laid out like [Claude Dock](https://github.com/majid-ali-watto/claude-dock):

- Tool calls are one line each: click one, or press Ctrl+O for all, to see the command, the edit or the output. Under each answer are its tokens, time and cost; click that line to copy the answer.
- Click the mode, model or effort below the message box to change it. `/` and `@` open a menu, Up brings back earlier messages, and Shift+Enter, Alt+Enter or Ctrl+J starts a new line.
- You can type while Claude works: the message waits its turn. Esc stops the turn and puts waiting messages back in the box (`messages chat` stops at its next step). Ctrl+D leaves.
- `--plain` keeps the line-by-line chat, which `-q`, `-v` and `TERM=dumb` use too. Piped or redirected, the output is plain text; `NO_COLOR=1` turns colors off.

Both modules print live progress (turns, tool calls, retries, tokens, cost) to stderr and only the answer to stdout. Use `-q` to hide progress. `@file` attaches a file to a message, and in the full-screen chat `+ File` picks one or several from any folder. In `messages chat` the demo tools are available and a failed turn does not end the chat.

Long Messages API chats replace their older turns with a summary by themselves (or with `/compact`). `--effort low` to `max` sets how much the model thinks, and `claude-lab -v ...` logs retries.

### `sdk chat` and `sdk ask` work like Claude Code

They use the system prompt, tools, settings, CLAUDE.md, hooks, skills, plugins, MCP servers and login of your `claude` command, and its sessions: `claude --resume` shows them too. `sdk ask` without a terminal behaves like `claude -p`, but both refuse a folder you haven't trusted (run `claude` there once).

- Permissions, "don't ask again", questions from Claude and plans are asked on the terminal. The rules are those of Claude Code: the lab adds no blocks of its own here.
- `/` commands go to Claude Code (`/compact`, `/clear`, `/context`, your own). `/model`, `/mode`, `/effort` and `/resume` are the lab's. `!command` runs a shell command, `@file` adds a file, Esc stops a turn, Shift+Tab changes the mode, and background tasks report when they end.
- The answer appears while it is written, and `/resume` and `--resume ID` show the last question and answer of that session.
- There is no spending cap or turn limit unless you pass `--max-cost` or `--max-turns`. `LAB_MODEL` and `LAB_MODE` count if you set them; `--permission-mode` takes the names of Claude Code.
- Different: the look of the screen, no pasted images, and no commands that need their own screen, such as `/theme` or `/login`.

The other `sdk` commands stay isolated from your settings, with the lab's own rules and caps.

### Compare two prompt versions or models

```bash
uv run claude-lab evals --prompt triage_v1 --repeats 5 --save-baseline v1.json
uv run claude-lab evals --prompt triage_v2 --repeats 5 --baseline v1.json    # exit code 1 only if a case got worse
```

The versions are files in `src/claude_lab/prompts/`. For a new model, use the same `--dataset` twice with another `--model`. `evals/datasets/golden.jsonl` has 12 general cases.

### Exit codes

`0` success, `1` an error, a refused or cut-off answer, a reached cap, a failed eval, batch item or workflow review, `2` wrong arguments, `130` interrupted.

### Use the lab's tools from Claude Code

`claude-lab mcp-server` serves the demo tools, a resource and a prompt over MCP:

```bash
claude mcp add claude-lab -- uv run --project /path/to/claude-lab claude-lab mcp-server
```

For clients that can't start a process, `LAB_MCP_TOKEN=... claude-lab mcp-server --http` listens on `http://127.0.0.1:8765/mcp` and accepts only requests with that token. For other machines, put a proxy with HTTPS in front and name its address with `--public-url`.

### Install the example plugin

`lab-tools` has a skill for choosing between a hook, skill, MCP server and so on, and a hook that stops hand edits of lock files. In Claude Code, with the path to this repository:

```
/plugin marketplace add /path/to/claude-lab
/plugin install lab-tools@claude-lab
```

### Keep the API key out of a browser

`LAB_PROXY_TOKEN=... claude-lab proxy` answers `POST /ask` with `{"question": "..."}`. The key, model, prompt, rate limit and budget stay on the server.

### Claude as a CI step

[claude-review.yml](.github/workflows/claude-review.yml) reviews a pull request. It starts only by hand (Actions, "Claude review") and needs the repository secret `ANTHROPIC_API_KEY`.

## Layout

```
src/claude_lab/
  config.py, credentials.py, errors.py   settings, feature flag, token sync
  approvals.py                           modes and the "may this run?" decision, for both modules
  cli.py                                 `claude-lab` command
  common/        models + cost, usage ledger, prompts, safety (redaction, untrusted data)
  prompts/       prompt versions as files
  messages_api/  client + mock, basic, streaming, structured, tools, caching,
                 context, multimodal, server_tools, batches, resilience,
                 retrieval, memory, hosted (Managed Agents), key_proxy
  agent_sdk/     options, claude_code (work like `claude`), runner, tools, subagents, hooks, permissions, policy,
                 sessions, mcp_servers, stdio_server, http_server, structured, workflows
  evals/         graders, runner, adapters (score either module), calibration, diagnosis, datasets/
.claude/         CLAUDE.md, settings, guard hook, rules, agent, skill and command for Claude Code
plugins/         the lab-tools plugin, listed in .claude-plugin/marketplace.json
tests/           mirrors src/, no network
docs/ccdv-f-topics.md                    exam topic -> file map
docs/exam-coverage.md                    all 24 exam skills: status, code lines, gaps
```

## Design rules

- **One factory per backend.** `messages_api.client.get_client()` picks real or mock; `agent_sdk.options.build_options()` builds every SDK run. Nothing else creates clients.
- **The mock returns real `anthropic` objects**, so tests follow the same code paths as production.
- **Safe by default.** The CLI asks before anything changes, and SDK code gets `dontAsk` unless it says otherwise, with a turn and budget cap. Tool output is labelled as data, redacted and truncated.
- **Costs are visible and capped.** Every call lands in a `UsageLedger`, which stops the next request once the cap is reached. Prices in `common/models.py` are from December 2026: check anthropic.com/pricing.
