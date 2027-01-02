# Claude Lab

A small lab for the two ways to build on Claude from code, with tests that run offline:

| Module | What it is | Needs |
|---|---|---|
| `messages_api` | The raw Messages API (`anthropic` SDK): requests, tools, structured output, caching, batches | `ANTHROPIC_API_KEY`, or nothing (a built-in mock is used) |
| `agent_sdk` | The Claude Agent SDK: an agent loop with built-in tools, subagents, hooks, sessions. Its chat can replace the `claude` command | A Claude subscription login (`claude-lab login`) |

Only one is active at a time, chosen by `LAB_FEATURE` in `.env`.

## Quick start

```bash
make install
cp .env.example .env          # then edit LAB_FEATURE
make link                     # installs `claude-lab` for every folder; again after changing the code
claude-lab login              # only if you never signed in to Claude Code here
make sync-awaitdecision-token # copies the AwaitDecision token into .env (only for `sdk decisions`)
make check                    # ruff, mypy and the offline tests
uv run claude-lab info        # shows what is active
```

| `.env` variable | Meaning |
|---|---|
| `LAB_FEATURE` | `messages_api` (default) or `sdk`. The other module refuses to run. |
| `LAB_MODEL`, `LAB_MODE` | Model and approval mode of the demos and the Messages API. Change them with `make model` and `make mode`. The agent chat follows Claude Code's settings. |
| `LAB_MAX_COST_USD` | Spending cap for one command, eval run or Messages API chat (default 0.50), but not for `sdk chat` and `sdk ask`. `--max-cost` overrides it. A batch can't be stopped once sent, so it is refused when its highest possible cost is over the cap. |
| `LAB_LEAN` | `true`: agent chats use about half the tokens at the start, see [Fewer tokens](#fewer-tokens). |
| `LAB_AUDIT_LOG` | Optional file that records every tool an agent used, as JSON lines with secrets removed. |
| `LAB_MCP_TOKEN`, `LAB_PROXY_TOKEN` | Optional tokens that clients of `mcp-server --http` and `proxy` must send. Make one with `openssl rand -hex 32`. |
| `ANTHROPIC_API_KEY` | Pay-as-you-go API key. Empty means the Messages API uses the mock. |
| `CLAUDE_CODE_OAUTH_TOKEN` | Subscription token for the SDK, used only when there is no login (`claude-lab login`) on this computer. |

Settings come from environment variables, then from one `.env`: the file named by `LAB_ENV_FILE`, else the one in this repository, else (installed as a package) `~/.config/claude-lab/.env`. A `.env` in the folder you happen to be in is ignored on purpose.

The login renews itself. For a computer without one, `claude-lab setup-token` makes a long-lived token to paste into `.env`; `make sync-token` copies the current one, which expires after a few hours. `.env` is git-ignored and set to owner-only (600). The SDK run blanks `ANTHROPIC_API_KEY` so it never bills the API account by accident.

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
make sessions                            # then: claude-lab --resume ID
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
- Click the mode, model or effort below the message box to change it. `/` and `@` open a menu, Up brings back earlier messages, and Shift+Enter, Alt+Enter, Ctrl+J or `\` and Enter starts a new line.
- You can type while Claude works. What has to wait for the end of the turn is listed above the box, and Esc puts it back there (`messages chat` stops at its next step). Ctrl+D leaves.
- `--plain` keeps the line-by-line chat, which `-q`, `-v` and `TERM=dumb` use too. Piped or redirected, the output is plain text; `NO_COLOR=1` turns colors off.

Both modules print live progress (turns, tool calls, retries, tokens, cost) to stderr and only the answer to stdout. Use `-q` to hide progress. `@file` attaches a file to a message, and in the full-screen chat `+ File` picks one or several from any folder. In `messages chat` the demo tools are available and a failed turn does not end the chat.

Long Messages API chats replace their older turns with a summary by themselves (or with `/compact`). `--effort low` to `max` sets how much the model thinks, and `claude-lab -v ...` logs retries.

### Instead of Claude Code

The Agent SDK has the whole Claude Code program inside, and the lab uses only that copy. So you can uninstall Claude Code and type `claude-lab` where you typed `claude` (with `LAB_FEATURE=sdk`):

```bash
claude-lab                              # chat in this folder
claude-lab "fix the failing tests"      # the same, with a first message
claude-lab -c                           # the newest session; -r picks one, -r ID or -r NAME takes that one
claude-lab -p "..." --output-format json
claude-lab mcp add ...                  # also plugin, auth, agents, doctor, login, ...
claude-lab update                       # the newest Claude Code, with its SDK
claude-lab claude                       # Claude Code's own screen
```

It uses the same login, settings, CLAUDE.md, hooks, skills, plugins, MCP servers, permission rules and sessions, all from `~/.claude` and `~/.claude.json`. To switch:

1. `make link` installs the lab in `~/.local/share/uv/tools`, so it does not depend on this folder. It copies `.env` to `~/.config/claude-lab/.env` if there is none yet.
2. `rm ~/.local/bin/claude && rm -r ~/.local/share/claude`. **Keep `~/.claude` and `~/.claude.json`.**
3. `claude-lab link-claude` writes a `claude` command for other programs, which starts the copy inside the lab. The chat reminds you while there is none.

Once a day the chat looks on PyPI for a newer version and says so; `/update` or `claude-lab update` installs it. An update that the lab does not work with is taken back. `DISABLE_AUTOUPDATER=1` turns the look-up off.

In the chat:

- Permissions, "don't ask again", questions from Claude and plans are asked on the terminal. The rules are those of Claude Code: the lab adds no blocks of its own here. There is no spending cap or turn limit unless you pass `--max-cost` or `--max-turns`.
- `/` commands go to Claude Code. Some need its own screen; `/exit` or Ctrl+D twice comes back. Settings, such as `/permissions`, `/plugin` or `/theme`, open beside the session, which goes on and follows the change. Others, such as `/export`, `/branch` or `/login`, take the session with them, and ask first if that stops background tasks. `/claude` opens that screen without a command, and so do flags that the lab's chat does not know.
- It starts like `claude` in a terminal: the model and effort of your settings, and auto mode unless `permissions.defaultMode` says otherwise.
- The full screen follows more of your settings: `theme`, `editorMode: "vim"` with `vimInsertModeRemaps`, `statusLine` and `~/.claude/keybindings.json`. With `promptSuggestionEnabled: true`, Tab takes the suggested next message.
- A message typed while Claude works reaches the running turn. `/btw` asks something on the side, `/tasks` lists background tasks, `/rewind` takes back messages and file changes.
- `!command` runs a shell command and `@file` adds a file or picture.
- `--permission-mode` takes the names of Claude Code. `LAB_MODE` counts only as `read-only` or `edit`.

| Key (most can be changed in `keybindings.json`) | |
|---|---|
| Esc, Esc Esc | stop the turn; empty the box, or `/rewind` |
| Shift+Tab, Alt+P, Shift+Up / Down | permission mode, model, effort |
| Ctrl+B, Ctrl+X Ctrl+K | the running command goes on in the background; stop all background tasks |
| Ctrl+R | search earlier messages for the typed text |
| Ctrl+S, Ctrl+G | put the text aside or bring it back; write it in `$EDITOR` |
| Ctrl+V | paste a picture (with `wl-paste`, `xclip` or the GTK of the desktop) |
| Ctrl+O, Ctrl+Z, Ctrl+L | open all steps, suspend, redraw |

Different from `claude`:

- Voice and custom themes work only on Claude Code's own screen. A custom theme shows as dark here.
- The status line command gets no `rate_limits`, `pr`, `worktree` or `prompt_cache`.
- Going back in the conversation: use `/rewind` in the lab. Done on the other screen, it is lost if you leave before the next message.
- Editor integration comes from the VS Code or JetBrains extension, which has its own copy of Claude Code. The lab has none.

`sdk ask` without a terminal behaves like `claude -p`, but refuses a folder you haven't trusted. The other `sdk` commands stay isolated from your settings, with the lab's own rules and caps.

### Fewer tokens

`claude-lab tokens` shows what a chat in this folder costs before its first message, and what you could turn off. It does not ask the model, so it is free. `--max N` makes it a check for scripts.

- Tool definitions are loaded only when needed, even if your settings say `"ENABLE_TOOL_SEARCH": "auto"`. With that value a message sent in the first seconds carries up to 50,000 tokens more, and the prompt cache is lost afterwards. `"false"` is respected.
- `--lean`, or `LAB_LEAN=true` for every chat, leaves out the claude.ai connectors (your own MCP servers stay), the tools behind `/loop`, `/workflows`, `/code-review` findings and messages to other sessions, and the descriptions of the skills you use least. It works in the chat, in `sdk ask` and with `claude-lab -p`; only there it can't be combined with `--settings`.
- Suggested next messages cost one more request after every answer, so they appear only with `"promptSuggestionEnabled": true` in your settings.
- The effort counts most: thinking is output, the most expensive kind of token. `/effort medium` for everyday work, more for hard problems.

### Compare two prompt versions or models

```bash
uv run claude-lab evals --prompt triage_v1 --repeats 5 --save-baseline v1.json
uv run claude-lab evals --prompt triage_v2 --repeats 5 --baseline v1.json    # exit code 1 only if a case got worse
```

The versions are files in `src/claude_lab/prompts/`. For a new model, use the same `--dataset` twice with another `--model`. `evals/datasets/golden.jsonl` has 12 general cases.

`uv run claude-lab evals --coding --repeats 3` gives small coding tasks to a normal and a `--lean` chat and compares results, tokens and cost. Hidden tests decide, and run in a sandbox when `bwrap` is installed. Run it before and after a change to what a chat sends.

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
  chat.py, tui.py                        chat loops and the full screen; keys, vim and statusline belong to it
  common/        models + cost, usage ledger, prompts, safety (redaction, untrusted data)
  prompts/       prompt versions as files
  messages_api/  client + mock, basic, streaming, structured, tools, caching,
                 context, multimodal, server_tools, batches, resilience,
                 retrieval, memory, hosted (Managed Agents), key_proxy
  agent_sdk/     options, claude_code (work like `claude`), engine (Claude Code itself), runner, tools, subagents, hooks, permissions, policy,
                 sessions, mcp_servers, stdio_server, http_server, structured, workflows, updates, tokens (what a chat costs at the start)
  evals/         graders, runner, adapters (score either module), coding (real agent chats), calibration, diagnosis, datasets/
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
