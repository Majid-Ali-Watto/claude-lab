# CCDV-F topics in Claude Lab

Maps the Claude Certified Developer – Foundations domains to the code in this project. Weights are from Anthropic's official exam guide, version 1.1.

Every domain has code here, but not every exam skill is fully covered: [exam-coverage.md](exam-coverage.md) rates all 24 skills, links to the lines and lists the gaps. Each row names the file to read. "MA" is `messages_api`, "SDK" is `agent_sdk`. Most topics are in both so that you can compare the raw API with the SDK.

| Domain (weight) | Topic | MA | SDK |
|---|---|---|---|
| Applications and Integration (20%) | Client setup, real or mock, no SDK retries | `client.py`, `mock.py` | `options.py` |
| | System prompt, multi-turn history, stop reasons, stop sequences, thinking effort | `basic.py` | `options.py` |
| | Streaming, raw events and cancelling | `streaming.py` | `runner.py` (`stream_agent`) |
| | Structured output (JSON schema, strict tool, validation retry) | `structured.py` | `structured.py` |
| | Images, PDFs, Files API, citations | `multimodal.py` | |
| | Server tools: web search, web fetch, code execution | `server_tools.py`, `tools.py` (container, `pause_turn`) | |
| | Batches (half price, async) | `batches.py` | |
| | Authentication | `config.py` | `credentials.py`, `options.py` (`sdk_env`) |
| | Refusals and server-side fallback | `client.py` (`send`), `basic.py` (`Reply.refused`) | |
| | A server that keeps the key away from the client | `key_proxy.py` | |
| | Settings, prompt versions, Claude as a CI step | `prompts/` | `.claude/settings.json`, `.github/workflows/claude-review.yml` |
| | Error handling, retries, `retry-after`, fallback model | `resilience.py` | `runner.py` (`AgentRunError`), `options.py` |
| Agents and Workflows (17%) | Tool-use loop (parallel calls, `pause_turn`, max turns) | `tools.py` | `runner.py` |
| | Human approval for write tools | `tools.py` (`Approver`), `approvals.py` | `permissions.py`, `approvals.py` |
| | Subagents | | `subagents.py`, `.claude/agents/` |
| | Plan, approve, execute, review; parallel fan-out | | `workflows.py` |
| | Sessions: resume, fork, rewind, interrupt | | `sessions.py` |
| | Loop and sandbox hosted by Anthropic (Managed Agents) | `hosted.py` | |
| | Memory between sessions | `memory.py` | |
| Prompt and Context Engineering (15%) | Structured prompts, few-shot, untrusted data tags | `common/prompts.py` | `subagents.py` |
| | Whole documents or retrieval, "not found", checked quotes | `retrieval.py` | |
| | Prompt caching (markers, layers, TTL, hit report) | `caching.py` | |
| | Token counting, history trimming, compaction, paging | `context.py` | |
| Model Selection and Optimization (12%) | Model catalog, selection by task, cost estimate, budget | `common/models.py` | `options.py` (`model`, `effort`, `max_budget_usd`) |
| | Usage and cost ledger, spending cap | `common/usage.py` | `runner.py` (`cost_usd`), `options.py` (`max_budget_usd`) |
| | Fewer tokens: what a chat sends at the start, tools on demand, lean mode | | `tokens.py`, `claude_code.py` (`session_settings`) |
| Eval, Testing, and Debugging (10%) | Code graders, model grader, repeats, model comparison | `evals/` | `evals/adapters.py` |
| | Coding tasks with hidden tests in a sandbox, normal and lean chat compared | | `evals/coding.py` |
| | Judge calibration, saved baseline, diagnosis of broken runs | `evals/calibration.py`, `evals/runner.py`, `evals/diagnosis.py` | |
| | Offline tests with a mock and a fake `query` | `tests/messages_api/` | `tests/agent_sdk/` |
| Tools and MCP (10%) | Tool schemas from Pydantic, validation, errors as results | `tools.py` | `tools.py` (in-process MCP, annotations) |
| | External MCP servers, allowed tool names | | `mcp_servers.py` |
| | Building an MCP server: tools, resource, prompt (stdio) | | `stdio_server.py` |
| | The same server over HTTP with a token, Host and Origin checks | | `http_server.py` |
| Claude Code (8%) | Plugin, marketplace, how to choose a mechanism | | `plugins/lab-tools/` |
| | Project agents, rules, skill, command, CLAUDE.md, `setting_sources` | | `.claude/`, `options.py` |
| | Behave like the `claude` command: preset prompt, own settings, permission questions, plans | | `claude_code.py`, `sessions.py` |
| | Hooks (PreToolUse guard, PostToolUse audit, Stop for a required step) | | `hooks.py`, `.claude/hooks/` |
| | Permission modes, allow/deny, `can_use_tool` | | `permissions.py`, `policy.py` |
| Security and Safety (8%) | Redaction, untrusted data, truncation | `common/safety.py` | `hooks.py`, `permissions.py` |
| | Safe arithmetic instead of `eval` | `demo_tools.py` | |
| | Secret handling: `.env` 600, masked, API key blanked for SDK | `credentials.py` | `options.py` |

## What was run live

The Agent SDK module was run live with Haiku on 2026-12-26: chat, session fork, subagents, the secrets hook, the plan-execute-review workflow, the MCP server and the smoke evals. Rewinding files, parallel fan-out and the AwaitDecision search were not, and neither were the later additions: the Stop hook in the workflow and the guard hook inside Claude Code. On 2026-12-27 `sdk chat` and `sdk ask` were run live with Haiku in a terminal: permissions, saved rules, a plan, a question from Claude, slash commands, `!`, `/resume`, Esc, mode changes and a background task. The HTTP MCP server and the key proxy were started on a local port on 2026-12-27 and called with and without a token. On 2027-01-02 `evals --coding` was run live: all three tasks passed in the normal and in the lean chat.

The Messages API module has only run against the mock, because no `ANTHROPIC_API_KEY` was available. Managed Agents, search results and raw stream events were tested with the real SDK over a fake network. Token counts, cache hits, memory, the judge calibration, web search, file uploads, refusal fallback and batch timing are simulated, so run `claude-lab messages ask`, `web`, `document`, `search`, `batch` and `evals --calibrate-judge` once with a key before relying on them.
