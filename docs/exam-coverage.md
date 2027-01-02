# Exam coverage: every CCDV-F skill and topic, with the code

This page checks Claude Lab against the 24 skills of Anthropic's official exam guide (version 1.1, effective December 7, 2026) and the topics of the study guide in the `ccdvf-practice-exams` project. Links go to the line where the code starts. [ccdv-f-topics.md](ccdv-f-topics.md) is the shorter map by file.

**Result: 23 of 24 skills are covered and 1 is partly covered.** That is not the same as knowing everything in them: read [what is missing](#what-is-missing). The ratings are a judgment made by reading the code on 2026-12-27, not an official score.

- **Covered**: the lab has working, tested code for the main parts of the skill.
- **Partial**: some of it is there, and the last column says what is not.

## The 24 exam skills

| Skill | Status | Where it is in the code | Not in the lab |
|---|---|---|---|
| **1. Agents and Workflows (17%)** | | | |
| 1.1 Architecture and runtime selection | Covered | Fixed workflow: [`plan_execute_review`](../src/claude_lab/agent_sdk/workflows.py#L38). Open agent loop: [`run_tool_loop`](../src/claude_lab/messages_api/tools.py#L107). Orchestrator and subagents: [`ORCHESTRATOR_PROMPT`](../src/claude_lab/agent_sdk/subagents.py#L39), hosted by Anthropic (Managed Agents): [`run`](../src/claude_lab/messages_api/hosted.py#L69) | The hosted agent has only run against a fake network |
| 1.2 Agent SDK construction and hooks | Covered | [`build_options`](../src/claude_lab/agent_sdk/options.py#L83), [`guard_tools`](../src/claude_lab/agent_sdk/hooks.py#L27) (PreToolUse), [`AuditLog`](../src/claude_lab/agent_sdk/hooks.py#L35) (PostToolUse), own loop: [`run_tool_loop`](../src/claude_lab/messages_api/tools.py#L107), a required step (Stop): [`RequireTests`](../src/claude_lab/agent_sdk/hooks.py#L70) | |
| 1.3 Agent pattern diagnosis | Covered | The patterns: turn limit [`LoopLimitError`](../src/claude_lab/messages_api/tools.py#L195), isolation [`RESEARCHER`](../src/claude_lab/agent_sdk/subagents.py#L15), context [`compact`](../src/claude_lab/messages_api/context.py#L67), memory between sessions [`memory_tool`](../src/claude_lab/messages_api/memory.py#L43), broken traces with a diagnosis [`diagnose`](../src/claude_lab/evals/diagnosis.py#L34) | |
| **2. Applications and Integration (20%)** | | | |
| 2.1 Messages API mechanics | Covered | History and stop reasons [`Assistant`](../src/claude_lab/messages_api/basic.py#L48), tools [`run_tool_loop`](../src/claude_lab/messages_api/tools.py#L107), streaming [`stream_reply`](../src/claude_lab/messages_api/streaming.py#L27), vision [`image_block`](../src/claude_lab/messages_api/multimodal.py#L44), thinking effort [`request`](../src/claude_lab/messages_api/basic.py#L67), caching [`cached_system`](../src/claude_lab/messages_api/caching.py#L29), structured output [`extract_json_schema`](../src/claude_lab/messages_api/structured.py#L72), batches [`run_batch`](../src/claude_lab/messages_api/batches.py#L104), raw stream events [`read_events`](../src/claude_lab/messages_api/streaming.py#L76) | |
| 2.2 Application boundary and surface behavior | Partial | What crosses the boundary: [`wrap_untrusted`](../src/claude_lab/common/safety.py#L25), [`redact`](../src/claude_lab/common/safety.py#L18), [`_media_type`](../src/claude_lab/messages_api/multimodal.py#L73). Sessions: [`Conversation`](../src/claude_lab/agent_sdk/sessions.py#L55), what a browser may decide: [`build_app`](../src/claude_lab/messages_api/key_proxy.py#L58) | How the same instructions behave on different surfaces (API, Claude Code, claude.ai) |
| 2.3 Configuration and SDLC integration | Covered | [CLAUDE.md](../.claude/CLAUDE.md), which settings load: [`setting_sources`](../src/claude_lab/agent_sdk/options.py#L42), fixed model IDs: [`CATALOG`](../src/claude_lab/common/models.py#L52), CI: [test.yml](../.github/workflows/test.yml), [settings.json](../.claude/settings.json), prompt versions [`load_prompt`](../src/claude_lab/common/prompts.py#L60), Claude as a CI step: [claude-review.yml](../.github/workflows/claude-review.yml) | Plugin dependencies; the CI step has not run yet |
| 2.4 Integration resilience | Covered | Error classes [`classify`](../src/claude_lab/messages_api/resilience.py#L29), `retry-after` and backoff [`RetryPolicy`](../src/claude_lab/messages_api/resilience.py#L56), fallback model [`call_with_fallback`](../src/claude_lab/messages_api/resilience.py#L100), broken streams [`stream_reply`](../src/claude_lab/messages_api/streaming.py#L27), Files API [`uploaded`](../src/claude_lab/messages_api/multimodal.py#L98) | |
| **3. Claude Code (8%)** | | | |
| 3.1 Claude Code operation | Covered | Sessions [`resume_config`](../src/claude_lab/agent_sdk/sessions.py#L370), permission modes [`permission_mode`](../src/claude_lab/agent_sdk/options.py#L29), headless streaming [`stream_agent`](../src/claude_lab/agent_sdk/runner.py#L241), [CLAUDE.md](../.claude/CLAUDE.md), [settings.json](../.claude/settings.json), `claude -p` in [claude-review.yml](../.github/workflows/claude-review.yml), an SDK run that works like `claude`: [`claude_code_config`](../src/claude_lab/agent_sdk/claude_code.py#L32) | The order of precedence of CLAUDE.md files |
| 3.2 Claude Code customization and extension | Covered | [Skill](../.claude/skills/summarize-diff/SKILL.md), [slash command](../.claude/commands/review.md), [subagent](../.claude/agents/decision-researcher.md), hooks in Python: [`default_hooks`](../src/claude_lab/agent_sdk/hooks.py#L101), hooks in [settings.json](../.claude/settings.json) with [guard.py](../.claude/hooks/guard.py), [rules file](../.claude/rules/tests.md), [plugin](../plugins/lab-tools/.claude-plugin/plugin.json) and [marketplace](../.claude-plugin/marketplace.json) | |
| **4. Eval, Testing, and Debugging (10%)** | | | |
| 4.1 Evaluation design | Covered | Code graders [`contains`](../src/claude_lab/evals/graders.py#L38), model as judge [`judged_by_model`](../src/claude_lab/evals/graders.py#L88), judge against labels from people [`calibrate`](../src/claude_lab/evals/calibration.py#L109), repeats [`run_evals`](../src/claude_lab/evals/runner.py#L68), saved baseline [`compare_with_baseline`](../src/claude_lab/evals/runner.py#L98), golden set of 12 cases [golden.jsonl](../src/claude_lab/evals/datasets/golden.jsonl), coding tasks with hidden tests [`run_tasks`](../src/claude_lab/evals/coding.py#L158) | Real labels: the 12 in [judge_labels.jsonl](../src/claude_lab/evals/datasets/judge_labels.jsonl) are examples written for the lab |
| 4.2 Failure-mode diagnosis | Covered | Integration or model? Stop reasons [`refused`](../src/claude_lab/messages_api/basic.py#L39) and [`UNUSABLE_STOPS`](../src/claude_lab/messages_api/structured.py#L29), API errors with the request ID [`call_with_retry`](../src/claude_lab/messages_api/resilience.py#L74), agent failures [`raise_for_error`](../src/claude_lab/agent_sdk/runner.py#L59), six sample traces and the layer to blame [`diagnose`](../src/claude_lab/evals/diagnosis.py#L34) | Sample traces of context loss and format drift |
| **5. Model Selection and Optimization (12%)** | | | |
| 5.1 Generation mechanics and model options | Covered | Token counts [`count_tokens`](../src/claude_lab/messages_api/context.py#L18), effort [`request`](../src/claude_lab/messages_api/basic.py#L67), varying output: repeats in [`run_evals`](../src/claude_lab/evals/runner.py#L68) | Sampling parameters (current models reject non-default values) |
| 5.2 Model tier selection and release planning | Covered | [`select_model`](../src/claude_lab/common/models.py#L91), two models on the same cases: [`compare`](../src/claude_lab/evals/runner.py#L83), regression check before a new release [`compare_with_baseline`](../src/claude_lab/evals/runner.py#L98) | |
| 5.3 Cost diagnosis and optimization | Covered | Cost per call [`estimate_cost`](../src/claude_lab/common/models.py#L132), ledger and cap [`UsageLedger`](../src/claude_lab/common/usage.py#L67), one breakpoint [`cached_system`](../src/claude_lab/messages_api/caching.py#L29), rolling breakpoint [`cache_control`](../src/claude_lab/messages_api/tools.py#L149), savings [`cache_report`](../src/claude_lab/messages_api/caching.py#L82), batch limit [`worst_case_usd`](../src/claude_lab/messages_api/batches.py#L39), layered breakpoints [`layered_request`](../src/claude_lab/messages_api/caching.py#L36), what an agent chat sends before its first message [`measure`](../src/claude_lab/agent_sdk/tokens.py#L16), tools on demand and lean mode [`session_settings`](../src/claude_lab/agent_sdk/claude_code.py#L81) | |
| **6. Prompt and Context Engineering (15%)** | | | |
| 6.1 Context management for long sessions | Covered | Compaction [`compact`](../src/claude_lab/messages_api/context.py#L67), trimming [`fit_history`](../src/claude_lab/messages_api/context.py#L58), shorter tool output [`truncate_middle`](../src/claude_lab/common/safety.py#L34), paging [`paginate`](../src/claude_lab/messages_api/context.py#L111), automatic in the chat [`shorten`](../src/claude_lab/chat.py#L489) | |
| 6.2 Prompt revision | Covered | Sections and examples [`SystemPrompt`](../src/claude_lab/common/prompts.py#L19), a real prompt [`TRIAGE_PROMPT`](../src/claude_lab/common/prompts.py#L45), a failing version [triage_v1](../src/claude_lab/prompts/triage_v1.md), its revision [triage_v2](../src/claude_lab/prompts/triage_v2.md) and the cases that compare them [triage.jsonl](../src/claude_lab/evals/datasets/triage.jsonl) | The result with a real model: the test uses a stand-in |
| 6.3 Structured output and defensive parsing | Covered | Schema [`extract_json_schema`](../src/claude_lab/messages_api/structured.py#L72), strict tool [`extract_with_tool`](../src/claude_lab/messages_api/structured.py#L103), retry with the error [`_extract`](../src/claude_lab/messages_api/structured.py#L39), free text [`parse_json_text`](../src/claude_lab/messages_api/structured.py#L149), agent [`parse_result`](../src/claude_lab/agent_sdk/structured.py#L13) | |
| 6.4 Grounding and source citation | Covered | "Say so if it does not contain the answer" [`ask_about_document`](../src/claude_lab/messages_api/caching.py#L92), citations [`citations`](../src/claude_lab/messages_api/multimodal.py#L114), web sources [`sources`](../src/claude_lab/messages_api/server_tools.py#L39), all text or only the matching passages [`choose_mode`](../src/claude_lab/messages_api/retrieval.py#L50), keyword search [`search`](../src/claude_lab/messages_api/retrieval.py#L76), "not found" [`found`](../src/claude_lab/messages_api/retrieval.py#L46), checked quotes [`quote_is_real`](../src/claude_lab/messages_api/retrieval.py#L146) | Semantic search with embeddings |
| **7. Security and Safety (8%)** | | | |
| 7.1 Prompt injection and jailbreak defense | Covered | Labelled data [`wrap_untrusted`](../src/claude_lab/common/safety.py#L25), protected judge [`judged_by_model`](../src/claude_lab/evals/graders.py#L88), allowed domains [`web_search`](../src/claude_lab/messages_api/server_tools.py#L12), an injection case in [smoke.jsonl](../src/claude_lab/evals/datasets/smoke.jsonl) | |
| 7.2 Deterministic guardrails and least privilege | Covered | Hook [`guard_tools`](../src/claude_lab/agent_sdk/hooks.py#L27), rules [`dangerous_bash_reason`](../src/claude_lab/agent_sdk/policy.py#L38), permissions [`PermissionPolicy`](../src/claude_lab/agent_sdk/permissions.py#L22), approval [`Approvals`](../src/claude_lab/approvals.py#L51), read-only subagent [`RESEARCHER`](../src/claude_lab/agent_sdk/subagents.py#L15) | |
| 7.3 API key and credential handling | Covered | Owner-only `.env` [`upsert_env_var`](../src/claude_lab/credentials.py#L52), masking [`mask`](../src/claude_lab/common/safety.py#L13), no token in process arguments [`http_server`](../src/claude_lab/agent_sdk/mcp_servers.py#L18), [secret scan](../.github/workflows/full-secret-scan.yml), a proxy that keeps the key on the server, with notes on workspaces and rotation: [`build_app`](../src/claude_lab/messages_api/key_proxy.py#L58) | |
| **8. Tools and MCP (10%)** | | | |
| 8.1 Tool design and response shaping | Covered | Schema from Pydantic [`Tool`](../src/claude_lab/messages_api/tools.py#L29), errors the model can use [`execute`](../src/claude_lab/messages_api/tools.py#L78), approval [`approve_with`](../src/claude_lab/messages_api/tools.py#L58), server-side tools [`code_execution`](../src/claude_lab/messages_api/server_tools.py#L30) | |
| 8.2 MCP server development and integration | Covered | Own stdio server with tools, a resource and a prompt [`build_server`](../src/claude_lab/agent_sdk/stdio_server.py#L26), HTTP client with a token [`http_server`](../src/claude_lab/agent_sdk/mcp_servers.py#L18), own HTTP server with a token [`build_http_server`](../src/claude_lab/agent_sdk/http_server.py#L39) | A real sign-in service (OAuth): the server uses one shared token |
| 8.3 Capability mechanism selection | Covered | One of each to compare: custom tool [`build_demo_tools`](../src/claude_lab/messages_api/demo_tools.py#L56), in-process MCP [`lab_server`](../src/claude_lab/agent_sdk/tools.py#L58), MCP server [`build_server`](../src/claude_lab/agent_sdk/stdio_server.py#L26), [Skill](../.claude/skills/summarize-diff/SKILL.md), how to choose: [pick-mechanism](../plugins/lab-tools/skills/pick-mechanism/SKILL.md) | |

## The study guide's topics

| Topic | Status | Code |
|---|---|---|
| **Applications and Integration** | | |
| Headless CLI and stream-json | Covered | `claude -p` in [claude-review.yml](../.github/workflows/claude-review.yml), stream through the SDK: [`stream_agent`](../src/claude_lab/agent_sdk/runner.py#L241) |
| Authentication with Claude | Covered | [`get_client`](../src/claude_lab/messages_api/client.py#L16), [`sdk_env`](../src/claude_lab/agent_sdk/options.py#L74), [`sync_token`](../src/claude_lab/credentials.py#L79) |
| Process control and timeouts | Partial | Interrupt [`interrupt`](../src/claude_lab/agent_sdk/sessions.py#L334), batch timeout [`wait`](../src/claude_lab/messages_api/batches.py#L61); no timeout for one agent run |
| Multimodal input | Covered | [`file_block`](../src/claude_lab/messages_api/multimodal.py#L83) |
| Structured output | Covered | [`_extract`](../src/claude_lab/messages_api/structured.py#L39), [`output_format_for`](../src/claude_lab/agent_sdk/structured.py#L9) |
| MCP transports | Covered | stdio [`build_server`](../src/claude_lab/agent_sdk/stdio_server.py#L26), HTTP server [`serve`](../src/claude_lab/agent_sdk/http_server.py#L68), HTTP client [`http_server`](../src/claude_lab/agent_sdk/mcp_servers.py#L18) |
| Connecting a server or editor to Claude | Covered | [README](../README.md#use-the-labs-tools-from-claude-code), [`cmd_mcp_server`](../src/claude_lab/cli.py#L666) |
| Direct Messages API calls | Covered | [`Assistant`](../src/claude_lab/messages_api/basic.py#L48) |
| Server tools | Covered | [`web_search`](../src/claude_lab/messages_api/server_tools.py#L12), [`web_fetch`](../src/claude_lab/messages_api/server_tools.py#L18), [`code_execution`](../src/claude_lab/messages_api/server_tools.py#L30) (no command uses code execution) |
| Files API and citations | Covered | [`uploaded`](../src/claude_lab/messages_api/multimodal.py#L98), [`citations`](../src/claude_lab/messages_api/multimodal.py#L114) |
| Message Batches | Covered | [`run_batch`](../src/claude_lab/messages_api/batches.py#L104) |
| One REST API behind every SDK | Missing | |
| Async calls | Partial | Agent SDK only: [`fan_out`](../src/claude_lab/agent_sdk/workflows.py#L87); no `AsyncAnthropic` |
| SSE or WebSocket | Partial | SSE events [`read_events`](../src/claude_lab/messages_api/streaming.py#L76); no comparison |
| Claude on Google Cloud (Vertex AI) | Missing | |
| From a business need to a testable spec | Missing | |
| **Agents and Workflows** | | |
| Agentic loop with tools | Covered | [`run_tool_loop`](../src/claude_lab/messages_api/tools.py#L107) |
| Sessions, resume and fork | Covered | [`resume_config`](../src/claude_lab/agent_sdk/sessions.py#L370), [`fork_at`](../src/claude_lab/agent_sdk/sessions.py#L404) |
| Checkpoints and rewind | Covered | [`rewind_files`](../src/claude_lab/agent_sdk/sessions.py#L362) (library only, not run live) |
| Subagents and background agents | Partial | [`LAB_AGENTS`](../src/claude_lab/agent_sdk/subagents.py#L37), reports of background tasks in the chat: [`between_turns`](../src/claude_lab/agent_sdk/sessions.py#L300) |
| Multi-step and review workflows | Covered | [`plan_execute_review`](../src/claude_lab/agent_sdk/workflows.py#L38) |
| Human approval and elicitation | Partial | Approval [`Approvals`](../src/claude_lab/approvals.py#L51), permissions, questions and plans [`PermissionPrompt`](../src/claude_lab/agent_sdk/claude_code.py#L149); no MCP elicitation |
| Parallel runs and usage-limit handoff | Partial | Parallel runs [`fan_out`](../src/claude_lab/agent_sdk/workflows.py#L87); no handoff |
| Parallel tool calls and agent fan-out | Covered | [`_run_batch`](../src/claude_lab/messages_api/tools.py#L201), [`fan_out`](../src/claude_lab/agent_sdk/workflows.py#L87) |
| Single prompt or streaming input | Covered | [`_as_stream`](../src/claude_lab/agent_sdk/runner.py#L107) |
| Agent frameworks compared | Missing | |
| **Prompt and Context Engineering** | | |
| Prompt design | Covered | [`SystemPrompt`](../src/claude_lab/common/prompts.py#L19) |
| Server instructions and tool descriptions | Covered | [`build_server`](../src/claude_lab/agent_sdk/stdio_server.py#L26), [`get_ticket`](../src/claude_lab/agent_sdk/tools.py#L34) |
| Context budget, paging and truncation | Covered | [`paginate`](../src/claude_lab/messages_api/context.py#L111), [`truncate_middle`](../src/claude_lab/common/safety.py#L34) |
| Project memory (CLAUDE.md) | Covered | [CLAUDE.md](../.claude/CLAUDE.md) |
| Prompt caching and compaction | Covered | [`cached_system`](../src/claude_lab/messages_api/caching.py#L29), [`compact`](../src/claude_lab/messages_api/context.py#L67), [`layered_request`](../src/claude_lab/messages_api/caching.py#L36) |
| Token counting and history trimming | Covered | [`count_tokens`](../src/claude_lab/messages_api/context.py#L18), [`fit_history`](../src/claude_lab/messages_api/context.py#L58) |
| **Model Selection and Optimization** | | |
| Model and effort selection | Covered | [`select_model`](../src/claude_lab/common/models.py#L91), [`request`](../src/claude_lab/messages_api/basic.py#L67) |
| Sampling and why output varies | Partial | Repeats only: [`run_evals`](../src/claude_lab/evals/runner.py#L68) |
| Fallback model | Covered | [`call_with_fallback`](../src/claude_lab/messages_api/resilience.py#L100), [`fallback_model`](../src/claude_lab/agent_sdk/options.py#L33) |
| Token usage and cost control | Covered | [`CallUsage`](../src/claude_lab/common/usage.py#L14), [`estimate_cost`](../src/claude_lab/common/models.py#L132), [`measure`](../src/claude_lab/agent_sdk/tokens.py#L16) |
| Rate limits | Covered | [`classify`](../src/claude_lab/messages_api/resilience.py#L29), [`retry_after_seconds`](../src/claude_lab/messages_api/resilience.py#L45) |
| Spending cap across calls and workflow steps | Covered | [`check_budget`](../src/claude_lab/common/usage.py#L76), [`_run_workflow`](../src/claude_lab/cli.py#L613), [`sdk_responder`](../src/claude_lab/evals/adapters.py#L30), [`worst_case_usd`](../src/claude_lab/messages_api/batches.py#L39) |
| **Eval, Testing, and Debugging** | | |
| Automated tests and CI | Covered | [tests](../tests), [test.yml](../.github/workflows/test.yml), the mock [`MockAnthropic`](../src/claude_lab/messages_api/mock.py#L280) |
| Error handling and debugging | Covered | [`call_with_retry`](../src/claude_lab/messages_api/resilience.py#L74), [`sdk_errors`](../src/claude_lab/agent_sdk/runner.py#L229) |
| Output checks and dry runs | Partial | Output checks [`is_valid`](../src/claude_lab/evals/graders.py#L62); no dry run |
| Evals with code and model graders, model comparison | Covered | [`judged_by_model`](../src/claude_lab/evals/graders.py#L88), [`compare`](../src/claude_lab/evals/runner.py#L83) (library only, no command), two agent setups on the same tasks [`run_tasks`](../src/claude_lab/evals/coding.py#L158) (`evals --coding`) |
| **Tools and MCP** | | |
| Building an MCP server with tools and annotations | Covered | [`create_ticket`](../src/claude_lab/agent_sdk/stdio_server.py#L46) |
| MCP resources and prompts | Covered | [`tickets`](../src/claude_lab/agent_sdk/stdio_server.py#L50), [`triage`](../src/claude_lab/agent_sdk/stdio_server.py#L54) |
| Using and managing tools and MCP servers | Covered | [`allowed_tools`](../src/claude_lab/agent_sdk/mcp_servers.py#L36) |
| Custom tools with validated input, in-process MCP tools | Covered | [`ToolRegistry`](../src/claude_lab/messages_api/tools.py#L63), [`lab_server`](../src/claude_lab/agent_sdk/tools.py#L58) |
| **Claude Code** | | |
| Skills | Covered | [summarize-diff](../.claude/skills/summarize-diff/SKILL.md), [pick-mechanism](../plugins/lab-tools/skills/pick-mechanism/SKILL.md) |
| Plugins and marketplaces | Covered | [lab-tools](../plugins/lab-tools/.claude-plugin/plugin.json), [marketplace.json](../.claude-plugin/marketplace.json) |
| Plugin dependencies | Missing | |
| Hooks | Covered | [`default_hooks`](../src/claude_lab/agent_sdk/hooks.py#L101), [`RequireTests`](../src/claude_lab/agent_sdk/hooks.py#L70), [settings.json](../.claude/settings.json) |
| Slash commands | Covered | [review](../.claude/commands/review.md) |
| Permission modes and restricted mode | Covered | [`Mode`](../src/claude_lab/approvals.py#L10), [`permission_mode`](../src/claude_lab/agent_sdk/options.py#L29) |
| Auto mode | Partial | Can be chosen, not explained: [`PERMISSION_MODES`](../src/claude_lab/approvals.py#L29) |
| **Security and Safety** | | |
| Tokens and authentication for MCP | Covered | Server [`SharedToken`](../src/claude_lab/agent_sdk/http_server.py#L26), client [`http_server`](../src/claude_lab/agent_sdk/mcp_servers.py#L18) |
| Host and Origin checks, rate limits | Covered | [`TransportSecuritySettings(`](../src/claude_lab/agent_sdk/http_server.py#L61), [`RateLimit`](../src/claude_lab/messages_api/key_proxy.py#L41) |
| Read-only enforcement and allowlists | Covered | [`PermissionPolicy`](../src/claude_lab/agent_sdk/permissions.py#L22), [`AWAITDECISION_READ_TOOLS`](../src/claude_lab/agent_sdk/mcp_servers.py#L9) |
| Untrusted data labelled as data | Covered | [`wrap_untrusted`](../src/claude_lab/common/safety.py#L25) |
| Trust boundaries and sandboxing | Partial | Limits [`is_within`](../src/claude_lab/agent_sdk/policy.py#L62); no OS sandbox |
| Secret handling | Covered | [`redact`](../src/claude_lab/common/safety.py#L18), [`upsert_env_var`](../src/claude_lab/credentials.py#L52) |
| Refusals and server-side fallback | Covered | [`prepare`](../src/claude_lab/messages_api/client.py#L28) |

## What is missing

Learn these from the study guide:

1. **Applications (20%)**: how the same instructions behave on different surfaces (skill 2.2), the REST API behind the SDKs, `AsyncAnthropic`, WebSocket, Claude on Google Cloud, from a business need to a testable spec.
2. **Agents (17%)**: a comparison of agent frameworks, MCP elicitation, handoff at a usage limit.
3. **Evals (10%)**: dry runs. For judge calibration, replace the 12 sample labels with 50 or more of your own.
4. **Claude Code (8%)**: plugin dependencies, how auto mode decides, the order of precedence of CLAUDE.md files.
5. **Security (8%)**: an OS sandbox.

Working code is not the same as a real run: the Messages API side has only run against the mock, see [what was run live](ccdv-f-topics.md#what-was-run-live).
