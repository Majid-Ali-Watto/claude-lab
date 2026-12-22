# Project rules for agents working in claude-lab

- Code lives in `src/claude_lab/`: `messages_api/` (raw API), `agent_sdk/` (Agent SDK), `evals/` (scoring), `common/` (shared).
- Never read or print `.env`; it holds the API key and the Claude token.
- Run `make check` (ruff and pytest) before saying a change is done.
- Tests must not call the network: use `MockAnthropic` or a fake `query_fn`.
