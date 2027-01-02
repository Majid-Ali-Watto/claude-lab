# `make help` lists every target. Pass the message with Q="...", for example: make sdk-ask Q="what does cli.py do?"
# The sdk-* and messages-* targets set LAB_FEATURE themselves, so .env does not need editing.

unexport VIRTUAL_ENV  # another project's venv in the shell makes uv warn

LAB = uv run claude-lab
SDK = env LAB_FEATURE=sdk $(LAB)
MSG = env LAB_FEATURE=messages_api $(LAB)

# Fail with a hint when a target needs Q.
need_q = @test -n "$$Q" || { echo 'Missing message. Use: make $@ Q="your message"'; exit 2; }

.DEFAULT_GOAL := help
.PHONY: menu help install link update lint format test check build info model mode sync-token sync-awaitdecision-token \
        sdk-ask sdk-chat sdk-subagents sdk-decisions sdk-workflow sessions mcp-server mcp-server-http \
        messages-ask messages-chat messages-stream messages-extract messages-tools messages-cache \
        messages-web messages-document messages-batch messages-search messages-remember messages-hosted \
        evals evals-sdk judge traces proxy

help: ## show this list
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-26s %s\n", $$1, $$2}'

menu: ## open the interactive prompt (also: claude-lab with no arguments)
	$(LAB)

# ---- setup and checks
install: ## install dependencies
	uv sync

CONFIG = $(or $(XDG_CONFIG_HOME),$(HOME)/.config)/claude-lab

link: ## install a copy as `claude-lab`, for every folder; again after changing the code
	uv export -q --no-dev --no-emit-project --no-hashes -o .venv/locked.txt
	uv tool install -q --python "$$(cat .python-version)" --force --reinstall --constraints .venv/locked.txt .
	@mkdir -p -m 700 $(CONFIG)
	@[ -f $(CONFIG)/.env ] || [ ! -f .env ] || install -m 600 .env $(CONFIG)/.env
	cd / && "$$(uv tool dir --bin)/claude-lab" link-claude

update: ## the newest Claude Code for this checkout, with its Agent SDK
	$(LAB) update

lint: ## ruff (rules and formatting) and mypy
	uv run ruff check src tests
	uv run ruff format --check src tests
	uv run mypy

format: ## let ruff rewrite the code
	uv run ruff check --fix src tests
	uv run ruff format src tests

build: ## wheel and source archive in dist/
	uv build

test: ## offline tests (no network, no key)
	uv run pytest -q

check: lint test ## lint + tests

info: ## show the active feature, model, mode, key and token state
	$(LAB) info

model: ## pick the default model from a list (or: make model M=opus)
	$(LAB) model $(M)

mode: ## pick what needs your approval (or: make mode M=edit)
	$(LAB) mode $(M)

sync-token: ## copy the Claude login token into .env (for the SDK)
	$(LAB) sync-token

sync-awaitdecision-token: ## copy the AwaitDecision token into .env (for sdk-decisions)
	$(LAB) sync-awaitdecision-token

# ---- Agent SDK (uses your Claude subscription)
sdk-ask: ## one question to an agent:  Q="..."
	$(need_q)
	$(SDK) sdk ask "$$Q"

sdk-chat: ## chat with an agent, context kept
	$(SDK) sdk chat

sdk-subagents: ## the agent delegates to researcher + reviewer:  Q="..."
	$(need_q)
	$(SDK) sdk subagents "$$Q"

sdk-decisions: ## the agent searches AwaitDecision:  Q="..."
	$(need_q)
	$(SDK) sdk decisions "$$Q"

sdk-workflow: ## plan, your approval, execute, review:  Q="goal"
	$(need_q)
	$(SDK) sdk workflow "$$Q"

sessions: ## agent sessions of this folder (continue with: claude-lab --resume ID)
	$(LAB) sessions

mcp-server: ## serve the lab's tools over MCP (stdio), for an MCP client to start
	@$(LAB) mcp-server

mcp-server-http: ## the same over HTTP on 127.0.0.1:8765 (set LAB_MCP_TOKEN)
	$(LAB) mcp-server --http

evals-sdk: ## smoke evals against the Agent SDK
	$(SDK) evals

# ---- Messages API (mock unless ANTHROPIC_API_KEY is set)
messages-ask: ## one question:  Q="..."
	$(need_q)
	$(MSG) messages ask "$$Q"

messages-chat: ## chat, history kept
	$(MSG) messages chat

messages-stream: ## streamed answer:  Q="..."
	$(need_q)
	$(MSG) messages stream "$$Q"

messages-extract: ## ticket text -> validated JSON:  Q="..."
	$(need_q)
	$(MSG) messages extract "$$Q"

messages-tools: ## tool-use loop (calculator, notes):  Q="..."
	$(need_q)
	$(MSG) messages tools "$$Q"

messages-cache: ## prompt caching demo:  Q="some text"
	$(need_q)
	$(MSG) messages cache "$$Q"

messages-web: ## answer from the web with sources:  Q="..."
	$(need_q)
	$(MSG) messages web "$$Q"

messages-document: ## ask about a file, with citations:  F=report.pdf Q="..."
	$(need_q)
	$(MSG) messages document "$$Q" --file "$(F)"

messages-batch: ## half-price batch, one prompt on each line:  F=prompts.txt
	$(MSG) messages batch --file "$(F)"

messages-search: ## answer from text files, or "not found":  F=notes.md Q="..."
	$(need_q)
	$(MSG) messages search "$$Q" --file "$(F)"

messages-remember: ## a chat turn with notes kept between sessions:  Q="..."
	$(need_q)
	$(MSG) messages remember "$$Q"

messages-hosted: ## a task for Claude Managed Agents (real key only, billed):  Q="..."
	$(need_q)
	$(MSG) messages hosted "$$Q"

evals: ## smoke evals against the Messages API
	$(MSG) evals

judge: ## how well does the model judge agree with people?
	$(MSG) evals --calibrate-judge

traces: ## diagnose the broken sample runs
	$(LAB) traces

proxy: ## a server that keeps the API key away from the browser (set LAB_PROXY_TOKEN)
	$(MSG) proxy
