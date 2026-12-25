# `make help` lists every target. Pass the message with Q="...", for example: make sdk-ask Q="what does cli.py do?"
# The sdk-* and messages-* targets set LAB_FEATURE themselves, so .env does not need editing.

unexport VIRTUAL_ENV  # another project's venv in the shell makes uv warn

LAB = uv run claude-lab
SDK = env LAB_FEATURE=sdk $(LAB)
MSG = env LAB_FEATURE=messages_api $(LAB)

# Fail with a hint when a target needs Q.
need_q = @test -n "$$Q" || { echo 'Missing message. Use: make $@ Q="your message"'; exit 2; }

.DEFAULT_GOAL := help
.PHONY: menu help install lint test check info model mode sync-token sync-awaitdecision-token \
        sdk-ask sdk-chat sdk-subagents sdk-decisions \
        messages-ask messages-chat messages-stream messages-extract messages-tools messages-cache \
        evals evals-sdk

help: ## show this list
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-26s %s\n", $$1, $$2}'

menu: ## pick what to run from a list (also: claude-lab with no arguments)
	$(LAB)

# ---- setup and checks
install: ## install dependencies
	uv sync

lint: ## ruff
	uv run ruff check src tests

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

evals: ## smoke evals against the Messages API
	$(MSG) evals
