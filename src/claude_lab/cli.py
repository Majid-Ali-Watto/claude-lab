"""Command line: `claude-lab --help`. Each command runs one topic of the lab."""

import argparse
import asyncio
import os
import shutil
import sys
import time
from pathlib import Path

import anthropic
from pydantic import BaseModel

from claude_lab.approvals import Approvals, Mode
from claude_lab.common.models import DEFAULT_MAX_TOKENS, resolve_model
from claude_lab.common.prompts import TRIAGE_PROMPT
from claude_lab.common.safety import mask, redact, wrap_untrusted
from claude_lab.common.usage import CallUsage, UsageLedger
from claude_lab.config import Feature, get_settings
from claude_lab.credentials import sync_awaitdecision_token, sync_token, upsert_env_var
from claude_lab.errors import LabError
from claude_lab.progress import Progress
from claude_lab.ui import (
    MODE_OPTIONS,
    MODEL_OPTIONS,
    ChatStatus,
    ask_approval,
    is_tty,
    pick,
    show_answer,
    show_json,
    show_table,
)

ROOT = Path(__file__).resolve().parents[2]


class Ticket(BaseModel):
    category: str
    priority: int
    summary: str


def cmd_info(_: argparse.Namespace) -> None:
    s = get_settings()
    show_table(
        "claude-lab",
        [
            ("LAB_FEATURE", s.lab_feature.value),
            ("Model", f"{resolve_model(s.lab_model)} (change: claude-lab model)"),
            ("Mode", f"{s.lab_mode}, {s.lab_mode.about} (change: claude-lab mode)"),
            ("Messages API", "mock (no ANTHROPIC_API_KEY)" if s.use_mock else "real, key " + mask(s.api_key)),
            ("SDK token", mask(s.sdk_token) if s.sdk_token else "not set (run: make sync-token)"),
            ("claude CLI", shutil.which("claude") or "not found"),
        ],
    )


def _save_default(key: str, value: str) -> None:
    upsert_env_var(ROOT / ".env", key, value)
    os.environ[key] = value  # the menu keeps running, maybe from another folder than the one with .env
    get_settings.cache_clear()


def cmd_model(a: argparse.Namespace) -> None:
    current = resolve_model(get_settings().lab_model)
    model = resolve_model(a.name) if a.name else pick("Default model", MODEL_OPTIONS, current)
    if model:
        _save_default("LAB_MODEL", model)
    print(f"default model: {model or current}")


def cmd_mode(a: argparse.Namespace) -> None:
    current = get_settings().lab_mode
    mode = a.name or pick("Default mode", MODE_OPTIONS, current)
    if mode:
        _save_default("LAB_MODE", mode)
    mode = mode or current
    print(f"default mode: {mode} ({mode.about})")


def _approvals(a: argparse.Namespace, progress: Progress) -> Approvals:
    def ask(tool, args, is_edit):
        with progress.paused():
            return ask_approval(tool, args, is_edit)

    return Approvals(a.mode or get_settings().lab_mode, ask if is_tty() else None)


def cmd_sync_token(_: argparse.Namespace) -> None:
    print(sync_token(ROOT / ".env"))


def cmd_sync_awaitdecision_token(a: argparse.Namespace) -> None:
    print(sync_awaitdecision_token(ROOT / ".env", a.token_file))


def cmd_messages(a: argparse.Namespace) -> None:
    from claude_lab.messages_api import caching, demo_tools, structured, tools
    from claude_lab.messages_api import client as client_mod
    from claude_lab.messages_api.basic import Assistant
    from claude_lab.messages_api.events import LoopEvent, done_event
    from claude_lab.messages_api.streaming import stream_reply

    client = client_mod.get_client()
    progress = Progress(enabled=not a.quiet)
    emit = progress.loop_event
    model = resolve_model(a.model or get_settings().lab_model)
    approvals = _approvals(a, progress)
    emit(LoopEvent("start", f"Messages API ({'mock' if client_mod.is_mock(client) else 'real'}), model {model}"))
    registry = tools.ToolRegistry(demo_tools.build_demo_tools())
    started = time.monotonic()

    if a.action == "chat":
        from claude_lab.chat import messages_chat

        status = ChatStatus(model, approvals=approvals)
        progress.banner("claude-lab · Messages API chat", tools=", ".join(registry.names()))
        ledger = messages_chat(client, registry, progress, system="Answer briefly.", status=status, answer=show_answer)
        print(f"session total: {ledger.summary()}", file=sys.stderr)
    elif a.action == "ask":
        bot = Assistant(client, model=model, system="Answer briefly.", on_event=emit)
        with progress.working():
            text = bot.ask(a.text).text
        show_answer(text)
    elif a.action == "stream":
        emit(LoopEvent("turn", f"streaming from {model}"))
        with progress.working():
            result = stream_reply(
                client,
                on_text=lambda t: print(t, end="", flush=True),
                model=model,
                max_tokens=DEFAULT_MAX_TOKENS,
                messages=[{"role": "user", "content": a.text}],
            )
        print()
        if result.message:
            ledger = UsageLedger([CallUsage.from_api(model, result.message.usage)])
            if result.message.stop_reason != "end_turn":
                emit(LoopEvent("note", f"the reply is not complete ({result.message.stop_reason})", True))
            emit(done_event(ledger, started))
        else:
            emit(LoopEvent("note", f"stream {'cancelled' if result.cancelled else 'broke'}; partial text kept", True))
    elif a.action == "extract":
        with progress.working():
            got = structured.extract_json_schema(
                client,
                Ticket,
                wrap_untrusted("ticket", a.text),
                system=TRIAGE_PROMPT.render(),
                model=model,
                on_event=emit,
            )
        show_json(got.value.model_dump_json(indent=2))
        emit(done_event(got.ledger, started, turns=got.attempts))
    elif a.action == "tools":
        with progress.working():
            text = tools.run_tool_loop(
                client, registry, a.text, model=model, on_event=emit, approve=tools.approve_with(approvals)
            ).text
        show_answer(text)
    elif a.action == "cache":
        with progress.working():
            replies, ledger = caching.ask_about_document(
                client, a.text * 200, ["Summarize it.", "What is the first word?"], model=model, on_event=emit
            )
        show_answer("\n\n".join(r.text for r in replies))
        emit(done_event(ledger, started))


def cmd_sdk(a: argparse.Namespace) -> None:
    from claude_lab.agent_sdk import mcp_servers, subagents, tools
    from claude_lab.agent_sdk.hooks import AuditLog, default_hooks
    from claude_lab.agent_sdk.options import AgentConfig
    from claude_lab.agent_sdk.permissions import PermissionPolicy, make_can_use_tool
    from claude_lab.agent_sdk.runner import AgentResult, stream_agent

    audit = AuditLog()
    config = AgentConfig(
        allowed_tools=["Read", "Grep", "Glob", *(tools.tool_id(n) for n in tools.READ_ONLY_TOOL_NAMES)],
        mcp_servers={tools.SERVER_NAME: tools.lab_server()},
        hooks=default_hooks(audit),
        # These need a screen the lab does not have; plan mode would also differ from the mode shown.
        disallowed_tools=["AskUserQuestion", "EnterPlanMode", "ExitPlanMode"],
    )
    if a.action == "subagents":
        config.agents = subagents.LAB_AGENTS
        config.allowed_tools += subagents.DELEGATION_TOOLS
        config.system_prompt = subagents.ORCHESTRATOR_PROMPT
    if a.action == "decisions":
        config.mcp_servers |= mcp_servers.awaitdecision()
        config.allowed_tools += mcp_servers.allowed_tools(
            mcp_servers.AWAITDECISION, mcp_servers.AWAITDECISION_READ_TOOLS
        )
    config.model = model = resolve_model(a.model or get_settings().lab_model)
    progress = Progress(enabled=not a.quiet)
    approvals = _approvals(a, progress)
    # Every call goes through the policy, so a mode change applies at once. An allow rule would bypass it.
    free_tools, config.allowed_tools = tuple(config.allowed_tools), []
    config.permission_mode = "default"
    config.can_use_tool = make_can_use_tool(PermissionPolicy(Path.cwd(), free_tools, approvals))

    if a.action == "chat":
        from claude_lab.agent_sdk.sessions import Conversation
        from claude_lab.chat import sdk_chat

        async def chat() -> float:
            async with Conversation(config) as conversation:
                status = ChatStatus(model, approvals=approvals)
                return await sdk_chat(conversation, progress, status=status, answer=show_answer)

        progress.banner("claude-lab · Agent SDK chat", folder=str(Path.cwd()))
        total = asyncio.run(chat())
        print(f"session total: ${total:.4f}", file=sys.stderr)
        return

    async def run() -> AgentResult:
        result = AgentResult()
        async for event in stream_agent(a.text, config):
            progress.agent_event(event)
            result = event.result or result
        return result

    with progress.working():
        result = asyncio.run(run())
    show_answer(result.raise_for_error().text)


def cmd_evals(a: argparse.Namespace) -> int:
    """Exit code 1 when a case fails, so a script or CI can gate on it. The echo mock fails by design."""
    from claude_lab.evals import adapters
    from claude_lab.evals.runner import load_cases, run_evals

    cases = load_cases(Path(__file__).parent / "evals" / "datasets" / "smoke.jsonl")
    if a.backend == "sdk":
        from claude_lab.agent_sdk.options import AgentConfig

        respond = adapters.sdk_responder(AgentConfig(allowed_tools=[], max_turns=2))
    else:
        from claude_lab.messages_api.client import get_client

        respond = adapters.messages_responder(get_client(), model="claude-haiku-5-5")
    report = run_evals(cases, respond, repeats=a.repeats)
    for r in report.results:
        print(
            ("PASS" if r.passed else "FAIL"),
            r.case_id,
            r.error or "; ".join(g.detail for g in r.grades if not g.passed),
        )
    print(report.summary())
    mock = a.backend == "messages" and get_settings().use_mock
    return 1 if report.failures() and not mock else 0


def _add_choices(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", help="haiku, sonnet, opus, fable or a full id (default: see `claude-lab info`)")
    about = "; ".join(f"{m}: {m.about}" for m in Mode)
    parser.add_argument("--mode", type=Mode, choices=list(Mode), help=f"{about} (default: see `claude-lab info`)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="claude-lab", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="show the active feature and credentials").set_defaults(run=cmd_info)
    d = sub.add_parser("model", help="show the models and pick the default one")
    d.add_argument("name", nargs="?", help="haiku, sonnet, opus, fable or a full id; leave out to pick from a list")
    d.set_defaults(run=cmd_model)
    d = sub.add_parser("mode", help="pick the default approval mode")
    d.add_argument("name", nargs="?", type=Mode, choices=list(Mode), help="leave out to pick from a list")
    d.set_defaults(run=cmd_mode)
    sub.add_parser("sync-token", help="copy the Claude login token into .env").set_defaults(run=cmd_sync_token)
    t = sub.add_parser("sync-awaitdecision-token", help="copy the AwaitDecision MCP token into .env")
    t.add_argument("--token-file", type=Path, help="default: ~/.local/share/awaitdecision-mcp/mcp-token")
    t.set_defaults(run=cmd_sync_awaitdecision_token)
    m = sub.add_parser("messages", help="Messages API demos (LAB_FEATURE=messages_api)")
    m.add_argument("action", choices=["ask", "chat", "stream", "extract", "tools", "cache"])
    m.add_argument("text", nargs="?", default="", help="the message (not needed for chat)")
    m.add_argument("-q", "--quiet", action="store_true", help="hide progress lines")
    _add_choices(m)
    m.set_defaults(run=cmd_messages, feature=Feature.MESSAGES_API)
    s = sub.add_parser("sdk", help="Agent SDK demos (LAB_FEATURE=sdk)")
    s.add_argument("action", choices=["ask", "chat", "subagents", "decisions"])
    s.add_argument("text", nargs="?", default="", help="the message (not needed for chat)")
    s.add_argument("-q", "--quiet", action="store_true", help="hide progress lines")
    _add_choices(s)
    s.set_defaults(run=cmd_sdk, feature=Feature.SDK)
    e = sub.add_parser("evals", help="run the smoke evals against the active feature")
    e.add_argument("--backend", choices=["messages", "sdk"], default=None)
    e.add_argument("--repeats", type=int, default=1)
    e.set_defaults(run=cmd_evals)
    return p


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    try:
        get_settings()  # a bad value in .env fails here with a message, before the menu or any command
    except LabError as exc:
        print(redact(f"error: {exc}"), file=sys.stderr)
        return 1
    if not argv and is_tty():
        from claude_lab.menu import run_menu

        return run_menu(main)
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "action", "chat") != "chat" and not args.text:
        parser.error(f"'{args.action}' needs a message")
    settings = get_settings()
    try:
        if hasattr(args, "feature"):
            settings.require(args.feature)
        if args.command == "evals" and args.backend is None:
            args.backend = "sdk" if settings.lab_feature is Feature.SDK else "messages"
        return args.run(args) or 0
    except (LabError, anthropic.APIError) as exc:
        print(redact(f"error: {exc}"), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
