"""`claude-lab` with no arguments on a terminal: pick what to run from a list.

Choosing an SDK or Messages API entry sets LAB_FEATURE for this session, like the make targets do.
"""

import os
from collections.abc import Callable
from dataclasses import dataclass

from rich.console import Console
from rich.rule import Rule
from rich.table import Table

from claude_lab.config import Feature, get_settings


@dataclass(frozen=True)
class Entry:
    group: str
    label: str
    argv: tuple[str, ...]
    feature: Feature | None = None
    asks: str = ""  # the question to put to the user when the command needs a message


ENTRIES = (
    Entry("Agent SDK", "Chat with an agent (context kept)", ("sdk", "chat"), Feature.SDK),
    Entry("Agent SDK", "Ask one question", ("sdk", "ask"), Feature.SDK, "Question"),
    Entry("Agent SDK", "Delegate to subagents", ("sdk", "subagents"), Feature.SDK, "Task"),
    Entry("Agent SDK", "Search decisions (AwaitDecision MCP)", ("sdk", "decisions"), Feature.SDK, "Question"),
    Entry("Agent SDK", "Plan, approve, execute, review", ("sdk", "workflow"), Feature.SDK, "Goal"),
    Entry("Messages API", "Chat with tools (context kept)", ("messages", "chat"), Feature.MESSAGES_API),
    Entry("Messages API", "Ask one question", ("messages", "ask"), Feature.MESSAGES_API, "Question"),
    Entry("Messages API", "Stream a reply", ("messages", "stream"), Feature.MESSAGES_API, "Question"),
    Entry("Messages API", "Extract a ticket as JSON", ("messages", "extract"), Feature.MESSAGES_API, "Ticket text"),
    Entry("Messages API", "Tool-use loop", ("messages", "tools"), Feature.MESSAGES_API, "Question"),
    Entry("Messages API", "Prompt caching demo", ("messages", "cache"), Feature.MESSAGES_API, "Document text"),
    Entry("Messages API", "Answer from the web, with sources", ("messages", "web"), Feature.MESSAGES_API, "Question"),
    Entry("Setup", "Change the default model", ("model",)),
    Entry("Setup", "Change the default mode (what needs approval)", ("mode",)),
    Entry("Setup", "Show settings", ("info",)),
    Entry("Setup", "Run the smoke evals", ("evals",)),
    Entry("Setup", "Copy the Claude login token into .env", ("sync-token",)),
    Entry("Setup", "Copy the AwaitDecision token into .env", ("sync-awaitdecision-token",)),
)


def render(console: Console) -> None:
    table = Table(box=None, show_header=False, padding=(0, 2))
    last = ""
    for i, e in enumerate(ENTRIES, 1):
        table.add_row(f"[bold cyan]{e.group}[/]" if e.group != last else "", f"[cyan]{i}[/]", e.label)
        last = e.group
    s = get_settings()
    console.print(Rule(f"claude-lab · {s.lab_model} · {s.lab_mode} mode", style="cyan"))
    console.print(table)


def run_menu(
    run: Callable[[list[str]], int], *, read: Callable[[str], str] = input, console: Console | None = None
) -> int:
    """Show the list, run the chosen command with `run(argv)`, come back to the list. q or Ctrl-D leaves."""
    console = console or Console()
    while True:
        render(console)
        try:
            choice = read("Number (q to quit): ").strip().lower()
            if choice in ("q", "quit", "exit"):
                return 0
            if not choice.isdigit() or not 1 <= int(choice) <= len(ENTRIES):
                console.print(f"Pick 1-{len(ENTRIES)} or q.", style="yellow")
                continue
            entry = ENTRIES[int(choice) - 1]
            argv = list(entry.argv)
            if entry.asks:
                text = read(f"{entry.asks}: ").strip()
                if not text:
                    continue
                argv.append(text)
        except (EOFError, KeyboardInterrupt):
            console.print()
            return 0
        if entry.feature:
            os.environ["LAB_FEATURE"] = entry.feature.value
            get_settings.cache_clear()
        run(argv)
        console.print()
