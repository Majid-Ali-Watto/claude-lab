"""Small coding tasks for an agent chat, checked by code it never sees. Does a cheaper setup still get them right?

The chat is that of `claude-lab` (Claude Code's prompt, your settings, skills and MCP servers), so its tokens are real.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

from claude_lab.agent_sdk.options import AgentConfig
from claude_lab.agent_sdk.runner import AgentResult, run_agent_sync
from claude_lab.errors import LabError

CHECK_SECONDS = 30
SMALLEST_SHARE = 0.01  # dollars: less does not get a small model through a task
PYTHON = Path(sys.executable).resolve()  # without the packages of the lab: a check needs none


@dataclass(frozen=True)
class Task:
    name: str
    prompt: str
    files: dict[str, str]
    check: str  # Python, run in the folder afterwards; `answer` holds what Claude said


@dataclass(frozen=True)
class Outcome:
    task: str
    passed: bool
    problem: str
    tokens: int  # all that was sent and received
    cost_usd: float
    turns: int


STORE = '''"""Stock of the shop."""


class Store:
    def __init__(self):
        self._stock = {}

    def add(self, sku, count):
        self._stock[sku] = count

    def take(self, sku, count):
        if self._stock.get(sku, 0) > count:
            self._stock[sku] -= count
            return True
        return False

    def count(self, sku):
        return self._stock.get(sku, 0)
'''
TASKS = (
    Task(
        "two-bugs",
        "Customers can't buy the last item in stock, and a second delivery of the same product replaces the stock "
        "instead of adding to it. Fix both.",
        {"store.py": STORE, "README.md": "# Shop\n"},
        """
from store import Store
s = Store(); s.add("a", 2); s.add("a", 3)
assert s.count("a") == 5
assert s.take("a", 5) and s.count("a") == 0 and not s.take("a", 1) and not s.take("b", 1)
""",
    ),
    Task(
        "house-rules",
        "Add a way to remove a product from the stock.",
        {
            "store.py": STORE,
            "CLAUDE.md": "- Methods that change the stock return True when something changed, else False.\n"
            "- Every change of the code gets a line in CHANGES.txt, newest first.\n",
            "CHANGES.txt": "Added count()\n",
        },
        """
import store
s = store.Store(); s.add("a", 2)
name = next(n for n in dir(s) if not n.startswith("_") and n not in ("add", "take", "count"))
assert getattr(s, name)("a") is True and getattr(s, name)("a") is False and s.count("a") == 0
lines = open("CHANGES.txt").read().strip().splitlines()
assert len(lines) == 2 and lines[1] == "Added count()"
""",
    ),
    Task(
        "find-it",
        "Which function decides whether a customer gets free shipping, and from which amount? Don't change anything. "
        "Answer in one sentence.",
        {
            **{
                f"shop/{n}.py": f"def {n}_total(items):\n    return sum(i.price for i in items)\n"
                for n in ("cart", "invoice", "returns", "gifts", "rental", "repairs")
            },
            "shop/limits.py": "FREE_FROM = 4900  # cents\n",
            "shop/delivery.py": "from shop.limits import FREE_FROM\n\n\ndef fee_for(order):\n"
            "    return 0 if order.total >= FREE_FROM else 590\n",
        },
        r"""
import re
assert "fee_for" in answer and re.search(r"(?<![\d.,])(4,?900|49([.,]00)?)(?![.,]?\d)", answer), answer
assert open("shop/limits.py").read() == "FREE_FROM = 4900  # cents\n"
""",
    ),
)


def _tokens(result: AgentResult) -> int:
    fields = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")
    return sum(result.usage.get(name) or 0 for name in fields)


def _sandbox(folder: Path) -> list[str]:
    """The check imports what the model wrote: with bwrap it sees no home folder and no network."""
    if not shutil.which("bwrap"):
        return []
    argv = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", "/run"]
    argv += ["--unshare-all", "--die-with-parent", "--tmpfs", str(Path.home())]  # in /run are sockets of the desktop
    argv += ["--ro-bind", str(PYTHON.parents[1]), str(PYTHON.parents[1])]  # can be in the home folder
    return [*argv, "--bind", str(folder), str(folder), "--chdir", str(folder), "--"]


def _problem(task: Task, folder: Path, answer: str) -> str:
    """What the check says is wrong, or ""."""
    code = f"import sys\nsys.path.insert(0, '.')\nanswer = {answer!r}\n{task.check}\n"
    argv = [*_sandbox(folder), str(PYTHON), "-B", "-c", code]
    env = {"PATH": os.environ.get("PATH", "")}  # no keys or tokens
    try:
        done = subprocess.run(argv, cwd=folder, env=env, capture_output=True, text=True, timeout=CHECK_SECONDS)
    except subprocess.TimeoutExpired:
        return f"the code did not end within {CHECK_SECONDS}s"
    return (done.stderr.strip().splitlines() or ["failed"])[-1] if done.returncode else ""


def run_task(task: Task, config: AgentConfig, run: Callable[..., AgentResult] = run_agent_sync) -> Outcome:
    with tempfile.TemporaryDirectory(prefix="claude-lab-eval-") as name:
        folder = Path(name).resolve()
        for path, text in task.files.items():
            (folder / path).parent.mkdir(parents=True, exist_ok=True)
            (folder / path).write_text(text)
        try:
            result = run(task.prompt, replace(config, cwd=folder))
        except LabError as exc:  # one broken chat must not lose the results of the others
            return Outcome(task.name, False, str(exc), 0, 0.0, 0)
        failed = "; ".join(result.errors) or result.subtype if result.failed else ""
        problem = failed or _problem(task, folder, result.text)
        return Outcome(task.name, not problem, problem, _tokens(result), result.cost_usd, result.num_turns)


def run_tasks(tasks: Sequence[Task], config: AgentConfig, *, max_cost_usd: float, at_once: int = 5) -> list[Outcome]:
    """Each chat may spend its share of the cap, and none starts without one. Claude Code looks at the cost after each
    request, so a chat can go over its share by its last one."""
    lock, left = threading.Lock(), max_cost_usd

    def one(task: Task) -> Outcome:
        nonlocal left
        with lock:
            share = min(max_cost_usd / at_once, left)
            left -= share
        if share < SMALLEST_SHARE:
            return Outcome(task.name, False, "not run: the spending cap is reached (--max-cost)", 0, 0.0, 0)
        outcome = run_task(task, replace(config, max_budget_usd=share))
        with lock:
            left += share - outcome.cost_usd
        return outcome

    with ThreadPoolExecutor(at_once) as pool:
        return list(pool.map(one, tasks))
