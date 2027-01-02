"""The coding tasks: fair without a model, and measured the same for every setup."""

from claude_lab.agent_sdk.options import AgentConfig
from claude_lab.agent_sdk.runner import AgentResult
from claude_lab.errors import AgentRunError
from claude_lab.evals import coding
from claude_lab.evals.coding import TASKS, Outcome, run_task, run_tasks

USAGE = {"input_tokens": 1, "cache_read_input_tokens": 20, "cache_creation_input_tokens": 300, "output_tokens": 4000}


def solved(task, folder):
    store = folder / "store.py"
    if task.name == "find-it":
        return "fee_for() in shop/delivery.py, from 49.00"
    code = store.read_text()
    if task.name == "two-bugs":
        code = code.replace("[sku] = count", "[sku] = self.count(sku) + count").replace("> count", ">= count")
    else:
        code += "\n    def remove(self, sku):\n        return self._stock.pop(sku, None) is not None\n"
        (folder / "CHANGES.txt").write_text("Added remove()\nAdded count()\n")
    store.write_text(code)
    return "done"


def test_each_task_fails_untouched_and_passes_when_solved():
    for task in TASKS:
        idle = run_task(task, AgentConfig(), lambda prompt, config: AgentResult(text="I did nothing", usage=USAGE))
        assert not idle.passed and idle.problem and idle.tokens == 4321, task.name

        def solve(prompt, config, task=task):
            return AgentResult(text=solved(task, config.cwd), cost_usd=0.1, num_turns=3)

        done = run_task(task, AgentConfig(), solve)
        assert (done.passed, done.problem, done.cost_usd, done.turns) == (True, "", 0.1, 3), task.name


def test_a_run_that_failed_is_not_checked():
    failed = AgentResult(text="x", is_error=True, subtype="error_max_turns")
    assert run_task(TASKS[0], AgentConfig(), lambda *_: failed).problem == "error_max_turns"


def test_code_that_hangs_or_a_chat_that_breaks_is_a_failed_task(monkeypatch):
    monkeypatch.setattr(coding, "CHECK_SECONDS", 1)

    def hang(prompt, config):
        (config.cwd / "store.py").write_text("while True: pass")
        return AgentResult(text="done")

    def broken(prompt, config):
        raise AgentRunError("no connection")

    assert "did not end" in run_task(TASKS[0], AgentConfig(), hang).problem
    assert run_task(TASKS[0], AgentConfig(), broken).problem == "no connection"


def test_what_the_model_wrote_cannot_see_the_home_folder(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    look = "import os\nassert not os.environ.get('ANTHROPIC_API_KEY')\n"
    if coding.shutil.which("bwrap"):
        look += f"assert not os.path.exists({__file__!r}), 'home'\n"
    task = coding.Task("look", "", {"a.txt": ""}, look + "open('b.txt', 'w').close()")
    assert run_task(task, AgentConfig(), lambda *_: AgentResult(text="")).problem == ""


def test_all_chats_together_stay_below_the_cap(monkeypatch):
    budgets = []

    def run(task, config):
        budgets.append(config.max_budget_usd)
        return Outcome(task.name, True, "", 1, config.max_budget_usd, 1)  # each spends all it may

    monkeypatch.setattr(coding, "run_task", run)
    found = run_tasks(TASKS * 4, AgentConfig(), max_cost_usd=0.1, at_once=4)
    assert sum(budgets) <= 0.1 + 1e-9 and len(budgets) == 4
    assert [o.passed for o in found].count(False) == 8 and "cap" in found[-1].problem


def test_the_answer_must_hold_the_right_amount():
    for amount, right in (
        ("49.00 EUR", True),
        ("4900 cents", True),
        ("4,900", True),
        ("149.00", False),
        ("49.50", False),
    ):
        say = AgentResult(text=f"fee_for decides it, from {amount}")
        assert run_task(TASKS[2], AgentConfig(), lambda *_, say=say: say).passed == right, amount
