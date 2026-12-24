"""Run a set of eval cases against any backend and report pass rate, cost and speed."""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from claude_lab.evals.graders import Check, EvalOutput, Grade, contains, max_chars, not_contains

Responder = Callable[[str], EvalOutput]


@dataclass(frozen=True)
class EvalCase:
    id: str
    prompt: str
    checks: tuple[Check, ...]
    tags: tuple[str, ...] = ()


@dataclass
class CaseResult:
    case_id: str
    grades: list[Grade]
    output: EvalOutput
    error: str = ""

    @property
    def passed(self) -> bool:
        return not self.error and all(g.passed for g in self.grades)


@dataclass
class EvalReport:
    results: list[CaseResult] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return sum(r.passed for r in self.results) / len(self.results) if self.results else 0.0

    @property
    def cost_usd(self) -> float:
        return sum(r.output.cost_usd for r in self.results)

    @property
    def mean_latency_s(self) -> float:
        return sum(r.output.latency_s for r in self.results) / len(self.results) if self.results else 0.0

    def failures(self) -> list[CaseResult]:
        return [r for r in self.results if not r.passed]

    def summary(self) -> str:
        return (
            f"{self.pass_rate:.0%} passed ({len(self.results)} runs), "
            f"~${self.cost_usd:.4f}, {self.mean_latency_s:.2f}s avg"
        )


def run_evals(cases: list[EvalCase], respond: Responder, *, repeats: int = 1) -> EvalReport:
    """Run every case `repeats` times: model output varies, so one pass proves little."""
    report = EvalReport()
    for case in cases:
        for _ in range(repeats):
            start = time.perf_counter()
            try:
                output = respond(case.prompt)
                output.latency_s = output.latency_s or time.perf_counter() - start
                report.results.append(CaseResult(case.id, [check(output) for check in case.checks], output))
            except Exception as exc:  # a crash is a failed case, not a crashed run
                report.results.append(CaseResult(case.id, [], EvalOutput(""), error=f"{type(exc).__name__}: {exc}"))
    return report


def compare(cases: list[EvalCase], responders: dict[str, Responder], *, repeats: int = 1) -> dict[str, EvalReport]:
    """The same cases on several setups (for example two models) to choose on quality versus cost."""
    return {name: run_evals(cases, responder, repeats=repeats) for name, responder in responders.items()}


def load_cases(path: Path) -> list[EvalCase]:
    """One JSON object per line: id, prompt, and optional contains, not_contains, max_chars."""
    cases = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        checks: list[Check] = []
        if row.get("contains"):
            checks.append(contains(*row["contains"]))
        if row.get("not_contains"):
            checks.append(not_contains(*row["not_contains"]))
        if row.get("max_chars"):
            checks.append(max_chars(row["max_chars"]))
        if not checks:
            raise ValueError(f"{path}: case {row['id']!r} has no checks, so it would always pass.")
        cases.append(EvalCase(row["id"], row["prompt"], tuple(checks), tuple(row.get("tags", []))))
    return cases
