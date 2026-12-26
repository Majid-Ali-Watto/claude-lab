"""Is the judge right? Compare its verdicts with the labels of people before you trust its scores.

Plain agreement misleads: when 90% of the answers are good, a judge that passes everything agrees 90% of the
time and finds nothing. So look at the BAD answers: how many it catches (recall), how many of its alarms are
right (precision), and kappa, which takes out the agreement that chance alone would give.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from claude_lab.common.models import CATALOG, Tier
from claude_lab.errors import InputError
from claude_lab.evals.graders import EvalOutput, judged_by_model
from claude_lab.messages_api.client import Client

RUBRIC = (
    "Score 4 or 5 only if the answer is correct against the reference, answers the question that was asked, and "
    "states nothing the reference contradicts. Score 1 to 3 otherwise. Length, tone and confidence do not count."
)
MIN_LABELS = 50  # below this one label moves the numbers by several points


@dataclass(frozen=True)
class Labelled:
    id: str
    question: str
    reference: str
    answer: str
    good: bool  # the person's verdict


@dataclass
class Calibration:
    both_bad: int = 0
    judge_only: int = 0  # false alarms: only the judge says bad
    human_only: int = 0  # misses: only the person says bad
    both_good: int = 0
    disagreements: list[str] = field(default_factory=list)  # read these first: they show what the rubric lacks

    def add(self, human_good: bool, judge_good: bool) -> None:
        name = ("both_good" if human_good else "human_only") if judge_good else (
            "judge_only" if human_good else "both_bad")  # fmt: skip
        setattr(self, name, getattr(self, name) + 1)

    @property
    def total(self) -> int:
        return self.both_bad + self.judge_only + self.human_only + self.both_good

    @property
    def agreement(self) -> float:
        return (self.both_bad + self.both_good) / self.total if self.total else 0.0

    @property
    def recall(self) -> float:
        bad = self.both_bad + self.human_only
        return self.both_bad / bad if bad else 0.0

    @property
    def precision(self) -> float:
        alarms = self.both_bad + self.judge_only
        return self.both_bad / alarms if alarms else 0.0

    @property
    def kappa(self) -> float:
        if not self.total:
            return 0.0
        human_bad = (self.both_bad + self.human_only) / self.total
        judge_bad = (self.both_bad + self.judge_only) / self.total
        chance = human_bad * judge_bad + (1 - human_bad) * (1 - judge_bad)
        return (self.agreement - chance) / (1 - chance) if chance < 1 else 0.0  # one class only proves nothing

    def problems(self) -> list[str]:
        """Why this judge should not be trusted yet. The usual fix is a clearer rubric, then new labels to test it."""
        found = []
        if self.total < MIN_LABELS:
            found.append(f"only {self.total} labels, use {MIN_LABELS} or more")
        if not (self.both_bad + self.human_only and self.both_good + self.judge_only):
            found.append("the labels need both good and bad answers")
        if self.recall < 0.8:
            found.append(f"finds only {self.recall:.0%} of the bad answers")
        if self.kappa < 0.6:
            found.append(f"kappa {self.kappa:.2f} is under 0.6")
        return found

    def summary(self) -> str:
        return (
            f"{self.total} labels: agreement {self.agreement:.0%}, bad answers found {self.recall:.0%}, "
            f"alarms that are right {self.precision:.0%}, kappa {self.kappa:.2f}"
        )


def load_labels(path: Path) -> list[Labelled]:
    """One JSON object per line. Keep these answers out of the rubric's examples, or the test proves nothing."""
    labels = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            label = Labelled(**json.loads(line))
        except (TypeError, ValueError) as exc:
            raise InputError(f"{path}:{number}: {exc}") from exc
        if not isinstance(label.good, bool):  # the string "false" would count as good
            raise InputError(f"{path}:{number}: 'good' must be true or false")
        labels.append(label)
    return labels


def calibrate(
    client: Client, labels: list[Labelled], *, rubric: str = RUBRIC, model: str = CATALOG[Tier.BALANCED].id
) -> Calibration:
    result = Calibration()
    for label in labels:
        judge = judged_by_model(
            client, f"{rubric}\nQuestion: {label.question}\nReference: {label.reference}", model=model
        )
        grade = judge(EvalOutput(label.answer))
        result.add(label.good, grade.passed)
        if grade.passed != label.good:
            result.disagreements.append(f"{label.id}: person {'good' if label.good else 'bad'}, judge {grade.detail}")
    return result
