import json

import pytest

from claude_lab.cli import main
from claude_lab.evals.diagnosis import SAMPLES, diagnose

LAYERS = {
    "cut-off": ["integration"], "missing-result": ["integration"], "loop": ["agent"], "failed-step-hidden": ["agent"],
    "invented-number": ["model"], "healthy": [],
}  # fmt: skip


@pytest.mark.parametrize("name", LAYERS)
def test_each_sample_is_blamed_on_the_right_layer(name):
    trace = json.loads((SAMPLES / f"{name}.json").read_text())
    assert [f.layer for f in diagnose(trace)] == LAYERS[name]


def test_command_reads_your_own_trace(capsys):
    assert main(["traces"]) == 0 and "invented-number" in capsys.readouterr().out
    assert main(["traces", str(SAMPLES / "loop.json")]) == 1
    assert main(["traces", str(SAMPLES / "healthy.json")]) == 0
