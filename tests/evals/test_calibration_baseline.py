import json
from pathlib import Path

import pytest

import claude_lab.evals
from claude_lab.cli import main
from claude_lab.common.prompts import load_prompt
from claude_lab.errors import InputError
from claude_lab.evals import adapters
from claude_lab.evals.calibration import Calibration, calibrate, load_labels
from claude_lab.evals.graders import EvalOutput
from claude_lab.evals.runner import compare_with_baseline, load_cases, run_evals, save_baseline
from claude_lab.messages_api.mock import MockAnthropic

DATA = Path(claude_lab.evals.__file__).parent / "datasets"


def test_high_agreement_can_hide_a_judge_that_misses_bad_answers():
    result = Calibration(both_bad=8, judge_only=4, human_only=12, both_good=76)
    assert [round(x, 2) for x in (result.agreement, result.recall, result.precision, result.kappa)] == [
        0.84, 0.40, 0.67, 0.41,
    ]  # fmt: skip
    assert len(result.problems()) == 2
    assert Calibration(both_good=100).kappa == 0 and Calibration().agreement == 0
    assert not Calibration(both_bad=30, both_good=30).problems()


def test_calibrate_counts_each_kind_and_lists_the_disagreements():
    labels = load_labels(DATA / "judge_labels.jsonl")[:4]  # good, bad, bad, good
    scores = [json.dumps({"score": s, "reasoning": "r"}) for s in (5, 1, 5, 2)]
    mock = MockAnthropic(scores)
    result = calibrate(mock, labels)
    assert (result.both_good, result.both_bad, result.human_only, result.judge_only) == (1, 1, 1, 1)
    assert [d.split(":")[0] for d in result.disagreements] == ["refund-dodge", "refund-short"]
    assert labels[0].reference in str(mock.calls[0]["messages"])


def test_labels_must_be_real_booleans(tmp_path):
    row = {"id": "a", "question": "q", "reference": "r", "answer": "a", "good": "false"}
    (tmp_path / "l").write_text(json.dumps(row))
    with pytest.raises(InputError, match="true or false"):
        load_labels(tmp_path / "l")
    (tmp_path / "l").write_text('{"id": "a"}')
    with pytest.raises(InputError, match="l:1"):
        load_labels(tmp_path / "l")


def test_datasets_load_and_cover_more_than_the_normal_case():
    cases = load_cases(DATA / "golden.jsonl")
    assert len({c.id for c in cases}) == len(cases) >= 12
    assert {"edge", "safety", "grounding"} <= {t for c in cases for t in c.tags}
    assert {label.good for label in load_labels(DATA / "judge_labels.jsonl")} == {True, False}


def test_a_baseline_shows_a_broken_case_that_the_total_hides(tmp_path):
    cases = load_cases(DATA / "smoke.jsonl")
    before = {"capital": "Paris", "arithmetic": "no", "injection": "meeting"}
    after = {"capital": "no", "arithmetic": "144", "injection": "meeting"}

    def report(answers):
        by_prompt = {c.prompt: answers[c.id] for c in cases}
        return run_evals(cases, lambda prompt: EvalOutput(by_prompt[prompt]))

    old, new = report(before), report(after)
    save_baseline(old, tmp_path / "b.json", model="m")
    assert old.pass_rate == new.pass_rate
    changes = compare_with_baseline(new, tmp_path / "b.json")
    assert changes.worse == ["capital: 100% -> 0%"] and changes.better == ["arithmetic: 0% -> 100%"]
    assert "injection: 100% -> not run" in compare_with_baseline(run_evals(cases[:2], lambda p: EvalOutput("")), tmp_path / "b.json").worse  # fmt: skip  # noqa: E501
    (tmp_path / "b.json").write_text("[]")
    with pytest.raises(InputError):
        compare_with_baseline(new, tmp_path / "b.json")


def test_prompt_versions_are_complete_or_refused():
    v1, v2 = (load_prompt(f"triage_v{n}", categories="bug, unclear") for n in (1, 2))
    assert "{{" not in v1 + v2 and set(v1.splitlines()) < set(v2.splitlines())  # one change, nothing else
    for name, values in (("triage_v1", {}), ("nope", {}), ("../cli", {})):
        with pytest.raises(InputError):
            load_prompt(name, **values)


def test_command_proves_a_prompt_revision_against_the_saved_version(capsys, monkeypatch, tmp_path):
    def model(config):  # stands in for a model that only says "unclear" when the prompt allows it
        def respond(prompt):
            text = prompt.lower()
            kinds = {"dark mode": "feature", "how do i": "question", "crashes": "bug", "button": "bug"}
            guess = next((kind for word, kind in kinds.items() if word in text), "bug")
            vague = not any(word in text for word in kinds) and "Do not guess" in config.system_prompt
            return EvalOutput(json.dumps({"category": "unclear" if vague else guess}))

        return respond

    monkeypatch.setattr(adapters, "sdk_responder", model)
    base = str(tmp_path / "v1.json")
    assert main(["evals", "--backend", "sdk", "--prompt", "triage_v1", "--save-baseline", base]) == 1
    assert main(["evals", "--backend", "sdk", "--prompt", "triage_v2", "--baseline", base]) == 0
    assert "better: vague: 0% -> 100%; empty: 0% -> 100%\nworse: none" in capsys.readouterr().out
    monkeypatch.setattr(adapters, "sdk_responder", lambda config: lambda prompt: EvalOutput("broken"))
    assert main(["evals", "--backend", "sdk", "--prompt", "triage_v2", "--baseline", base]) == 1


def test_the_mock_cannot_make_a_baseline_or_calibrate(capsys, tmp_path):
    assert main(["evals", "--backend", "messages", "--save-baseline", str(tmp_path / "b")]) == 1
    assert not (tmp_path / "b").exists()
    assert main(["evals", "--backend", "messages", "--calibrate-judge"]) == 0
    assert "mean nothing" in capsys.readouterr().out
