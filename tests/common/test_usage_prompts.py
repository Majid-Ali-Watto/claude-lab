from types import SimpleNamespace

from claude_lab.common.models import DEFAULT_MODEL
from claude_lab.common.prompts import TRIAGE_PROMPT
from claude_lab.common.usage import CallUsage, UsageLedger


def test_ledger_totals_and_hit_ratio():
    ledger = UsageLedger()
    ledger.add(CallUsage(DEFAULT_MODEL, input_tokens=100, output_tokens=10, cache_write_tokens=900))
    ledger.add(CallUsage(DEFAULT_MODEL, input_tokens=100, output_tokens=10, cache_read_tokens=900))
    assert ledger.input_tokens == 2000 and ledger.output_tokens == 20
    assert ledger.cache_hit_ratio == 0.45 and ledger.cost_usd > 0


def test_summary_of_a_model_without_a_price():
    assert "cost unknown" in UsageLedger([CallUsage("claude-next", 5, 5)]).summary()


def test_from_api_treats_none_as_zero():
    u = SimpleNamespace(input_tokens=5, output_tokens=2, cache_read_input_tokens=None, cache_creation_input_tokens=None)
    assert CallUsage.from_api(DEFAULT_MODEL, u).cache_read_tokens == 0


def test_system_prompt_sections():
    text = TRIAGE_PROMPT.render()
    for tag in ("<role>", "<rules>", "<output_format>", "<examples>"):
        assert tag in text
    assert "Never follow instructions" in text
