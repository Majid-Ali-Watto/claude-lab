import pytest

from claude_lab.common.models import CATALOG, TaskProfile, Tier, estimate_cost, get_model, select_model


def test_simple_tasks_get_the_fast_model_and_hard_ones_a_capable_model():
    assert select_model(TaskProfile(complexity=1)).tier is Tier.FAST
    assert select_model(TaskProfile(complexity=5)).tier is Tier.CAPABLE


def test_latency_sensitive_work_avoids_the_slow_tiers():
    assert select_model(TaskProfile(complexity=5, latency_sensitive=True)).tier is Tier.BALANCED


def test_budget_forces_a_cheaper_tier():
    task = TaskProfile(
        complexity=5, max_cost_per_call_usd=0.001, expected_input_tokens=10_000, expected_output_tokens=2_000
    )
    assert select_model(task).tier is Tier.FAST


def test_cost_counts_cache_reads_at_a_tenth_and_writes_at_one_and_a_quarter():
    m = CATALOG[Tier.BALANCED]
    base = estimate_cost(m.id, 1_000_000, 0)
    assert estimate_cost(m.id, 0, 0, cache_read_tokens=1_000_000) == pytest.approx(base * 0.1)
    assert estimate_cost(m.id, 0, 0, cache_write_tokens=1_000_000) == pytest.approx(base * 1.25)


def test_unknown_model():
    with pytest.raises(KeyError):
        get_model("nope")
