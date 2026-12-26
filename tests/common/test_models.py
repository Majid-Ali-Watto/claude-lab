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


def test_cost_counts_cache_reads_and_writes_at_their_own_price():
    m = CATALOG[Tier.BALANCED]
    base = estimate_cost(m.id, 1_000_000, 0)
    assert estimate_cost(m.id, 0, 0, cache_read_tokens=1_000_000) == pytest.approx(m.cache_read_per_mtok)
    assert estimate_cost(m.id, 0, 0, cache_write_tokens=1_000_000) == pytest.approx(base * 1.25)
    one_hour = estimate_cost(m.id, 0, 0, cache_write_tokens=1_000_000, cache_write_1h_tokens=1_000_000)
    assert one_hour == pytest.approx(base * 2)


def test_haiku_prompts_over_100k_tokens_cost_five_times_as_much():
    haiku = CATALOG[Tier.FAST].id
    assert estimate_cost(haiku, 100_000, 0) == pytest.approx(0.01)
    assert estimate_cost(haiku, 200_000, 0) == pytest.approx(0.10)
    assert estimate_cost(haiku, 1_000, 0, cache_read_tokens=199_000) == pytest.approx(0.0005 + 0.00995)


def test_unknown_model():
    with pytest.raises(KeyError):
        get_model("nope")


def test_family_names_resolve_to_the_current_generation():
    from claude_lab.common.models import resolve_model

    assert resolve_model("opus") == "claude-opus-5-6"
    assert resolve_model("sonnet") == "claude-sonnet-5-6"
    assert resolve_model("haiku") == "claude-haiku-5-5"


def test_older_models_can_be_named_by_version_and_have_a_price():
    from claude_lab.common.models import OLDER, resolve_model

    assert resolve_model("opus-5-5") == resolve_model("Opus-5.5") == "claude-opus-5-5"
    assert resolve_model("sonnet-5-5") == "claude-sonnet-5-5" and resolve_model("sonnet-5") == "claude-sonnet-5"
    assert all(estimate_cost(m.id, 1_000_000, 0) == pytest.approx(m.input_per_mtok) for m in OLDER)
