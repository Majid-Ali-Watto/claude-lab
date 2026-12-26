"""Model catalog, model selection and cost estimates.

Prices are US dollars per million tokens as of December 2026. They change: check
https://www.anthropic.com/pricing before trusting a cost figure.
"""

from dataclasses import dataclass
from enum import StrEnum

from claude_lab.errors import LabError


class Tier(StrEnum):
    FAST = "fast"
    BALANCED = "balanced"
    CAPABLE = "capable"
    FRONTIER = "frontier"


@dataclass(frozen=True)
class ModelInfo:
    id: str
    tier: Tier
    input_per_mtok: float
    output_per_mtok: float
    cache_read_per_mtok: float
    context_window: int = 1_000_000
    refusal_fallback: bool = True  # the API can re-run a refused request on another model (not for Haiku)
    long_prompt_multiplier: float = 1.0  # applied to every rate when the prompt is over LONG_PROMPT_TOKENS

    @property
    def family(self) -> str:
        """The short name people type: haiku, sonnet, opus, fable."""
        return self.id.split("-")[1]

    @property
    def short_name(self) -> str:
        """Names one version, such as opus-5-5."""
        return self.id.removeprefix("claude-")

    # A 5-minute cache write costs 1.25x input, a 1-hour one 2x.
    @property
    def cache_write_per_mtok(self) -> float:
        return self.input_per_mtok * 1.25

    @property
    def cache_write_1h_per_mtok(self) -> float:
        return self.input_per_mtok * 2


# The current model of each tier.
CATALOG: dict[Tier, ModelInfo] = {
    Tier.FAST: ModelInfo(
        "claude-haiku-5-5", Tier.FAST, 0.10, 0.50, 0.01, refusal_fallback=False, long_prompt_multiplier=5.0
    ),
    Tier.BALANCED: ModelInfo("claude-sonnet-5-6", Tier.BALANCED, 2.0, 10.0, 0.10),
    Tier.CAPABLE: ModelInfo("claude-opus-5-6", Tier.CAPABLE, 4.0, 20.0, 0.20),
    Tier.FRONTIER: ModelInfo("claude-fable-5-2", Tier.FRONTIER, 8.0, 40.0, 0.20),
}
# Still served, but only used when named or picked. A refused request can also be answered (and billed) by some of them.
OLDER = (
    ModelInfo("claude-sonnet-5-5", Tier.BALANCED, 2.0, 10.0, 0.10),
    ModelInfo("claude-sonnet-5", Tier.BALANCED, 2.0, 10.0, 0.20, refusal_fallback=False),
    ModelInfo("claude-opus-5-5", Tier.CAPABLE, 4.0, 20.0, 0.20),
    ModelInfo("claude-opus-5", Tier.CAPABLE, 5.0, 25.0, 0.50),
    ModelInfo("claude-opus-4-8", Tier.CAPABLE, 5.0, 25.0, 0.50, refusal_fallback=False),
    ModelInfo("claude-fable-5-1", Tier.FRONTIER, 10.0, 50.0, 0.25),
    ModelInfo("claude-fable-5", Tier.FRONTIER, 10.0, 50.0, 1.0),
)
MODELS = (*CATALOG.values(), *OLDER)
LONG_PROMPT_TOKENS = 100_000
WEB_SEARCH_USD = 0.01  # per search, on top of the tokens
BATCH_DISCOUNT = 0.5
# Thinking counts toward max_tokens and these models think by default, so a small cap can cut a reply
# off before any text. It is only a ceiling: unused tokens cost nothing.
DEFAULT_MAX_TOKENS = 16_000
DEFAULT_MODEL = CATALOG[Tier.FAST].id  # cheapest, so a lab run costs cents


@dataclass(frozen=True)
class TaskProfile:
    """What a task needs. select_model turns this into a model."""

    complexity: int = 1  # 1 simple (classify, extract) ... 5 hard (multi-step reasoning, big code change)
    latency_sensitive: bool = False
    max_cost_per_call_usd: float | None = None
    expected_input_tokens: int = 2_000
    expected_output_tokens: int = 500


def select_model(task: TaskProfile) -> ModelInfo:
    """Pick the cheapest tier that fits the task, then drop a tier if the budget needs it."""
    tier = {1: Tier.FAST, 2: Tier.FAST, 3: Tier.BALANCED, 4: Tier.CAPABLE, 5: Tier.CAPABLE}[
        max(1, min(task.complexity, 5))
    ]
    if task.latency_sensitive and tier is not Tier.FAST:
        tier = Tier.BALANCED if tier is Tier.CAPABLE else Tier.FAST
    tiers = list(Tier)
    while task.max_cost_per_call_usd is not None and tier is not Tier.FAST:
        model = CATALOG[tier]
        if (
            estimate_cost(model.id, task.expected_input_tokens, task.expected_output_tokens)
            <= task.max_cost_per_call_usd
        ):
            break
        tier = tiers[tiers.index(tier) - 1]
    return CATALOG[tier]


def get_model(model_id: str) -> ModelInfo:
    for info in MODELS:
        if info.id == model_id:
            return info
    raise KeyError(f"Unknown model {model_id!r}. Known: {[m.id for m in MODELS]}")


def resolve_model(name: str) -> str:
    """A family ("opus") becomes its current model, "opus-5-5" that version. Other Claude ids pass, so new ones work."""
    wanted = name.lower().replace(".", "-")
    for info in CATALOG.values():
        if wanted == info.family:
            return info.id
    for info in MODELS:
        if wanted == info.short_name:
            return info.id
    if "claude" not in name:
        families = ", ".join(m.family for m in CATALOG.values())
        raise LabError(f"unknown model {name!r}. Use {families}, a version such as opus-5-5, or a full claude-... id")
    return name


def estimate_cost(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_write_1h_tokens: int = 0,
) -> float:
    """Cost of one call in dollars. input_tokens excludes cached tokens, as the API reports them.

    cache_write_1h_tokens is the part of cache_write_tokens that was written with ttl="1h".
    """
    m = get_model(model_id)
    long_prompt = input_tokens + cache_read_tokens + cache_write_tokens > LONG_PROMPT_TOKENS
    return (
        (m.long_prompt_multiplier if long_prompt else 1.0)
        * (
            input_tokens * m.input_per_mtok
            + output_tokens * m.output_per_mtok
            + cache_read_tokens * m.cache_read_per_mtok
            + (cache_write_tokens - cache_write_1h_tokens) * m.cache_write_per_mtok
            + cache_write_1h_tokens * m.cache_write_1h_per_mtok
        )
        / 1_000_000
    )
