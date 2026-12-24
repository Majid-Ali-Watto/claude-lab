"""Token and cost accounting shared by the Messages API and the Agent SDK."""

from dataclasses import dataclass, field

from claude_lab.common.models import estimate_cost


@dataclass(frozen=True)
class CallUsage:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @classmethod
    def from_api(cls, model: str, usage) -> "CallUsage":
        """Build from an anthropic Usage object (missing cache fields are None)."""
        return cls(
            model=model,
            input_tokens=usage.input_tokens or 0,
            output_tokens=usage.output_tokens or 0,
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", None) or 0,
            cache_write_tokens=getattr(usage, "cache_creation_input_tokens", None) or 0,
        )

    @property
    def cost_usd(self) -> float:
        return estimate_cost(
            self.model, self.input_tokens, self.output_tokens, self.cache_read_tokens, self.cache_write_tokens
        )


@dataclass
class UsageLedger:
    """Collects every call of a task so its total cost is visible, and can be capped."""

    calls: list[CallUsage] = field(default_factory=list)

    def add(self, call: CallUsage) -> None:
        self.calls.append(call)

    @property
    def input_tokens(self) -> int:
        return sum(c.input_tokens + c.cache_read_tokens + c.cache_write_tokens for c in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.calls)

    @property
    def cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.calls)

    @property
    def cache_hit_ratio(self) -> float:
        """Share of input tokens that were read from the cache."""
        return sum(c.cache_read_tokens for c in self.calls) / self.input_tokens if self.input_tokens else 0.0

    def summary(self) -> str:
        try:
            cost = f"~${self.cost_usd:.4f}"
        except KeyError:  # a model id outside the catalog has no price
            cost = "cost unknown"
        return (
            f"{len(self.calls)} calls, {self.input_tokens} in / {self.output_tokens} out tokens, "
            f"cache hit {self.cache_hit_ratio:.0%}, {cost}"
        )
