"""Token and cost accounting shared by the Messages API and the Agent SDK."""

import logging
from dataclasses import dataclass, field
from typing import Any

from claude_lab.common.models import BATCH_DISCOUNT, WEB_SEARCH_USD, estimate_cost, get_model
from claude_lab.errors import BudgetExceededError

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CallUsage:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0  # all writes, including the 1-hour ones
    cache_write_1h_tokens: int = 0
    web_searches: int = 0
    batch: bool = False

    @classmethod
    def from_message(cls, requested_model: str, message: Any, *, batch: bool = False) -> "CallUsage":
        """Priced as the model that answered: after a refusal that can be another one than was asked."""
        try:
            model = get_model(message.model).id
        except KeyError:
            model = requested_model
        return cls.from_api(model, message.usage, batch=batch)

    @classmethod
    def from_api(cls, model: str, usage: Any, *, batch: bool = False) -> "CallUsage":
        """Build from an anthropic Usage object (missing cache fields are None)."""
        return cls(
            model=model,
            input_tokens=usage.input_tokens or 0,
            output_tokens=usage.output_tokens or 0,
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", None) or 0,
            cache_write_tokens=getattr(usage, "cache_creation_input_tokens", None) or 0,
            cache_write_1h_tokens=getattr(getattr(usage, "cache_creation", None), "ephemeral_1h_input_tokens", None)
            or 0,
            web_searches=getattr(getattr(usage, "server_tool_use", None), "web_search_requests", None) or 0,
            batch=batch,
        )

    @property
    def context_tokens(self) -> int:
        """Size of the conversation after this call."""
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens + self.output_tokens

    @property
    def cost_usd(self) -> float:
        tokens = estimate_cost(
            self.model,
            self.input_tokens,
            self.output_tokens,
            self.cache_read_tokens,
            self.cache_write_tokens,
            self.cache_write_1h_tokens,
        )
        return tokens * (BATCH_DISCOUNT if self.batch else 1.0) + self.web_searches * WEB_SEARCH_USD


@dataclass
class UsageLedger:
    """Collects every call of a task so its total cost is visible, and can be capped."""

    calls: list[CallUsage] = field(default_factory=list)
    max_cost_usd: float | None = None

    def add(self, call: CallUsage) -> None:
        self.calls.append(call)

    def check_budget(self) -> None:
        """Call before each request. The cap can be passed by the cost of one call, which is only known afterwards."""
        if self.max_cost_usd is None:
            return
        try:
            spent = self.cost_usd
        except KeyError as exc:
            log.warning("the spending cap is not enforced: %s", exc.args[0])
            return
        if spent >= self.max_cost_usd:
            raise BudgetExceededError(
                f"Spending cap reached: ~${spent:.4f} of ${self.max_cost_usd:.2f}. "
                "Raise it with --max-cost or LAB_MAX_COST_USD."
            )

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
