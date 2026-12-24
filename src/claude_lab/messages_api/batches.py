"""Message Batches: many independent requests at half price, answered within 24 hours.

Use it for work nobody waits on (evals, bulk classification). Results arrive in any order,
so each request carries a unique custom_id.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from claude_lab.messages_api.basic import text_of
from claude_lab.messages_api.client import Client
from claude_lab.messages_api.resilience import DEFAULT_RETRY, RetryPolicy, call_with_retry


@dataclass(frozen=True)
class BatchItem:
    custom_id: str
    params: dict[str, Any]  # the same fields as messages.create


@dataclass
class BatchReport:
    batch_id: str
    succeeded: dict[str, str] = field(default_factory=dict)  # custom_id -> text
    failed: dict[str, str] = field(default_factory=dict)  # custom_id -> reason (errored, expired, refusal...)

    @property
    def ok(self) -> bool:
        return not self.failed


def submit(client: Client, items: list[BatchItem]) -> str:
    ids = [i.custom_id for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError("custom_id values must be unique.")
    batch = client.messages.batches.create(requests=[{"custom_id": i.custom_id, "params": i.params} for i in items])
    return batch.id


def wait(
    client: Client,
    batch_id: str,
    *,
    poll_seconds: float = 30.0,
    timeout_seconds: float = 24 * 3600,
    sleep: Callable[[float], None] = time.sleep,
    retry: RetryPolicy = DEFAULT_RETRY,
) -> None:
    """Poll until the batch has ended. The sleep function is a parameter so tests do not wait.

    A poll is retried: one network blip must not lose a batch that is already paid for.
    """

    def status() -> str:
        poll = call_with_retry(lambda: client.messages.batches.retrieve(batch_id), retry, sleep=sleep)
        return poll.processing_status

    waited = 0.0
    while status() != "ended":
        if waited >= timeout_seconds:
            client.messages.batches.cancel(batch_id)
            raise TimeoutError(f"Batch {batch_id} did not finish in {timeout_seconds}s and was canceled.")
        sleep(poll_seconds)
        waited += poll_seconds


def collect(client: Client, batch_id: str) -> BatchReport:
    report = BatchReport(batch_id)
    for entry in client.messages.batches.results(batch_id):
        result = entry.result
        if result.type == "succeeded" and result.message.stop_reason not in ("end_turn", "stop_sequence"):
            report.failed[entry.custom_id] = str(result.message.stop_reason)  # refused or cut off: not an answer
        elif result.type == "succeeded":
            report.succeeded[entry.custom_id] = text_of(result.message)
        else:
            report.failed[entry.custom_id] = result.type
    return report


def run_batch(client: Client, items: list[BatchItem], **wait_kwargs: Any) -> BatchReport:
    batch_id = submit(client, items)
    wait(client, batch_id, **wait_kwargs)
    return collect(client, batch_id)
