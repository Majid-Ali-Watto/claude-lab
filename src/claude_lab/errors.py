"""Errors raised by the lab itself (library errors are passed through)."""


class LabError(Exception):
    """Base class for lab errors."""


class FeatureDisabledError(LabError):
    """The code needs a feature that LAB_FEATURE has not enabled."""


class CredentialsError(LabError):
    """The Claude credentials file is missing, unreadable or holds no token."""


class LoopLimitError(LabError):
    """A tool-use loop used all of its turns without a final answer."""


class UnusableReplyError(LabError):
    """The model refused, or its reply was cut off inside a tool call."""


class ValidationFailedError(LabError):
    """Model output still failed validation after every retry."""


class BudgetExceededError(LabError):
    """The spending cap was reached, so no further request was sent."""


class InputError(LabError, ValueError):
    """The user's input (a file, a batch) cannot be sent as it is."""


class BatchTimeoutError(LabError, TimeoutError):
    """A message batch did not finish in time."""


class AgentRunError(LabError):
    """The Agent SDK run failed (CLI missing, process error, error result)."""
