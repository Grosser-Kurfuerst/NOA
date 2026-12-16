"""Explicit evaluator errors."""

from __future__ import annotations


class EvalError(RuntimeError):
    """Base error for the offline evaluator."""


class EvalInvalidError(EvalError):
    """Input or contract validation failed."""


class EvalBlockedError(EvalError):
    """Required input is missing or unusable."""


class EvalOutputExistsError(EvalError):
    """The requested output directory already exists."""
