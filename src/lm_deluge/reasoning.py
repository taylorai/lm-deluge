"""Shared reasoning-effort normalization; providers only map supported wire values."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from .config import ReasoningEffort, ReasoningEffortValue
from .warnings import maybe_warn

if TYPE_CHECKING:
    from .models import APIModel


_REASONING_FALLBACKS: dict[ReasoningEffort, tuple[ReasoningEffort, ...]] = {
    "none": ("minimal", "low", "medium", "high", "xhigh", "max"),
    "minimal": ("none", "low", "medium", "high", "xhigh", "max"),
    "low": ("minimal", "medium", "none", "high", "xhigh", "max"),
    "medium": ("high", "low", "xhigh", "minimal", "max", "none"),
    "high": ("xhigh", "medium", "max", "low", "minimal", "none"),
    "xhigh": ("high", "max", "medium", "low", "minimal", "none"),
    "max": ("xhigh", "high", "medium", "low", "minimal", "none"),
}


def normalize_reasoning_effort(
    model: APIModel, effort: ReasoningEffortValue | Literal["default"] | None
) -> ReasoningEffortValue | Literal["default"]:
    """Preserve provider defaults and normalize unsupported levels consistently.

    Non-reasoning models retain their providers' existing ignore behavior. Numeric
    effort is gated even when a caller invokes a body builder directly.
    """
    model.check_reasoning_effort(effort)
    if effort is None or effort == "default":
        return "default"
    if isinstance(effort, (int, float)):
        return effort
    if effort in model.reasoning_efforts:
        return effort
    if not model.reasoning_model:
        return effort
    for replacement in _REASONING_FALLBACKS[effort]:
        if replacement in model.reasoning_efforts:
            maybe_warn(
                "WARN_REASONING_EFFORT_NORMALIZED",
                model_name=model.id,
                effort=effort,
                replacement=replacement,
            )
            return replacement
    raise ValueError(f"Model '{model.id}' supports no named reasoning efforts")
