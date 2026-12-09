import warnings
from typing import Annotated, Literal, TypeAlias, overload

from pydantic import BaseModel, Field, field_validator, model_validator

ReasoningEffort: TypeAlias = Literal[
    "none", "minimal", "low", "medium", "high", "xhigh", "max"
]
# OpenAI: auto/default/flex/fast/priority. Sail: asap/balanced/flex.
ServiceTier: TypeAlias = Literal[
    "auto", "default", "flex", "fast", "priority", "asap", "balanced"
]
ReasoningSupport: TypeAlias = Literal[
    "none", "minimal", "low", "medium", "high", "xhigh", "max", "numeric"
]
# Numeric effort is only accepted by providers that support it (Tinker).
FloatReasoningEffort: TypeAlias = Annotated[float, Field(ge=0.0, le=0.99)]
ReasoningEffortValue: TypeAlias = ReasoningEffort | FloatReasoningEffort


@overload
def named_reasoning_effort(effort: ReasoningEffortValue) -> ReasoningEffort: ...
@overload
def named_reasoning_effort(effort: None) -> None: ...
@overload
def named_reasoning_effort(
    effort: ReasoningEffortValue | Literal["default"] | None,
) -> ReasoningEffort | Literal["default"] | None: ...
def named_reasoning_effort(
    effort: ReasoningEffortValue | Literal["default"] | None,
) -> ReasoningEffort | Literal["default"] | None:
    """Narrow to a named effort level for providers that only accept those.

    APIModel.make_request already rejects numeric effort for such models; this
    keeps provider code type-safe and fails loudly if that gate is bypassed.
    """
    if isinstance(effort, (int, float)):
        raise TypeError(f"numeric reasoning_effort {effort!r} is not supported here")
    return effort


MediaResolution: TypeAlias = Literal[
    "media_resolution_low", "media_resolution_medium", "media_resolution_high"
]


def normalize_effort_aliases(data):
    """Resolve reasoning aliases without storing independent effort controls."""
    if not isinstance(data, dict):
        return data
    data = dict(data)
    if "global_effort" in data:
        warnings.warn(
            "global_effort is deprecated; use reasoning_effort (or effort)",
            DeprecationWarning,
            stacklevel=3,
        )
    supplied = [
        (name, data.get(name))
        for name in ("reasoning_effort", "effort", "global_effort")
        if data.get(name) not in (None, "default")
    ]
    if supplied:
        name, value = supplied[0]
        for alias, other in supplied[1:]:
            if value != other:
                raise ValueError(f"{alias} and {name} differ when both are provided")
        data["reasoning_effort"] = value
    else:
        data["reasoning_effort"] = "default"
    data.pop("effort", None)
    data.pop("global_effort", None)
    return data


class SamplingParams(BaseModel):
    temperature: float = 1.0  # more typical for new models
    top_p: float = 1.0
    json_mode: bool = False
    max_new_tokens: int = 2_048
    verbosity: Literal["low", "medium", "high"] | None = None
    reasoning_effort: ReasoningEffortValue | Literal["default"] = "default"
    thinking_budget: int | None = None
    logprobs: bool = False
    top_logprobs: int | None = None
    strict_tools: bool = True
    # Gemini 3 only - controls multimodal vision processing fidelity
    media_resolution: MediaResolution | None = None
    # Anthropic Opus 4.7+ only - advisory token budget for the full agentic loop.
    # Minimum 20_000 per Anthropic's API; we don't enforce that here.
    task_budget: int | None = None

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def normalize_reasoning_default(cls, value):
        return "default" if value is None else value

    @model_validator(mode="before")
    @classmethod
    def normalize_reasoning_aliases(cls, data):
        return normalize_effort_aliases(data)

    @classmethod
    def from_serialized(cls, data: dict) -> "SamplingParams":
        """Load sampling params saved by any lm-deluge version (e.g. response logs).

        Construction stays strict; this only migrates fields older versions
        wrote. Through 0.0.178, `global_effort` was a copy of `verbosity` (an
        output setting, not reasoning), and `verbosity` accepted none/minimal/
        xhigh/max, which OpenAI requests mapped to low or high.
        """
        data = dict(data)
        legacy_global = data.pop("global_effort", None)
        if data.get("verbosity") is None and legacy_global is not None:
            data["verbosity"] = legacy_global
        verbosity = data.get("verbosity")
        if isinstance(verbosity, str):
            data["verbosity"] = _LEGACY_VERBOSITY.get(verbosity, verbosity)
        return cls(**data)


_LEGACY_VERBOSITY = {"none": "low", "minimal": "low", "xhigh": "high", "max": "high"}
