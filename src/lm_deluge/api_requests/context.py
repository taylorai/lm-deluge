import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal

import aiohttp

from ..config import SamplingParams
from ..prompt import CachePattern, Conversation
from ..reasoning import normalize_reasoning_effort
from ..tracker import StatusTracker
from ..warnings import maybe_warn
from .streaming import TextDeltaCallback

if TYPE_CHECKING:
    from pydantic import BaseModel

    from .message_threads import MessageThread

ThinkingPrefixMismatchBehavior = Literal["error", "drop_block"]


@dataclass
class RequestContext:
    """
    Encapsulates all the parameters needed for an API request.
    This reduces parameter shuttling and makes the request lifecycle clearer.
    """

    # Core request parameters
    task_id: int
    model_name: str
    prompt: Conversation
    sampling_params: SamplingParams

    # Request configuration
    attempts_left: int = 5
    request_timeout: int = 30
    # Immutable per-request retry state; copied independently for concurrent tasks.
    fallback_chain: tuple[str, ...] = ()
    fallback_position: int = 0
    fallback_attempted: frozenset[str] = frozenset()

    # Infrastructure
    status_tracker: StatusTracker | None = None
    # avoiding circular import
    results_arr: list[Any] | None = None  # list["APIRequestBase"]
    callback: Callable | None = None

    # Optional features
    tools: Sequence[Any] | None = None
    skills: Sequence[Any] | None = None  # Anthropic skills
    container_id: str | None = None  # Anthropic container ID for skills reuse
    output_schema: "type[BaseModel] | dict | None" = None
    cache: CachePattern | None = None
    cache_ttl: Literal["5m", "1h"] | None = None
    on_text_delta: TextDeltaCallback | None = None
    stream_round: int = 0
    use_responses_api: bool = False
    stateless_responses: bool | None = None
    background: bool = False
    service_tier: str | None = None
    extra_headers: dict[str, str] | None = None
    extra_body: dict[str, Any] | None = None
    thinking_prefix_mismatch: ThinkingPrefixMismatchBehavior = "error"
    force_local_mcp: bool = False
    # Anthropic message thread (beta); shared across retries and agent rounds.
    message_thread: "MessageThread | None" = None

    # Shared HTTP session (owned by the caller, not by this context)
    http_session: aiohttp.ClientSession | None = None

    # Retry state for providers that can resume work (Sail). The nonce seeds
    # idempotency keys; background response IDs are stored by idempotency key
    # so a timed-out attempt resumes polling instead of resubmitting. Both are
    # shared by copy(), so retries of one task see the same values.
    retry_nonce: str = field(default_factory=lambda: uuid.uuid4().hex)
    background_response_ids: dict[str, str] = field(default_factory=dict)

    # Computed properties
    cache_key: str = field(init=False)

    @cached_property
    def num_tokens(self):
        return self.prompt.count_tokens(self.sampling_params.max_new_tokens)

    def validate_request_config(self) -> None:
        """Reject provider/model option combinations that are known to 400."""
        from ..models import APIModel
        from .message_threads import supports_message_threads

        model = APIModel.from_registry(self.model_name)

        if self.message_thread is not None and not supports_message_threads(model):
            maybe_warn("WARN_MESSAGE_THREADS_UNSUPPORTED", model_name=self.model_name)

        if self.stateless_responses is not None and not self.use_responses_api:
            raise ValueError(
                "stateless_responses is only valid when use_responses_api=True"
            )

        if self.cache_ttl not in {None, "5m", "1h"}:
            raise ValueError("cache_ttl must be 5m, 1h, or None")

        effective_stateless = (
            self.stateless_responses
            if self.stateless_responses is not None
            else model.stateless_responses
        )
        if (
            self.use_responses_api
            and model.requires_stateless_responses
            and not effective_stateless
        ):
            raise ValueError(
                f"Model '{self.model_name}' requires stateless_responses=True"
            )
        if self.use_responses_api and self.background and effective_stateless:
            raise ValueError(
                "background=True is incompatible with stateless Responses requests"
            )

        if (
            self.service_tier
            and model.service_tiers
            and self.service_tier not in model.service_tiers
        ):
            raise ValueError(
                f"Model '{self.model_name}' does not support "
                f"service_tier='{self.service_tier}'. Supported tiers: "
                f"{', '.join(model.service_tiers)}."
            )
        if model.provider == "sail":
            # Omitted tiers: core models get asap (balanced when background),
            # flex-only models get flex.
            tier = self.service_tier
            if tier is None and model.service_tiers == ("flex",):
                tier = "flex"
            background = self.use_responses_api and self.background
            if tier == "flex" and not background:
                raise ValueError(
                    f"Sail's flex tier ('{self.model_name}') requires "
                    "use_responses_api=True and background=True."
                )
            if tier == "asap" and background:
                raise ValueError(
                    "Sail's asap tier does not support background=True; "
                    "set service_tier='balanced' or 'flex'."
                )
            # Background requests without a tier run on balanced or flex.
            queued_tier = tier or ("balanced" if background else None)
            first_turn_queue = {"balanced": 300, "flex": 3600}.get(queued_tier or "")
            if first_turn_queue and self.request_timeout < first_turn_queue:
                maybe_warn(
                    "WARN_SAIL_SHORT_TIMEOUT",
                    tier=queued_tier,
                    queue="5 minutes" if queued_tier == "balanced" else "1 hour",
                    timeout=self.request_timeout,
                    suggested=first_turn_queue,
                )

        # GPT-5.4+ and GPT-6.x Chat Completions accept function tools only with
        # reasoning disabled (verified live on OpenAI, Azure and Bedrock). Match on
        # the deployed model name (minus Bedrock's "us.openai." style prefix)
        # rather than the registry id.
        base_name = model.name.rsplit("openai.", 1)[-1]
        if (
            model.provider in {"openai", "azure", "bedrock"}
            and base_name.startswith(("gpt-5.4", "gpt-5.5", "gpt-5.6", "gpt-6"))
            and model.reasoning_model
            and model.supports_responses
            and not self.use_responses_api
            and (self.extra_body or {}).get("tools", self.tools)
        ):
            # Match the body builder and its final passthrough override.
            effort = normalize_reasoning_effort(
                model, self.sampling_params.reasoning_effort
            )
            effort = (self.extra_body or {}).get("reasoning_effort", effort)
            # A raw extra_body "none" can't disable reasoning on models
            # without a none level, so those still fail below.
            if effort == "none" and "none" in model.reasoning_efforts:
                return
            prefix = (
                f"Invalid config for model '{self.model_name}': OpenAI chat "
                "completions does not support function tools with reasoning enabled."
            )
            if "none" in model.reasoning_efforts:
                raise ValueError(
                    f"{prefix} Set use_responses_api=True or explicitly set "
                    "reasoning_effort='none'."
                )
            raise ValueError(
                f"{prefix} This model cannot disable reasoning, so set "
                "use_responses_api=True."
            )

    def maybe_callback(self, response, tracker):
        if not self.callback:
            return
        self.callback(response, tracker)

    def copy(self, **overrides):
        """Create a copy of this RequestContext with optional field overrides."""
        # Get all current field values
        current_values = {
            "task_id": self.task_id,
            "model_name": self.model_name,
            "prompt": self.prompt,
            "sampling_params": self.sampling_params,
            "attempts_left": self.attempts_left,
            "request_timeout": self.request_timeout,
            "fallback_chain": self.fallback_chain,
            "fallback_position": self.fallback_position,
            "fallback_attempted": self.fallback_attempted,
            "status_tracker": self.status_tracker,
            "results_arr": self.results_arr,
            "callback": self.callback,
            "tools": self.tools,
            "skills": self.skills,
            "container_id": self.container_id,
            "output_schema": self.output_schema,
            "cache": self.cache,
            "cache_ttl": self.cache_ttl,
            "on_text_delta": self.on_text_delta,
            "stream_round": self.stream_round,
            "use_responses_api": self.use_responses_api,
            "stateless_responses": self.stateless_responses,
            "background": self.background,
            "service_tier": self.service_tier,
            "extra_headers": self.extra_headers,
            "extra_body": self.extra_body,
            "thinking_prefix_mismatch": self.thinking_prefix_mismatch,
            "force_local_mcp": self.force_local_mcp,
            "message_thread": self.message_thread,
            "http_session": self.http_session,
            "retry_nonce": self.retry_nonce,
            "background_response_ids": self.background_response_ids,
        }

        # Update with any overrides
        current_values.update(overrides)

        return RequestContext(**current_values)  # type: ignore[arg-type]
