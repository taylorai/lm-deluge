from __future__ import annotations

import asyncio
import random
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import (
    Any,
    AsyncGenerator,
    Awaitable,
    Callable,
    ClassVar,
    Literal,
    Sequence,
    cast,
    overload,
)

import aiohttp
import yaml
from pydantic import BaseModel, PrivateAttr
from pydantic.functional_validators import model_validator

from lm_deluge.api_requests.anthropic import (
    _is_claude_5_5_haiku,
    _is_claude_5_5_opus,
    _is_claude_5_5_sonnet,
    _is_claude_fable_51_or_newer,
)
from lm_deluge.api_requests.openai import stream_chat
from lm_deluge.batches import (
    submit_batches_anthropic,
    submit_batches_gemini,
    submit_batches_oa,
    wait_for_batch_completion_async,
)
from lm_deluge.prompt import (
    CachePattern,
    Conversation,
    Message,
    Part,
    Prompt,
    ToolResult,
    prompts_to_conversations,
)
from lm_deluge.tool import MCPServer, Skill, Tool, execute_tool_calls

from ..api_requests.base import APIResponse
from ..api_requests.context import RequestContext, ThinkingPrefixMismatchBehavior
from ..api_requests.message_threads import MessageThread
from ..api_requests.streaming import (
    StreamEventCallback,
    TextDeltaCallback,
    TextDeltaEvent,
    resolve_stream_callback,
)
from ..config import (
    ReasoningEffort,
    ReasoningEffortValue,
    SamplingParams,
    ServiceTier,
    normalize_effort_aliases,
)
from ..models import APIModel, register_model, registry
from ..models.tinker import TINKER_API_BASE, TINKER_API_KEY_ENV_VAR
from ..tracker import StatusTracker


@dataclass
class AgentLoopResponse:
    """Wrapper for agent loop results to distinguish from single request results."""

    conversation: Conversation
    final_response: APIResponse


# Type alias for agent loop callbacks
AgentLoopCallback = Callable[[Conversation, APIResponse, int], Awaitable[None]]
MaxTurnsWarning = Literal["omit", "ephemeral", "retain"]


def _truncate(s: str, max_len: int = 200) -> str:
    """Truncate a string for verbose output."""
    if len(s) <= max_len:
        return s
    return s[: max_len - 3] + "..."


class _TokenBudgetExceeded(ValueError):
    """Raised when a request can never fit within the TPM budget."""

    pass


def _compute_wait(tracker: StatusTracker, num_tokens: int) -> float:
    """Estimate how long to sleep before RPM/TPM capacity is available."""
    rpm_deficit = max(0.0, 1.0 - tracker.available_request_capacity)
    tpm_deficit = max(0.0, num_tokens - tracker.available_token_capacity)
    rpm_wait = (
        (rpm_deficit / tracker.max_requests_per_minute) * 60.0
        if rpm_deficit > 0
        else 0.0
    )
    tpm_wait = (
        (tpm_deficit / tracker.max_tokens_per_minute) * 60.0 if tpm_deficit > 0 else 0.0
    )
    return max(0.001, min(max(rpm_wait, tpm_wait), 5.0))


def _format_tool_call(tc) -> str:
    """Format a tool call for verbose output."""
    args_str = ", ".join(
        f"{k}={_truncate(repr(v), 80)}" for k, v in tc.arguments.items()
    )
    return f"{tc.name}({args_str})"


def _format_tool_result(result: str | dict | list) -> str:
    """Format a tool result for verbose output."""
    if isinstance(result, str):
        return _truncate(result, 300)
    else:
        import json

        return _truncate(json.dumps(result), 300)


# TODO: add optional max_input_tokens to client so we can reject long prompts to prevent abuse


def _resolve_message_thread(
    message_thread: bool | MessageThread,
) -> MessageThread | None:
    if isinstance(message_thread, MessageThread):
        return message_thread
    return MessageThread() if message_thread else None


class _LLMClient(BaseModel):
    """
    Internal LLMClient implementation using Pydantic.
    Keeps all validation, serialization, and existing functionality.
    """

    _REASONING_SUFFIXES: ClassVar[
        dict[str, Literal["low", "medium", "high", "xhigh", "minimal", "none", "max"]]
    ] = {
        "-low": "low",
        "-medium": "medium",
        "-high": "high",
        "-xhigh": "xhigh",
        "-max": "max",
        "-minimal": "minimal",
        "-none": "none",
    }

    model_names: str | list[str] = ["gpt-4.1-mini"]
    name: str | None = None
    max_requests_per_minute: int = 1_000
    max_tokens_per_minute: int = 500_000
    max_concurrent_requests: int = 225
    sampling_params: list[SamplingParams] = []
    model_weights: list[float] | Literal["uniform", "dynamic"] = "uniform"
    # Ordered retry chain, appended to model_names with zero initial weight.
    fallback_models: list[str] = []
    max_attempts: int = 5
    request_timeout: int = 30
    cache: Any = None
    cache_ttl: Literal["5m", "1h"] | None = None
    extra_headers: dict[str, str] | None = None
    extra_body: dict[str, Any] | None = None
    thinking_prefix_mismatch: ThinkingPrefixMismatchBehavior = "error"
    use_responses_api: bool = False
    stateless_responses: bool | None = None
    background: bool = False
    # sampling params - if provided, and sampling_params is not,
    # these override the defaults
    temperature: float = 1.0
    top_p: float = 1.0
    json_mode: bool = False
    max_new_tokens: int = 512
    reasoning_effort: ReasoningEffortValue | Literal["default"] = "default"
    verbosity: Literal["low", "medium", "high"] | None = None
    thinking_budget: int | None = None
    task_budget: int | None = None
    logprobs: bool = False
    top_logprobs: int | None = None
    force_local_mcp: bool = False

    # Progress configuration
    progress: Literal["rich", "tqdm", "manual"] = "rich"

    # Postprocessing - run on every APIResponse
    postprocess: Callable[[APIResponse], APIResponse] | None = None

    # Internal state for async task handling
    _next_task_id: int = PrivateAttr(default=0)
    _tasks: dict[int, asyncio.Task] = PrivateAttr(default_factory=dict)
    _results: dict[int, APIResponse | AgentLoopResponse] = PrivateAttr(
        default_factory=dict
    )
    _tracker: StatusTracker | None = PrivateAttr(default=None)
    _tracker_users: int = PrivateAttr(default=0)
    _tracker_auto_close: bool = PrivateAttr(default=False)
    _capacity_lock: asyncio.Lock = PrivateAttr(default_factory=asyncio.Lock)
    _blocklisted_models: set[str] = PrivateAttr(default_factory=set)

    @asynccontextmanager
    async def _scoped_http_session(self):
        """Create a shared aiohttp session scoped to a batch operation.

        The connector is given headroom above max_concurrent_requests so that
        aiohttp's internal queue never becomes the hidden bottleneck — requests
        wait in our capacity-check loop instead, where they're visible in the
        progress display.
        """
        headroom = max(self.max_concurrent_requests // 2, 50)
        pool_limit = self.max_concurrent_requests + headroom
        connector = aiohttp.TCPConnector(
            limit=pool_limit,
            limit_per_host=pool_limit,
            keepalive_timeout=30,
            enable_cleanup_closed=True,
        )
        session = aiohttp.ClientSession(connector=connector)
        try:
            yield session
        finally:
            await session.close()

    # usage
    def print_usage(self):
        if self._tracker:
            self._tracker.log_usage()

    # Progress management for queueing API
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        self.close()

    def open(self, total: int | None = None, show_progress: bool = True):
        self._tracker_users = 0
        self._tracker_auto_close = False
        self._tracker = StatusTracker(
            max_requests_per_minute=self.max_requests_per_minute,
            max_tokens_per_minute=self.max_tokens_per_minute,
            max_concurrent_requests=self.max_concurrent_requests,
            client_name=self.name or "LLMClient",
            progress_style=self.progress,
            use_progress_bar=show_progress,
        )
        self._tracker.init_progress_bar(total)
        return self

    def close(self):
        if self._tracker:
            self._tracker.log_final_status()
            self._tracker = None

    def reset_tracker(self):
        """Reset tracker by closing and reopening with fresh state.

        Useful when reusing a client across multiple batches and you want
        the progress bar to start from 0 instead of showing cumulative totals.
        """
        if self._tracker is None:
            return

        # Close existing tracker (including progress bar)
        show_progress = self._tracker.use_progress_bar
        self.close()

        # Create fresh tracker
        self.open(total=0, show_progress=show_progress)

    # NEW! Builder methods
    def with_model(self, model: str):
        self._update_models([model])
        return self

    def with_models(self, models: list[str]):
        self._update_models(models)
        return self

    def _update_models(self, models: list[str]) -> None:
        normalized, per_model_efforts = self._normalize_model_names(models)
        if self.reasoning_effort == "default":
            unique_efforts: set[ReasoningEffort | Literal["default"]] = {
                eff for eff in per_model_efforts if eff != "default"
            }
            if len(normalized) == 1 and per_model_efforts[0] != "default":
                self.reasoning_effort = per_model_efforts[0]
            elif (
                len(unique_efforts) == 1
                and len(unique_efforts) != 0
                and "default" not in per_model_efforts
            ):
                self.reasoning_effort = next(iter(unique_efforts))
        fallbacks = [m for m in self.fallback_models if m not in normalized]
        self.model_names = normalized + fallbacks
        self._align_sampling_params(per_model_efforts)
        if fallbacks:
            self.model_weights = [1 / len(normalized) for _ in normalized] + [
                0.0 for _ in fallbacks
            ]
        else:
            self._reset_model_weights()
        self._check_reasoning_efforts()

    def _check_reasoning_efforts(self) -> None:
        for model_name, sp in zip(self.model_names, self.sampling_params):
            registry[model_name].check_reasoning_effort(sp.reasoning_effort)

    def _normalize_model_names(
        self, models: list[str]
    ) -> tuple[
        list[str],
        list[ReasoningEffort | Literal["default"]],
    ]:
        normalized: list[str] = []
        efforts: list[ReasoningEffort | Literal["default"]] = []

        for name in models:
            base_name = self.__class__._preprocess_model_name(name)
            trimmed_name, effort = self.__class__._strip_reasoning_suffix_if_registered(
                base_name
            )
            normalized.append(trimmed_name)
            efforts.append(effort)

        return normalized, efforts

    def _align_sampling_params(
        self,
        per_model_efforts: list[ReasoningEffort | Literal["default"]],
    ) -> None:
        if len(per_model_efforts) < len(self.model_names):
            per_model_efforts = per_model_efforts.copy()
            per_model_efforts.extend(
                "default" for _ in range(len(self.model_names) - len(per_model_efforts))
            )

        if not self.model_names:
            self.sampling_params = []
            return

        if not self.sampling_params:
            self.sampling_params = []

        if len(self.sampling_params) == 0:
            for _ in self.model_names:
                self.sampling_params.append(
                    SamplingParams(
                        temperature=self.temperature,
                        top_p=self.top_p,
                        json_mode=self.json_mode,
                        max_new_tokens=self.max_new_tokens,
                        verbosity=self.verbosity,
                        reasoning_effort=self.reasoning_effort,
                        thinking_budget=self.thinking_budget,
                        task_budget=self.task_budget,
                        logprobs=self.logprobs,
                        top_logprobs=self.top_logprobs,
                    )
                )
        elif len(self.sampling_params) == 1 and len(self.model_names) > 1:
            base_param = self.sampling_params[0]
            self.sampling_params = [
                base_param.model_copy(deep=True) for _ in self.model_names
            ]
        elif len(self.sampling_params) != len(self.model_names):
            base_param = self.sampling_params[0]
            self.sampling_params = [
                base_param.model_copy(deep=True) for _ in self.model_names
            ]

        if self.reasoning_effort != "default":
            for sp in self.sampling_params:
                sp.reasoning_effort = self.reasoning_effort
        else:
            for sp, effort in zip(self.sampling_params, per_model_efforts):
                if effort != "default":
                    sp.reasoning_effort = effort

    def _reset_model_weights(self) -> None:
        if not self.model_names:
            self.model_weights = []
            return

        if isinstance(self.model_weights, list):
            if len(self.model_weights) == len(self.model_names) and any(
                self.model_weights
            ):
                total = sum(self.model_weights)
                if total == 0:
                    self.model_weights = [
                        1 / len(self.model_names) for _ in self.model_names
                    ]
                else:
                    self.model_weights = [w / total for w in self.model_weights]
                return
        # Fallback to uniform distribution
        self.model_weights = [1 / len(self.model_names) for _ in self.model_names]

    def with_limits(
        self,
        max_requests_per_minute: int | None = None,
        max_tokens_per_minute: int | None = None,
        max_concurrent_requests: int | None = None,
    ):
        if max_requests_per_minute:
            self.max_requests_per_minute = max_requests_per_minute
        if max_tokens_per_minute:
            self.max_tokens_per_minute = max_tokens_per_minute
        if max_concurrent_requests:
            self.max_concurrent_requests = max_concurrent_requests
        return self

    def _get_tracker(self) -> StatusTracker:
        if self._tracker is None:
            self.open()
        assert self._tracker is not None, "should have tracker now"
        return self._tracker

    def _acquire_tracker(self, show_progress: bool = True) -> StatusTracker:
        """Keep an automatically opened tracker alive until its last user exits."""
        if self._tracker is None:
            self.open(total=0, show_progress=show_progress)
            self._tracker_auto_close = True
        assert self._tracker is not None
        self._tracker_users += 1
        return self._tracker

    def _release_tracker(self, tracker: StatusTracker):
        # A user may explicitly close or replace the tracker while work runs.
        if self._tracker is not tracker:
            return
        self._tracker_users -= 1
        if self._tracker_users == 0 and self._tracker_auto_close:
            self.close()

    @property
    def models(self):
        return self.model_names  # why? idk

    @staticmethod
    def _preprocess_tinker_model(model_name: str) -> str:
        if model_name.startswith("tinker://"):
            model_id = model_name
            if model_id not in registry:
                register_model(
                    id=model_name,
                    name=model_name,
                    api_base=TINKER_API_BASE,
                    api_key_env_var=TINKER_API_KEY_ENV_VAR,
                    api_spec="openai",
                    provider="tinker",
                    supports_json=False,  # Tinker ignores response_format
                    # Effort support depends on the checkpoint's base model
                    # (Inkling: named or float; Qwen: bool only), so only
                    # send it only when the caller asks.
                    reasoning_efforts=(
                        "none",
                        "minimal",
                        "low",
                        "medium",
                        "high",
                        "xhigh",
                        "numeric",
                    ),
                    omit_default_sampling_params=True,
                    supports_logprobs=False,
                    supports_responses=False,
                    input_cost=0,  # Unknown costs for arbitrary tinker models
                    cached_input_cost=0,
                    cache_write_cost=0,
                    output_cost=0,
                )

        return model_name

    @staticmethod
    def _preprocess_openrouter_model(model_name: str) -> str:
        """Process openrouter: prefix and register model if needed."""
        if model_name.startswith("openrouter:"):
            slug = model_name.split(":", 1)[1]  # Everything after "openrouter:"
            # Create a unique id by replacing slashes with hyphens
            model_id = f"openrouter-{slug.replace('/', '-')}"

            # Register the model if not already in registry
            if model_id not in registry:
                register_model(
                    id=model_id,
                    name=slug,  # The full slug sent to OpenRouter API (e.g., "openrouter/andromeda-alpha")
                    api_base="https://openrouter.ai/api/v1",
                    api_key_env_var="OPENROUTER_API_KEY",
                    api_spec="openai",
                    supports_json=True,
                    supports_logprobs=False,
                    supports_responses=False,
                    input_cost=0,  # Unknown costs for generic models
                    cached_input_cost=0,
                    cache_write_cost=0,
                    output_cost=0,
                )

            return model_id
        else:
            return model_name

    @staticmethod
    def _preprocess_nvidia_model(model_name: str) -> str:
        """Process nvidia: prefix and register catalog models if needed."""
        if model_name.startswith("nvidia:"):
            slug = model_name.split(":", 1)[1]
            model_id = f"nvidia-{slug.replace('/', '-')}"

            if model_id not in registry:
                register_model(
                    id=model_id,
                    name=slug,
                    api_base="https://integrate.api.nvidia.com/v1",
                    api_key_env_var="NVIDIA_API_KEY",
                    api_spec="nvidia",
                    provider="nvidia",
                    supports_json=False,
                    supports_logprobs=False,
                    supports_responses=False,
                    input_cost=0,
                    cached_input_cost=0,
                    cache_write_cost=0,
                    output_cost=0,
                )

            return model_id
        return model_name

    @classmethod
    def _preprocess_model_name(cls, model_name: str) -> str:
        """Apply dynamic model registration prefixes in a consistent order."""
        model_name = cls._preprocess_openrouter_model(model_name)
        model_name = cls._preprocess_nvidia_model(model_name)
        return cls._preprocess_tinker_model(model_name)

    @model_validator(mode="before")
    @classmethod
    def fix_lists(cls, data):
        if not isinstance(data, dict):
            return data

        data = normalize_effort_aliases(data)

        # Process model_names - handle both strings and lists
        model_names = data.get("model_names")

        if isinstance(model_names, str):
            # Single model as string
            model_name = cls._preprocess_model_name(model_names)

            # Then handle reasoning effort suffix (e.g., "gpt-5-high")
            model_name, effort = cls._strip_reasoning_suffix_if_registered(model_name)
            if effort != "default" and data.get("reasoning_effort") in (
                None,
                "default",
            ):
                data["reasoning_effort"] = effort

            data["model_names"] = [model_name]

        elif isinstance(model_names, list):
            # List of models - process each one
            processed_models = []
            for model_name in model_names:
                processed_model = cls._preprocess_model_name(model_name)
                processed_model, _ = cls._strip_reasoning_suffix_if_registered(
                    processed_model
                )
                processed_models.append(processed_model)
            data["model_names"] = processed_models

        fallback_models = data.get("fallback_models") or []
        if isinstance(fallback_models, str):
            fallback_models = [fallback_models]
        if fallback_models:
            primary_models = list(
                data.get("model_names", cls.model_fields["model_names"].default)
            )
            fallbacks: list[str] = []
            for model_name in fallback_models:
                processed_model = cls._preprocess_model_name(model_name)
                processed_model, _ = cls._strip_reasoning_suffix_if_registered(
                    processed_model
                )
                if processed_model not in fallbacks:
                    fallbacks.append(processed_model)
            data["fallback_models"] = fallbacks
            added_fallbacks = [m for m in fallbacks if m not in primary_models]
            data["model_names"] = primary_models + added_fallbacks
            weights = data.get("model_weights", "uniform")
            if weights == "uniform":
                weights = [1.0 for _ in primary_models]
            if isinstance(weights, list) and len(weights) == len(primary_models):
                data["model_weights"] = list(weights) + [0.0 for _ in added_fallbacks]
            sampling_params = data.get("sampling_params")
            if (
                isinstance(sampling_params, list)
                and len(sampling_params) > 1
                and len(sampling_params) == len(primary_models)
            ):
                data["sampling_params"] = sampling_params + [
                    sampling_params[0].model_copy(deep=True) for _ in added_fallbacks
                ]

        if not isinstance(data.get("sampling_params", []), list):
            data["sampling_params"] = [data["sampling_params"]]
        if "sampling_params" not in data or len(data.get("sampling_params", [])) == 0:
            data["sampling_params"] = [
                SamplingParams(
                    temperature=data.get("temperature", 1.0),
                    top_p=data.get("top_p", 1.0),
                    json_mode=data.get("json_mode", False),
                    max_new_tokens=data.get("max_new_tokens", 512),
                    verbosity=data.get("verbosity", None),
                    reasoning_effort=data.get("reasoning_effort", "default"),
                    thinking_budget=data.get("thinking_budget", None),
                    task_budget=data.get("task_budget", None),
                    logprobs=data.get("logprobs", False),
                    top_logprobs=data.get("top_logprobs", None),
                )
            ]
        if len(data["model_names"]) > 1 and len(data["sampling_params"]) == 1:
            data["sampling_params"] = data["sampling_params"] * len(data["model_names"])
        return data

    @classmethod
    def _strip_reasoning_suffix_if_registered(
        cls, model_name: str
    ) -> tuple[
        str,
        ReasoningEffort | Literal["default"],
    ]:
        """Remove reasoning suffix only when the trimmed model already exists."""
        # Canonical model ids can themselves end in an effort-like suffix
        # (e.g. an id ending in "-max"). Exact registry matches always win.
        if model_name in registry:
            return model_name, "default"
        for suffix, effort in cls._REASONING_SUFFIXES.items():
            if model_name.endswith(suffix) and len(model_name) > len(suffix):
                candidate = model_name[: -len(suffix)]
                if candidate in registry:
                    return candidate, effort
        return model_name, "default"

    @model_validator(mode="after")
    def validate_client(self) -> _LLMClient:
        if isinstance(self.model_names, str):
            self.model_names = [self.model_names]
        if any(m not in registry for m in self.model_names):
            print("got model names:", self.model_names)
            raise ValueError("all model_names must be in registry")
        if isinstance(self.sampling_params, SamplingParams):
            self.sampling_params = [self.sampling_params for _ in self.model_names]
        elif len(self.sampling_params) != len(self.model_names):
            raise ValueError("# models and # sampling params must match")
        if self.model_weights == "uniform":
            self.model_weights = [1 / len(self.model_names) for _ in self.model_names]
        elif self.model_weights == "dynamic":
            raise NotImplementedError("dynamic model weights not implemented yet")
        if self.model_weights and not any(w > 0 for w in self.model_weights):
            raise ValueError("at least one model must have a positive weight")
        # normalize weights
        self.model_weights = [w / sum(self.model_weights) for w in self.model_weights]

        self._check_reasoning_efforts()

        # background mode only allowed for responses api
        if self.background:
            assert self.use_responses_api, (
                "background mode only allowed for responses api"
            )

        if self.stateless_responses is not None and not self.use_responses_api:
            raise ValueError(
                "stateless_responses is only valid when use_responses_api=True"
            )

        for model_name in self.model_names:
            model = registry[model_name]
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
                    f"Model '{model_name}' requires stateless_responses=True"
                )
            if self.use_responses_api and self.background and effective_stateless:
                raise ValueError(
                    "background=True is incompatible with stateless Responses "
                    f"requests for model '{model_name}'"
                )

        # codex models require responses api
        for model_name in self.model_names:
            if "codex" in model_name.lower() and not self.use_responses_api:
                raise ValueError(
                    f"Model '{model_name}' requires use_responses_api=True. "
                    "Codex models are only available via the Responses API."
                )

        # Auto-generate name if not provided
        if self.name is None:
            weighted_models = [
                m for m, w in zip(self.model_names, self.model_weights) if w > 0
            ]
            if len(weighted_models) == 1:
                self.name = weighted_models[0]
            else:
                self.name = "LLMClient"

        # Validate logprobs settings across all sampling params
        if self.logprobs or any(sp.logprobs for sp in self.sampling_params):
            if not all(registry[model].supports_logprobs for model in self.models):
                raise ValueError(
                    "logprobs can only be enabled if all models support it."
                )
            for sp in self.sampling_params:
                sp.logprobs = True
                if sp.top_logprobs and not (0 <= sp.top_logprobs <= 20):
                    raise ValueError("top_logprobs must be 0-20")
                if sp.top_logprobs and sp.max_new_tokens > 10:
                    print(
                        "WARNING: using top_logprobs can result in very large outputs. consider limiting max_new_tokens."
                    )
                # set top_logprobs for each sp if provided and not set
                if self.top_logprobs and not sp.top_logprobs:
                    sp.top_logprobs = self.top_logprobs
        return self

    @classmethod
    def from_dict(cls, config_dict: dict):
        if isinstance(config_dict["sampling_params"], list):
            config_dict["sampling_params"] = [
                SamplingParams(**x) for x in config_dict["sampling_params"]
            ]
        else:
            config_dict["sampling_params"] = SamplingParams(
                **config_dict["sampling_params"]
            )

        return cls(**config_dict)

    @classmethod
    def from_yaml(cls, file_path: str):
        config_dict = yaml.safe_load(open(file_path))
        return cls.from_dict(config_dict)

    def _select_model(self):
        """Select a model using weighted random selection, excluding blocklisted models."""
        assert isinstance(self.model_weights, list)

        # Filter out blocklisted models
        available_indices = [
            i for i, m in enumerate(self.models) if m not in self._blocklisted_models
        ]
        if not available_indices:
            raise RuntimeError(
                "All models have been blocklisted due to errors. "
                f"Blocklisted: {self._blocklisted_models}"
            )

        chosen_idx = self._choose_model_index(available_indices)
        return self.models[chosen_idx], self.sampling_params[chosen_idx]

    def _choose_model_index(self, indices: list[int]) -> int:
        """Pick by weight, using zero-weight (fallback) models only when no
        weighted model is among the candidates."""
        assert isinstance(self.model_weights, list)
        weighted = [i for i in indices if self.model_weights[i] > 0]
        if not weighted:
            return random.choice(indices)
        weights = [self.model_weights[i] for i in weighted]
        return random.choices(weighted, weights=weights)[0]

    def _select_different_model(self, current_model: str):
        """Select a model different from the provided one, excluding blocklisted models."""
        other_models = [
            m
            for m in self.models
            if m != current_model and m not in self._blocklisted_models
        ]
        if not other_models:
            # No other models available, return current if not blocklisted
            if current_model not in self._blocklisted_models:
                return current_model, self.sampling_params[
                    self.models.index(current_model)
                ]
            raise RuntimeError(
                "All models have been blocklisted due to errors. "
                f"Blocklisted: {self._blocklisted_models}"
            )

        other_indices = [self.models.index(m) for m in other_models]
        chosen_idx = self._choose_model_index(other_indices)
        return self.models[chosen_idx], self.sampling_params[chosen_idx]

    def _initialize_fallback_chain(self, context: RequestContext) -> RequestContext:
        if not self.fallback_models or context.fallback_chain:
            return context
        chain = (context.model_name,) + tuple(
            m for m in self.fallback_models if m != context.model_name
        )
        return context.copy(
            fallback_chain=chain,
            attempts_left=max(context.attempts_left, len(chain)),
            use_responses_api=self._fallback_uses_responses(
                context.model_name, context
            ),
        )

    def _skip_blocklisted_fallback(self, context: RequestContext) -> RequestContext:
        # Agent rounds restart at the primary, which may have been blocklisted
        # by an earlier round or a concurrent request. Moving past it doesn't
        # consume an attempt.
        if (
            not context.fallback_chain
            or context.model_name not in self._blocklisted_models
        ):
            return context
        chain = context.fallback_chain
        for offset in range(1, len(chain)):
            position = (context.fallback_position + offset) % len(chain)
            model_name = chain[position]
            if model_name not in self._blocklisted_models:
                return context.copy(
                    model_name=model_name,
                    sampling_params=self.sampling_params[self.models.index(model_name)],
                    fallback_position=position,
                    use_responses_api=self._fallback_uses_responses(
                        model_name, context
                    ),
                )
        return context

    def _fallback_uses_responses(
        self, model_name: str, context: RequestContext
    ) -> bool:
        # TODO: start from context.use_responses_api rather than the client
        # setting, so a hand-built context's transport choice is preserved.
        model = APIModel.from_registry(model_name)
        # Fallback reasoning models with tools need Responses even when the
        # primary (e.g. Claude) was configured with use_responses_api=False.
        return self.use_responses_api or bool(
            model_name in self.fallback_models
            and model.supports_responses
            and model.reasoning_model
            and context.tools
        )

    def _fallback_retry_context(
        self, context: RequestContext, switch: bool
    ) -> RequestContext | None:
        attempted = context.fallback_attempted | {context.model_name}
        untried = set(context.fallback_chain) - attempted - self._blocklisted_models
        # Reserve one remaining attempt for each untried model. This is the only
        # case where a same-model error advances, rather than exhausting the budget.
        switch = switch or context.attempts_left - 1 <= len(untried)
        position = context.fallback_position
        if switch:
            for offset in range(1, len(context.fallback_chain) + 1):
                candidate = (position + offset) % len(context.fallback_chain)
                if context.fallback_chain[candidate] not in self._blocklisted_models:
                    position = candidate
                    break
            else:
                return None
        model_name = context.fallback_chain[position]
        return context.copy(
            model_name=model_name,
            # TODO: keep context.sampling_params when staying on the same model;
            # a name lookup picks the first entry when a model is listed twice.
            sampling_params=self.sampling_params[self.models.index(model_name)],
            attempts_left=context.attempts_left - 1,
            fallback_position=position,
            fallback_attempted=frozenset(attempted),
            use_responses_api=self._fallback_uses_responses(model_name, context),
        )

    def _resolve_model(
        self, prefer_model: str | None, prompt: Prompt
    ) -> tuple[str, SamplingParams]:
        """Resolve which model to use based on prefer_model parameter.

        Args:
            prefer_model: Model name to prefer, or "last" to use prompt.model_used
            prompt: The prompt (Conversation) being sent

        Returns:
            Tuple of (model_name, sampling_params)
        """
        # Handle "last" sentinel - use conversation's model_used
        if (
            prefer_model == "last"
            and isinstance(prompt, Conversation)
            and prompt.model_used
        ):
            prefer_model = prompt.model_used

        # If we have a preferred model that's valid and not blocklisted, use it
        if (
            prefer_model
            and prefer_model != "last"
            and prefer_model in self.models
            and prefer_model not in self._blocklisted_models
        ):
            return prefer_model, self.sampling_params[self.models.index(prefer_model)]

        # Fall back to weighted random selection (excluding blocklisted)
        return self._select_model()

    async def _consume_rate_capacity(self, num_tokens: int, tracker: StatusTracker):
        """Wait until RPM + TPM buckets can serve this request, then consume."""
        if num_tokens > tracker.max_tokens_per_minute:
            raise _TokenBudgetExceeded(
                f"Request requires ~{num_tokens:,} tokens (prompt + max_new_tokens) "
                f"but max_tokens_per_minute is set to {tracker.max_tokens_per_minute:,}. "
                f"This request can never be fulfilled. Either increase max_tokens_per_minute "
                f"(via LLMClient(..., max_tokens_per_minute=...)) or reduce the prompt size / max_new_tokens."
            )
        while True:
            # Enforce cooldown first, regardless of current capacity.
            cooldown = tracker.seconds_to_pause
            if cooldown > 0:
                # Only print once per cooldown event across all waiting tasks.
                cid = tracker._cooldown_print_id
                if cid != tracker._cooldown_last_printed_id:
                    tracker._cooldown_last_printed_id = cid
                    print(f"Rate limited — pausing for {cooldown:.0f}s")
                await asyncio.sleep(cooldown)
                continue

            async with self._capacity_lock:
                tracker.update_capacity()
                if (
                    tracker.available_request_capacity >= 1
                    and tracker.available_token_capacity >= num_tokens
                ):
                    tracker.available_request_capacity -= 1
                    tracker.available_token_capacity -= num_tokens
                    tracker.set_limiting_factor(None)
                    return
                # Set limiting factor for progress display
                if tracker.available_request_capacity < 1:
                    tracker.set_limiting_factor("Requests")
                else:
                    tracker.set_limiting_factor("Tokens")
                wait = _compute_wait(tracker, num_tokens)
            await asyncio.sleep(wait)

    async def process_single_request(
        self, context: RequestContext, retry_queue: asyncio.Queue | None = None
    ) -> APIResponse:
        """Handle caching and single HTTP call for a request. Failed requests go to retry queue."""

        context = self._skip_blocklisted_fallback(
            self._initialize_fallback_chain(context)
        )

        # Check cache first
        def _maybe_postprocess(response: APIResponse):
            if self.postprocess:
                return self.postprocess(response)
            return response

        if self.cache:
            # print(f"DEBUG: Checking cache for prompt with {len(context.prompt.messages)} messages")
            cached = self.cache.get(context.prompt)
            if cached:
                # TODO: cache hits skip on_text_delta, so a callback-driven UI
                # shows nothing for this round; consider emitting the cached
                # completion as a single text event.
                # print(f"DEBUG: Cache HIT! Returning cached response")
                cached.local_cache_hit = True
                if context.status_tracker:
                    context.status_tracker.task_succeeded(context.task_id)
                return _maybe_postprocess(cached)
            else:
                # print(f"DEBUG: Cache MISS")
                pass

        # Execute single request
        assert context.status_tracker
        context.status_tracker.update_pbar()
        model_obj = APIModel.from_registry(context.model_name)
        request = model_obj.make_request(context)
        attempts_before_execution = context.attempts_left
        response = await request.execute_once()
        if response.is_error and context.on_text_delta is not None:
            await context.on_text_delta(
                TextDeltaEvent(
                    "reset",
                    context.stream_round,
                    context.model_name,
                    task_id=context.task_id,
                )
            )

        # Handle successful response
        if not response.is_error:
            context.status_tracker.task_succeeded(context.task_id)
            context.status_tracker.track_usage(response)
            # Cache successful responses immediately
            if self.cache and response.completion:
                # print(f"DEBUG: Caching successful response")
                self.cache.put(context.prompt, response)
            # Call callback if provided
            context.maybe_callback(response, context.status_tracker)
            return _maybe_postprocess(response)

        # Handle error response - add to retry queue if available
        # First, check if this model should be blocklisted (unrecoverable error)
        if response.give_up_if_no_other_models:
            self._blocklisted_models.add(context.model_name)

        # Providers can set attempts_left=0 for a permanent, model-specific
        # error. Still try untried fallbacks, using the original bounded budget.
        force_fallback = bool(
            context.fallback_chain
            and context.attempts_left <= 0
            and set(context.fallback_chain)
            - context.fallback_attempted
            - {context.model_name}
            - self._blocklisted_models
        )
        if force_fallback:
            context.attempts_left = attempts_before_execution

        if retry_queue and context.attempts_left > 1:
            # Decide whether to retry with a different model
            if context.fallback_chain:
                retry_context = self._fallback_retry_context(
                    context,
                    bool(response.retry_with_different_model)
                    or force_fallback
                    or context.model_name in self._blocklisted_models,
                )
            elif response.retry_with_different_model and len(self.models) > 1:
                # Switch to different model for retry
                try:
                    new_model, new_sp = self._select_different_model(context.model_name)
                    retry_context = context.copy(
                        model_name=new_model,
                        sampling_params=new_sp,
                        attempts_left=context.attempts_left - 1,
                    )
                except RuntimeError:
                    # All models blocklisted, can't retry
                    retry_context = None
            else:
                # Retry with same model (if not blocklisted)
                if context.model_name in self._blocklisted_models:
                    # Current model is blocklisted, try a different one
                    try:
                        new_model, new_sp = self._select_different_model(
                            context.model_name
                        )
                        retry_context = context.copy(
                            model_name=new_model,
                            sampling_params=new_sp,
                            attempts_left=context.attempts_left - 1,
                        )
                    except RuntimeError:
                        retry_context = None
                else:
                    retry_context = context.copy(
                        attempts_left=context.attempts_left - 1
                    )

            # If we have a valid retry context, queue it
            if retry_context is not None:
                # Print error message for debugging
                error_msg = (
                    f"😔 Error task {context.task_id}. Model: {response.model_internal}"
                )
                if response.status_code:
                    error_msg += f" Code: {response.status_code},"
                retry_text = (
                    f"Retrying with {retry_context.model_name}..."
                    if retry_context.model_name != context.model_name
                    else "Retrying..."
                )
                error_msg += f" Message: {response.error_message}. {retry_text}"
                print(error_msg)

                # Add to retry queue for later processing
                await retry_queue.put(retry_context)
                return _maybe_postprocess(response)  # Return the error response for now
            # else: fall through to final failure handling

        # No retries left or no retry queue - final failure
        context.status_tracker.task_failed(context.task_id)
        # Track usage even for failed requests if they made an API call
        context.status_tracker.track_usage(response)
        context.maybe_callback(response, context.status_tracker)

        # Print final error message
        error_msg = f"Error task {context.task_id}. Model: {response.model_internal}"
        if response.status_code:
            error_msg += f" Code: {response.status_code},"
        error_msg += f" Message: {response.error_message}. Giving up."
        print(error_msg)

        return _maybe_postprocess(response)

    @overload
    async def process_prompts_async(
        self,
        prompts: Prompt | Sequence[Prompt],
        *,
        return_completions_only: Literal[True],
        show_progress: bool = ...,
        tools: Sequence[Tool | dict | MCPServer] | None = ...,
        skills: Sequence[Skill] | None = ...,
        output_schema: type[BaseModel] | dict | None = ...,
        cache: CachePattern | None = ...,
        service_tier: ServiceTier | None = ...,
    ) -> list[str | None]: ...

    @overload
    async def process_prompts_async(
        self,
        prompts: Prompt | Sequence[Prompt],
        *,
        return_completions_only: Literal[False] = ...,
        show_progress: bool = ...,
        tools: Sequence[Tool | dict | MCPServer] | None = ...,
        skills: Sequence[Skill] | None = ...,
        output_schema: type[BaseModel] | dict | None = ...,
        cache: CachePattern | None = ...,
        service_tier: ServiceTier | None = ...,
    ) -> list[APIResponse]: ...

    async def process_prompts_async(
        self,
        prompts: Prompt | Sequence[Prompt],
        *,
        return_completions_only: bool = False,
        show_progress: bool = True,
        tools: Sequence[Tool | dict | MCPServer] | None = None,
        skills: Sequence[Skill] | None = None,
        output_schema: type[BaseModel] | dict | None = None,
        cache: CachePattern | None = None,
        service_tier: ServiceTier | None = None,
    ) -> list[APIResponse] | list[str | None] | dict[str, int]:
        """Process multiple prompts asynchronously using the start_nowait/wait_for_all backend.

        This implementation creates all tasks upfront and waits for them to complete,
        avoiding issues with tracker state accumulating across multiple calls.
        """
        # Convert prompts to Conversations
        if not isinstance(prompts, list):
            prompts = prompts = cast(Sequence[Prompt], [prompts])
        prompts = prompts_to_conversations(cast(Sequence[Prompt], prompts))

        tracker = self._acquire_tracker(show_progress=show_progress)
        try:
            async with self._scoped_http_session() as http_session:
                # Start all tasks using start_nowait - tasks will coordinate via shared capacity lock
                task_ids = []
                assert isinstance(prompts, Sequence)
                for prompt in prompts:
                    assert isinstance(prompt, Conversation)
                    task_id = self.start_nowait(
                        prompt,
                        tools=tools,
                        skills=skills,
                        output_schema=output_schema,
                        cache=cache,
                        service_tier=service_tier,
                        http_session=http_session,
                    )
                    task_ids.append(task_id)

                # Gather all tasks, ensuring every task finishes before we
                # exit the session scope.  return_exceptions=True prevents a
                # single failure (e.g. _TokenBudgetExceeded) from cancelling
                # siblings and closing the shared HTTP session prematurely.
                raw = await asyncio.gather(
                    *(self._tasks[tid] for tid in task_ids),
                    return_exceptions=True,
                )
                results: list[APIResponse] = []
                for idx, item in enumerate(raw):
                    if isinstance(item, BaseException):
                        results.append(
                            APIResponse(
                                id=task_ids[idx],
                                model_internal=self.model_names[0],
                                prompt=prompts[idx],
                                sampling_params=self.sampling_params[0]
                                if self.sampling_params
                                else SamplingParams(),
                                status_code=None,
                                is_error=True,
                                error_message=str(item),
                            )
                        )
                    else:
                        results.append(item)
        finally:
            self._release_tracker(tracker)

        # Defensive check: This should rarely happen, but provides a safety net
        for idx, response in enumerate(results):
            if response is None:
                # This should only happen if there's a bug in _run_context
                print(
                    f"WARNING: result[{idx}] is None! Creating defensive error response. "
                    f"Please report this bug."
                )
                results[idx] = APIResponse(
                    id=idx,
                    model_internal=self.model_names[0],
                    prompt=prompts[idx],
                    sampling_params=self.sampling_params[0]
                    if self.sampling_params
                    else SamplingParams(),
                    status_code=None,
                    is_error=True,
                    error_message="Internal error: no response produced.",
                )

        # Handle return format
        if return_completions_only:
            return [r.completion if r is not None else None for r in results]

        return results

    def process_prompts_sync(
        self,
        prompts: Prompt | Sequence[Prompt],
        *,
        return_completions_only: bool = False,
        show_progress=True,
        tools: Sequence[Tool | dict | MCPServer] | None = None,
        skills: Sequence[Skill] | None = None,
        output_schema: type[BaseModel] | dict | None = None,
        cache: CachePattern | None = None,
    ):
        return asyncio.run(
            self.process_prompts_async(
                prompts=prompts,
                return_completions_only=return_completions_only,
                show_progress=show_progress,
                tools=tools,
                skills=skills,
                output_schema=output_schema,
                cache=cache,
            )
        )

    def _should_auto_tool_loop(
        self, tools: Sequence[Tool | dict | MCPServer] | None
    ) -> bool:
        if not self.use_responses_api:
            return False
        if not tools:
            return False
        has_tool = any(isinstance(t, Tool) for t in tools)
        has_local_mcp = self.force_local_mcp and any(
            isinstance(t, MCPServer) for t in tools
        )
        return has_tool or has_local_mcp

    async def _expand_executable_tools(
        self, tools: Sequence[Tool | dict | MCPServer] | None
    ) -> list[Tool]:
        expanded_tools: list[Tool] = []
        if not tools:
            return expanded_tools
        for tool in tools:
            if isinstance(tool, Tool):
                expanded_tools.append(tool)
            elif isinstance(tool, MCPServer) and self.force_local_mcp:
                mcp_tools = await tool.to_tools()
                expanded_tools.extend(mcp_tools)
        return expanded_tools

    async def _run_context_single(self, context: RequestContext) -> APIResponse:
        tracker = context.status_tracker or self._get_tracker()
        retry_queue: asyncio.Queue[RequestContext] = asyncio.Queue()
        current = context
        first_attempt = True
        while True:
            # Wait for RPM/TPM capacity *before* acquiring the concurrency
            # slot so we don't hold a slot while sleeping for rate-limit
            # refill (fixes head-of-line blocking for mixed-size requests).
            try:
                await self._consume_rate_capacity(current.num_tokens, tracker)
            except _TokenBudgetExceeded:
                # Request can never fit in the TPM budget.  Only count it
                # once (on the first attempt) so we don't double-count.
                if first_attempt:
                    tracker.num_tasks_started += 1
                    tracker.num_tasks_in_progress += 1
                    tracker.task_failed(context.task_id)
                raise

            await tracker._concurrency_semaphore.acquire()
            try:
                if first_attempt:
                    tracker.num_tasks_started += 1
                    tracker.num_tasks_in_progress += 1
                    first_attempt = False
                response = await self.process_single_request(current, retry_queue)
            finally:
                tracker._concurrency_semaphore.release()

            if not response.is_error or retry_queue.empty():
                self._results[context.task_id] = response
                return response
            current = await retry_queue.get()

    def _validate_max_turns_warning(self, mode: MaxTurnsWarning) -> None:
        if mode not in {"omit", "ephemeral", "retain"}:
            raise ValueError(
                "max_turns_warning must be 'omit', 'ephemeral', or 'retain'"
            )
        if mode == "ephemeral":
            # Check every configured model because retries can switch models.
            for model_name in self.models:
                model = APIModel.from_registry(model_name)
                if (
                    _is_claude_5_5_opus(model)
                    or _is_claude_5_5_sonnet(model)
                    or _is_claude_5_5_haiku(model)
                    or _is_claude_fable_51_or_newer(model)
                ):
                    raise ValueError(
                        f"max_turns_warning='ephemeral' is incompatible with "
                        f"'{model_name}': thinking blocks are bound to the exact "
                        "conversation prefix. Use 'omit' or 'retain'."
                    )

    async def _run_context_with_tool_loop(
        self,
        context: RequestContext,
        max_rounds: int,
        on_message: Callable[[Message], Awaitable[None]] | None,
        *,
        on_round_complete: AgentLoopCallback | None = None,
        on_text_delta: TextDeltaCallback | None = None,
        verbose: bool = False,
        max_turns_warning: MaxTurnsWarning = "omit",
    ) -> APIResponse:
        self._validate_max_turns_warning(max_turns_warning)
        expanded_tools = await self._expand_executable_tools(context.tools)

        working = Conversation(
            [
                Message(
                    m.role,
                    list(m.parts),
                    extra=dict(m.extra) if m.extra is not None else None,
                )
                for m in context.prompt.messages
            ],
            model_used=context.prompt.model_used,
            container_id=context.prompt.container_id,
        )
        current_container_id = context.container_id
        last_response: APIResponse | None = None
        loop_stop_reason: Literal["no_tool_calls", "max_rounds", "error"] = (
            "no_tool_calls"
        )

        for round_num in range(max_rounds):
            if round_num > 0 and context.status_tracker is not None:
                context.status_tracker.add_to_total(1)

            request_prompt = working
            if (
                max_turns_warning != "omit"
                and round_num == max_rounds - 1
                and round_num > 0
            ):
                warning = Message.user(
                    "[SYSTEM] This is your FINAL turn. You cannot call any more "
                    "tools. You MUST provide your final text response now."
                )
                if max_turns_warning == "retain":
                    working.with_message(warning)
                    if on_message is not None:
                        await on_message(warning)
                else:
                    request_prompt = Conversation(
                        list(working.messages),
                        model_used=working.model_used,
                        container_id=working.container_id,
                    ).with_message(warning)
            round_context = context.copy(
                prompt=request_prompt,
                container_id=current_container_id,
                on_text_delta=on_text_delta,
                stream_round=round_num,
            )
            response = await self._run_context_single(round_context)
            last_response = response
            if (
                not self.fallback_models
                and response.model_internal in self.models
                and response.model_internal != context.model_name
            ):
                context = context.copy(
                    model_name=response.model_internal,
                    sampling_params=self.sampling_params[
                        self.models.index(response.model_internal)
                    ],
                )

            if response.container_id:
                current_container_id = response.container_id
                working.container_id = current_container_id

            if response.is_error or response.content is None:
                loop_stop_reason = "error"
                break

            working = working.with_message(
                response.content, model_used=response.model_internal
            )
            if on_message is not None:
                await on_message(response.content)
            if on_round_complete is not None:
                await on_round_complete(working, response, round_num)

            tool_calls = response.content.tool_calls_to_execute
            if not tool_calls:
                if verbose and response.completion:
                    print(
                        f"[Round {round_num + 1}] Assistant: {_truncate(response.completion, 500)}"
                    )
                break
            if verbose:
                calls_str = ", ".join(_format_tool_call(tc) for tc in tool_calls)
                print(f"[Round {round_num + 1}] Tool calls: {calls_str}")
            if round_num == max_rounds - 1:
                loop_stop_reason = "max_rounds"
                break

            results = await execute_tool_calls(tool_calls, expanded_tools)
            by_id = {tc.id: tc for tc in tool_calls}
            if verbose:
                for call_id, result in results:
                    call = by_id.get(call_id)
                    name = call.name if call else "unknown"
                    print(f"  → {name}: {_format_tool_result(result)}")
            tool_parts: list[Part] = []
            for call_id, result in results:
                call = by_id.get(call_id)
                if call is None:
                    tool_parts.append(ToolResult(tool_call_id=call_id, result=result))
                    continue
                tool_parts.append(
                    ToolResult(
                        tool_call_id=call_id,
                        result=result,
                        built_in=call.built_in,
                        built_in_type=call.built_in_type,
                    )
                )
            tool_message = Message("tool", tool_parts)
            working = working.with_message(tool_message)
            if on_message is not None:
                await on_message(tool_message)

        if last_response is None:
            raise RuntimeError("model did not return a response")

        last_response.trajectory = working
        last_response.loop_stop_reason = loop_stop_reason
        self._results[context.task_id] = last_response
        return last_response

    async def _run_context_single_with_message_callback(
        self,
        context: RequestContext,
        on_message: Callable[[Message], Awaitable[None]],
    ) -> APIResponse:
        response = await self._run_context_single(context)
        if response.content is not None:
            await on_message(response.content)
        return response

    def start_nowait(
        self,
        prompt: Prompt,
        *,
        tools: Sequence[Tool | dict | MCPServer] | None = None,
        skills: Sequence[Skill] | None = None,
        container_id: str | None = None,
        output_schema: type[BaseModel] | dict | None = None,
        cache: CachePattern | None = None,
        service_tier: ServiceTier | None = None,
        prefer_model: str | None = None,
        http_session: aiohttp.ClientSession | None = None,
        max_rounds: int = 100,
        on_message: Callable[[Message], Awaitable[None]] | None = None,
    ) -> int:
        if max_rounds < 1:
            raise ValueError("max_rounds must be at least 1")

        task_id = self._next_task_id
        prompt = prompts_to_conversations([prompt])[0]
        model, sampling_params = self._resolve_model(prefer_model, prompt)
        assert isinstance(prompt, Conversation)
        context = RequestContext(
            task_id=task_id,
            model_name=model,
            prompt=prompt,
            sampling_params=sampling_params,
            attempts_left=self.max_attempts,
            request_timeout=self.request_timeout,
            cache_ttl=self.cache_ttl,
            tools=tools,
            skills=skills,
            container_id=container_id or prompt.container_id,
            output_schema=output_schema,
            cache=cache,
            use_responses_api=self.use_responses_api,
            stateless_responses=self.stateless_responses,
            background=self.background,
            service_tier=service_tier,
            extra_headers=self.extra_headers,
            extra_body=self.extra_body,
            thinking_prefix_mismatch=self.thinking_prefix_mismatch,
            force_local_mcp=self.force_local_mcp,
            http_session=http_session,
        )
        context = self._initialize_fallback_chain(context)
        context.validate_request_config()
        tracker = self._acquire_tracker()
        context.status_tracker = tracker
        self._next_task_id += 1
        if self._should_auto_tool_loop(tools):
            task = asyncio.create_task(
                self._run_context_with_tool_loop(context, max_rounds, on_message)
            )
        elif on_message is not None:
            task = asyncio.create_task(
                self._run_context_single_with_message_callback(context, on_message)
            )
        else:
            task = asyncio.create_task(self._run_context_single(context))
        task.add_done_callback(lambda _: self._release_tracker(tracker))
        self._tasks[task_id] = task
        tracker.add_to_total(1)
        return task_id

    async def start(
        self,
        prompt: Prompt,
        *,
        tools: Sequence[Tool | dict | MCPServer] | None = None,
        skills: Sequence[Skill] | None = None,
        container_id: str | None = None,
        output_schema: type[BaseModel] | dict | None = None,
        cache: CachePattern | None = None,
        service_tier: ServiceTier | None = None,
        prefer_model: str | None = None,
        max_rounds: int = 100,
        on_message: Callable[[Message], Awaitable[None]] | None = None,
    ) -> APIResponse:
        tracker = self._acquire_tracker()
        try:
            return await self._start_once(
                prompt,
                tools=tools,
                skills=skills,
                container_id=container_id,
                output_schema=output_schema,
                cache=cache,
                service_tier=service_tier,
                prefer_model=prefer_model,
                max_rounds=max_rounds,
                on_message=on_message,
            )
        finally:
            self._release_tracker(tracker)

    async def _start_once(
        self,
        prompt: Prompt,
        *,
        tools: Sequence[Tool | dict | MCPServer] | None = None,
        skills: Sequence[Skill] | None = None,
        container_id: str | None = None,
        output_schema: type[BaseModel] | dict | None = None,
        cache: CachePattern | None = None,
        service_tier: ServiceTier | None = None,
        prefer_model: str | None = None,
        http_session: aiohttp.ClientSession | None = None,
        max_rounds: int = 100,
        on_message: Callable[[Message], Awaitable[None]] | None = None,
    ) -> APIResponse:
        task_id = self.start_nowait(
            prompt,
            tools=tools,
            skills=skills,
            container_id=container_id,
            output_schema=output_schema,
            cache=cache,
            service_tier=service_tier,
            prefer_model=prefer_model,
            http_session=http_session,
            max_rounds=max_rounds,
            on_message=on_message,
        )
        return await self.wait_for(task_id)

    async def wait_for(self, task_id: int) -> APIResponse:
        task = self._tasks.get(task_id)
        if task:
            result = await task
        else:
            result = self._results.get(task_id)

        if result is None:
            return APIResponse(
                id=-1,
                model_internal="",
                prompt=Conversation([]),
                sampling_params=SamplingParams(),
                status_code=500,
                is_error=True,
                error_message="Task not found",
            )

        assert isinstance(result, APIResponse), (
            f"Expected APIResponse, got {type(result)}. Use wait_for_agent_loop for agent loop tasks."
        )
        return result

    async def wait_for_all(
        self, task_ids: Sequence[int] | None = None
    ) -> list[APIResponse]:
        if task_ids is None:
            task_ids = list(self._tasks.keys())
        return [await self.wait_for(tid) for tid in task_ids]

    async def as_completed(
        self, task_ids: Sequence[int] | None = None
    ) -> AsyncGenerator[tuple[int, APIResponse], None]:
        """Yield ``(task_id, result)`` pairs as tasks complete.

        Args:
            task_ids: Optional sequence of task IDs to wait on. If ``None``,
                all queued tasks are watched.

        Yields:
            Tuples of task ID and ``APIResponse`` as each task finishes.
        """

        if task_ids is None:
            tasks_map: dict[asyncio.Task, int] = {
                task: tid for tid, task in self._tasks.items()
            }
        else:
            tasks_map = {
                self._tasks[tid]: tid for tid in task_ids if tid in self._tasks
            }

        # Yield any tasks that have already completed
        for task in list(tasks_map.keys()):
            if task.done():
                tid = tasks_map.pop(task)
                task_result = self._results.get(tid, await task)
                assert task_result
                assert isinstance(task_result, APIResponse), (
                    f"Expected APIResponse, got {type(task_result)}. as_completed() only works with single requests, not agent loops."
                )
                yield tid, task_result

        while tasks_map:
            done, _ = await asyncio.wait(
                set(tasks_map.keys()), return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                tid = tasks_map.pop(task)
                task_result = self._results.get(tid, await task)
                assert task_result
                assert isinstance(task_result, APIResponse), (
                    f"Expected APIResponse, got {type(task_result)}. as_completed() only works with single requests, not agent loops."
                )
                yield tid, task_result

    async def stream(
        self,
        prompt: Prompt,
        tools: Sequence[Tool | dict | MCPServer] | None = None,
    ):
        model, sampling_params = self._select_model()
        prompt = prompts_to_conversations([prompt])[0]
        assert isinstance(prompt, Conversation)
        async for item in stream_chat(
            model, prompt, sampling_params, tools, None, self.extra_headers
        ):
            if isinstance(item, str):
                print(item, end="", flush=True)
            else:
                # final item
                if self.postprocess:
                    return self.postprocess(item)
                return item

    async def _run_agent_loop_internal(
        self,
        task_id: int,
        conversation: Conversation,
        *,
        tools: Sequence[Tool | dict | MCPServer] | None = None,
        skills: Sequence[Skill] | None = None,
        max_rounds: int = 5,
        on_round_complete: AgentLoopCallback | None = None,
        on_text_delta: TextDeltaCallback | None = None,
        on_message: Callable[[Message], Awaitable[None]] | None = None,
        max_turns_warning: MaxTurnsWarning = "omit",
        output_schema: type[BaseModel] | dict | None = None,
        cache: CachePattern | None = None,
        service_tier: ServiceTier | None = None,
        prefer_model: str | None = None,
        verbose: bool = False,
        message_thread: bool | MessageThread = False,
        http_session: aiohttp.ClientSession | None = None,
    ) -> AgentLoopResponse:
        """Run the shared provider-agnostic loop and wrap its result."""
        model, sampling_params = self._resolve_model(prefer_model, conversation)
        context = RequestContext(
            task_id=task_id,
            model_name=model,
            prompt=conversation,
            sampling_params=sampling_params,
            attempts_left=self.max_attempts,
            request_timeout=self.request_timeout,
            cache_ttl=self.cache_ttl,
            tools=tools,
            skills=skills,
            container_id=conversation.container_id,
            output_schema=output_schema,
            cache=cache,
            use_responses_api=self.use_responses_api,
            stateless_responses=self.stateless_responses,
            background=self.background,
            service_tier=service_tier,
            extra_headers=self.extra_headers,
            extra_body=self.extra_body,
            thinking_prefix_mismatch=self.thinking_prefix_mismatch,
            force_local_mcp=self.force_local_mcp,
            http_session=http_session,
            message_thread=_resolve_message_thread(message_thread),
        )
        context = self._initialize_fallback_chain(context)
        context.validate_request_config()
        tracker = self._get_tracker()
        context.status_tracker = tracker
        tracker.add_to_total(1)
        response = await self._run_context_with_tool_loop(
            context,
            max_rounds,
            on_message,
            on_round_complete=on_round_complete,
            on_text_delta=on_text_delta,
            verbose=verbose,
            max_turns_warning=max_turns_warning,
        )
        assert response.trajectory is not None
        result = AgentLoopResponse(response.trajectory, response)
        self._results[task_id] = result
        return result

    def start_agent_loop_nowait(
        self,
        conversation: Prompt,
        *,
        tools: Sequence[Tool | dict | MCPServer] | None = None,
        skills: Sequence[Skill] | None = None,
        max_rounds: int = 5,
        on_round_complete: AgentLoopCallback | None = None,
        on_text_delta: TextDeltaCallback | None = None,
        on_stream_event: StreamEventCallback | None = None,
        on_message: Callable[[Message], Awaitable[None]] | None = None,
        max_turns_warning: MaxTurnsWarning = "omit",
        output_schema: type[BaseModel] | dict | None = None,
        cache: CachePattern | None = None,
        service_tier: ServiceTier | None = None,
        prefer_model: str | None = None,
        verbose: bool = False,
        message_thread: bool | MessageThread = False,
        http_session: aiohttp.ClientSession | None = None,
    ) -> int:
        """Start an agent loop without waiting for it to complete.

        Returns a task_id that can be used with wait_for_agent_loop().
        """
        self._validate_max_turns_warning(max_turns_warning)
        if max_rounds < 1:
            raise ValueError("max_rounds must be at least 1")
        if not isinstance(conversation, Conversation):
            conversation = prompts_to_conversations([conversation])[0]
            assert isinstance(conversation, Conversation)

        stream_callback = resolve_stream_callback(on_text_delta, on_stream_event)
        task_id = self._next_task_id
        self._next_task_id += 1

        tracker = self._acquire_tracker()
        task = asyncio.create_task(
            self._run_agent_loop_internal(
                task_id,
                conversation,
                tools=tools,
                skills=skills,
                max_rounds=max_rounds,
                on_round_complete=on_round_complete,
                on_text_delta=stream_callback,
                on_message=on_message,
                max_turns_warning=max_turns_warning,
                output_schema=output_schema,
                cache=cache,
                service_tier=service_tier,
                prefer_model=prefer_model,
                verbose=verbose,
                message_thread=message_thread,
                http_session=http_session,
            )
        )
        task.add_done_callback(lambda _: self._release_tracker(tracker))
        self._tasks[task_id] = task
        return task_id

    async def wait_for_agent_loop(
        self, task_id: int
    ) -> tuple[Conversation, APIResponse]:
        """Wait for an agent loop task to complete.

        Returns the conversation and final response from the agent loop.
        """
        task = self._tasks.get(task_id)
        if task:
            result = await task
        else:
            result = self._results.get(task_id)

        if result is None:
            raise RuntimeError(f"Agent loop task {task_id} not found")

        assert isinstance(result, AgentLoopResponse), (
            f"Expected AgentLoopResponse, got {type(result)}"
        )
        return result.conversation, result.final_response

    async def run_agent_loop(
        self,
        conversation: Prompt,
        *,
        tools: Sequence[Tool | dict | MCPServer] | None = None,
        skills: Sequence[Skill] | None = None,
        max_rounds: int = 5,
        show_progress: bool = False,
        on_round_complete: AgentLoopCallback | None = None,
        on_text_delta: TextDeltaCallback | None = None,
        on_stream_event: StreamEventCallback | None = None,
        on_message: Callable[[Message], Awaitable[None]] | None = None,
        max_turns_warning: MaxTurnsWarning = "omit",
        output_schema: type[BaseModel] | dict | None = None,
        cache: CachePattern | None = None,
        service_tier: ServiceTier | None = None,
        prefer_model: str | None = None,
        verbose: bool = False,
        message_thread: bool | MessageThread = False,
    ) -> tuple[Conversation, APIResponse]:
        """Run a simple agent loop until no more tool calls are returned.

        The provided ``conversation`` will be mutated and returned alongside the
        final ``APIResponse`` from the model. ``tools`` may include ``Tool``
        instances or built‑in tool dictionaries.

        Args:
            conversation: The conversation to continue.
            tools: Tools available for the agent to use.
            skills: Anthropic Skills available for the agent.
            max_rounds: Maximum number of rounds before stopping.
            show_progress: Whether to show progress (currently unused).
            on_round_complete: Optional async callback called after each round.
                Receives (conversation, response, round_number). Called after the
                assistant message is added but before tool execution.
            on_text_delta: Async callback receiving TextDeltaEvent for visible text.
                Anthropic (direct and Bedrock), OpenAI Chat Completions and
                Responses (OpenAI and Bedrock), and Gemini (native and Vertex)
                stream; other providers, including OpenAI-compatible ones,
                use ordinary requests. Reset events
                discard partial text on failed attempts. Streaming
                request_timeout bounds network inactivity, not total generation
                time. Exceptions raised by the callback propagate out of the
                loop instead of being retried. Callbacks should return promptly.
            on_stream_event: Like on_text_delta, but also receives ``thinking``
                events (reasoning text as it streams) and ``tool_call`` events
                (a tool call's name and id as soon as it starts). It can be
                passed with on_text_delta; each gets its own events, with a
                one-time warning that text reaches both.
            on_message: Called for each appended assistant/tool message, plus
                the warning user message when max_turns_warning='retain'.
            max_turns_warning: 'omit' (default) sends no warning. 'ephemeral'
                sends it only in the final request; 'retain' also keeps it in
                the conversation and callbacks. Warnings require max_rounds > 1.
            prefer_model: Model to prefer. Use "last" to use conversation.model_used.
            verbose: If True, print each tool call and result to stdout.
            message_thread: Use Anthropic message threads (beta) so each round
                after the first sends only the new messages, which lowers time
                to first token in long loops. True starts a new thread; pass a
                ``MessageThread`` to keep one across several calls on the same
                conversation. Only the first-party Anthropic API supports
                threads (not Bedrock); other models send full conversations.
                Thread contents aren't eligible for zero data retention. Pair
                with cache="automatic" to also cache each turn.
        """
        tracker = self._acquire_tracker()
        try:
            task_id = self.start_agent_loop_nowait(
                conversation,
                tools=tools,
                skills=skills,
                max_rounds=max_rounds,
                on_round_complete=on_round_complete,
                on_text_delta=on_text_delta,
                on_stream_event=on_stream_event,
                on_message=on_message,
                max_turns_warning=max_turns_warning,
                output_schema=output_schema,
                cache=cache,
                service_tier=service_tier,
                prefer_model=prefer_model,
                verbose=verbose,
                message_thread=message_thread,
            )
            return await self.wait_for_agent_loop(task_id)
        finally:
            self._release_tracker(tracker)

    def run_agent_loop_sync(
        self,
        conversation: Prompt,
        *,
        tools: Sequence[Tool | dict | MCPServer] | None = None,
        skills: Sequence[Skill] | None = None,
        max_rounds: int = 5,
        show_progress: bool = False,
        on_round_complete: AgentLoopCallback | None = None,
        on_text_delta: TextDeltaCallback | None = None,
        on_stream_event: StreamEventCallback | None = None,
        on_message: Callable[[Message], Awaitable[None]] | None = None,
        max_turns_warning: MaxTurnsWarning = "omit",
        output_schema: type[BaseModel] | dict | None = None,
        cache: CachePattern | None = None,
        service_tier: ServiceTier | None = None,
        prefer_model: str | None = None,
        verbose: bool = False,
        message_thread: bool | MessageThread = False,
    ) -> tuple[Conversation, APIResponse]:
        """Synchronous wrapper for :meth:`run_agent_loop`."""
        return asyncio.run(
            self.run_agent_loop(
                conversation,
                tools=tools,
                skills=skills,
                max_rounds=max_rounds,
                show_progress=show_progress,
                on_round_complete=on_round_complete,
                on_text_delta=on_text_delta,
                on_stream_event=on_stream_event,
                on_message=on_message,
                max_turns_warning=max_turns_warning,
                output_schema=output_schema,
                cache=cache,
                service_tier=service_tier,
                prefer_model=prefer_model,
                verbose=verbose,
                message_thread=message_thread,
            )
        )

    async def process_agent_loops_async(
        self,
        prompts: Sequence[Prompt],
        *,
        tools: Sequence[Tool | dict | MCPServer] | None = None,
        skills: Sequence[Skill] | None = None,
        max_rounds: int = 5,
        max_concurrent_agents: int = 10,
        show_progress: bool = True,
        on_round_complete: AgentLoopCallback | None = None,
        on_text_delta: TextDeltaCallback | None = None,
        on_stream_event: StreamEventCallback | None = None,
        on_message: Callable[[Message], Awaitable[None]] | None = None,
        max_turns_warning: MaxTurnsWarning = "omit",
        output_schema: type[BaseModel] | dict | None = None,
        cache: CachePattern | None = None,
        service_tier: ServiceTier | None = None,
        verbose: bool = False,
    ) -> list[tuple[Conversation, APIResponse]]:
        """Process multiple agent loops concurrently.

        Each prompt becomes an independent agent loop that can make multiple LLM
        calls and execute tools until completion. The agent loops run concurrently,
        limited by ``max_concurrent_agents``, while the underlying LLM requests
        are still governed by ``max_concurrent_requests``.

        Args:
            prompts: Sequence of prompts, each becoming a separate agent loop.
            tools: Tools available to all agent loops.
            skills: Anthropic Skills available to all agent loops.
            max_rounds: Maximum rounds per agent loop (default 5).
            max_concurrent_agents: Maximum number of agent loops running
                concurrently (default 10). This is separate from the LLM request
                concurrency limit.
            show_progress: Whether to show progress bar for LLM requests.
            on_round_complete: Optional async callback called after each round
                of each agent loop.
            on_message: Called for each appended message, including retained warnings.
            max_turns_warning: Final-request warning policy: 'omit' (default),
                'ephemeral' (request only), or 'retain' (preserve in history).
            verbose: If True, print each tool call and result to stdout.

        Returns:
            List of (Conversation, APIResponse) tuples in the same order as
            the input prompts.
        """
        self._validate_max_turns_warning(max_turns_warning)
        if max_rounds < 1:
            raise ValueError("max_rounds must be at least 1")
        stream_callback = resolve_stream_callback(on_text_delta, on_stream_event)
        # Convert prompts to Conversations
        conversations = prompts_to_conversations(list(prompts))

        tracker = self._acquire_tracker(show_progress=show_progress)
        try:
            # Semaphore to limit concurrent agent loops
            agent_semaphore = asyncio.Semaphore(max_concurrent_agents)

            async with self._scoped_http_session() as http_session:

                async def run_single_loop(
                    idx: int, conv: Conversation
                ) -> tuple[int, Conversation, APIResponse]:
                    """Run a single agent loop with semaphore protection."""
                    async with agent_semaphore:
                        task_id = self._next_task_id
                        self._next_task_id += 1
                        result = await self._run_agent_loop_internal(
                            task_id,
                            conv,
                            tools=tools,
                            skills=skills,
                            max_rounds=max_rounds,
                            on_round_complete=on_round_complete,
                            on_text_delta=stream_callback,
                            on_message=on_message,
                            max_turns_warning=max_turns_warning,
                            output_schema=output_schema,
                            cache=cache,
                            service_tier=service_tier,
                            verbose=verbose,
                            http_session=http_session,
                        )
                        return idx, result.conversation, result.final_response

                # Launch all agent loops concurrently (semaphore limits actual concurrency).
                # return_exceptions=True ensures one failing loop doesn't cancel
                # siblings and close the shared HTTP session prematurely.
                tasks = [
                    run_single_loop(idx, conv) for idx, conv in enumerate(conversations)
                ]
                raw = await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            self._release_tracker(tracker)

        # Sort by original index and extract results, converting exceptions
        # to error responses so callers always get a uniform list back.
        completed: list[tuple[int, Conversation, APIResponse]] = []
        for idx, item in enumerate(raw):
            if isinstance(item, BaseException):
                conv = conversations[idx]
                error_resp = APIResponse(
                    id=idx,
                    model_internal=self.model_names[0],
                    prompt=conv,
                    sampling_params=self.sampling_params[0]
                    if self.sampling_params
                    else SamplingParams(),
                    status_code=None,
                    is_error=True,
                    error_message=str(item),
                )
                completed.append((idx, conv, error_resp))
            else:
                completed.append(item)
        completed_sorted = sorted(completed, key=lambda x: x[0])
        return [(conv, resp) for _, conv, resp in completed_sorted]

    def process_agent_loops_sync(
        self,
        prompts: Sequence[Prompt],
        *,
        tools: Sequence[Tool | dict | MCPServer] | None = None,
        skills: Sequence[Skill] | None = None,
        max_rounds: int = 5,
        max_concurrent_agents: int = 10,
        show_progress: bool = True,
        on_round_complete: AgentLoopCallback | None = None,
        on_text_delta: TextDeltaCallback | None = None,
        on_stream_event: StreamEventCallback | None = None,
        on_message: Callable[[Message], Awaitable[None]] | None = None,
        max_turns_warning: MaxTurnsWarning = "omit",
        output_schema: type[BaseModel] | dict | None = None,
        cache: CachePattern | None = None,
        service_tier: ServiceTier | None = None,
        verbose: bool = False,
    ) -> list[tuple[Conversation, APIResponse]]:
        """Synchronous wrapper for :meth:`process_agent_loops_async`."""
        return asyncio.run(
            self.process_agent_loops_async(
                prompts,
                tools=tools,
                skills=skills,
                max_rounds=max_rounds,
                max_concurrent_agents=max_concurrent_agents,
                show_progress=show_progress,
                on_round_complete=on_round_complete,
                on_text_delta=on_text_delta,
                on_stream_event=on_stream_event,
                on_message=on_message,
                max_turns_warning=max_turns_warning,
                output_schema=output_schema,
                cache=cache,
                service_tier=service_tier,
                verbose=verbose,
            )
        )

    async def submit_batch_job(
        self,
        prompts: Prompt | Sequence[Prompt],
        *,
        tools: list[Tool] | None = None,
        cache: CachePattern | None = None,
        batch_size: int = 50_000,
    ):
        """Submit a batch job asynchronously, automatically detecting the provider based on model.

        Args:
            prompts: List of prompts to process
            wait_for_completion: If True, poll until completion and return results
            poll_interval: Seconds to wait between status checks when polling
            tools: Optional tools to include in requests (Anthropic only)
            cache: Optional cache pattern for requests (Anthropic only)

        Returns: list of batch_ids
        """
        assert isinstance(self.sampling_params, list)
        if len(self.models) != 1:
            raise ValueError("Batch jobs can only be submitted with a single model.")
        model = self.models[0]
        # Dispatch on the provider, not the wire format: many providers speak
        # the OpenAI or Anthropic format, but only the first-party batch APIs
        # are implemented. Matching on api_spec would upload e.g. Sail or
        # Together prompts to OpenAI's Batch API.
        provider = registry[model].provider
        api_spec = registry[model].api_spec

        if provider == "openai":
            return await submit_batches_oa(
                model, self.sampling_params[0], prompts, batch_size=batch_size
            )
        elif provider == "anthropic" and api_spec == "anthropic":
            return await submit_batches_anthropic(
                model,
                self.sampling_params[0],
                prompts,
                cache=cache,
                batch_size=batch_size,
            )
        elif provider == "google" and api_spec == "gemini":
            return await submit_batches_gemini(
                model,
                self.sampling_params[0],
                prompts,
                batch_size=batch_size,
            )
        else:
            raise ValueError(
                f"Batch processing is not supported for model '{model}' "
                f"(provider '{provider}'). Batches are only supported for "
                "OpenAI, Anthropic, and Gemini models."
            )

    async def wait_for_batch_job(
        self, batch_ids: list[str], provider: Literal["anthropic", "openai", "gemini"]
    ):
        return await wait_for_batch_completion_async(
            batch_ids, provider, poll_interval=30
        )


# factory function -- allows positional model names,
# keeps pydantic validation, without sacrificing IDE support
@overload
def LLMClient(
    model_names: str,
    *,
    name: str | None = None,
    max_requests_per_minute: int = 1_000,
    max_tokens_per_minute: int = 500_000,
    max_concurrent_requests: int = 225,
    sampling_params: list[SamplingParams] | None = None,
    model_weights: list[float] | Literal["uniform", "dynamic"] = "uniform",
    fallback_models: list[str] | None = None,
    max_attempts: int = 5,
    request_timeout: int = 30,
    cache: Any = None,
    cache_ttl: Literal["5m", "1h"] | None = None,
    extra_headers: dict[str, str] | None = None,
    extra_body: dict[str, Any] | None = None,
    thinking_prefix_mismatch: ThinkingPrefixMismatchBehavior = "error",
    use_responses_api: bool = False,
    stateless_responses: bool | None = None,
    background: bool = False,
    temperature: float = 1.0,
    top_p: float = 1.0,
    json_mode: bool = False,
    max_new_tokens: int = 512,
    reasoning_effort: ReasoningEffortValue | Literal["default"] | None = "default",
    effort: ReasoningEffortValue | Literal["default"] | None = None,
    global_effort: ReasoningEffortValue | Literal["default"] | None = None,
    verbosity: Literal["low", "medium", "high"] | None = None,
    thinking_budget: int | None = None,
    task_budget: int | None = None,
    logprobs: bool = False,
    top_logprobs: int | None = None,
    force_local_mcp: bool = False,
    progress: Literal["rich", "tqdm", "manual"] = "rich",
    postprocess: Callable[[APIResponse], APIResponse] | None = None,
) -> _LLMClient: ...


@overload
def LLMClient(
    model_names: list[str],
    *,
    name: str | None = None,
    max_requests_per_minute: int = 1_000,
    max_tokens_per_minute: int = 500_000,
    max_concurrent_requests: int = 225,
    sampling_params: list[SamplingParams] | None = None,
    model_weights: list[float] | Literal["uniform", "dynamic"] = "uniform",
    fallback_models: list[str] | None = None,
    max_attempts: int = 5,
    request_timeout: int = 30,
    cache: Any = None,
    cache_ttl: Literal["5m", "1h"] | None = None,
    extra_headers: dict[str, str] | None = None,
    extra_body: dict[str, Any] | None = None,
    thinking_prefix_mismatch: ThinkingPrefixMismatchBehavior = "error",
    use_responses_api: bool = False,
    stateless_responses: bool | None = None,
    background: bool = False,
    temperature: float = 1.0,
    top_p: float = 1.0,
    json_mode: bool = False,
    max_new_tokens: int = 512,
    reasoning_effort: ReasoningEffortValue | Literal["default"] | None = "default",
    effort: ReasoningEffortValue | Literal["default"] | None = None,
    global_effort: ReasoningEffortValue | Literal["default"] | None = None,
    verbosity: Literal["low", "medium", "high"] | None = None,
    thinking_budget: int | None = None,
    task_budget: int | None = None,
    logprobs: bool = False,
    top_logprobs: int | None = None,
    force_local_mcp: bool = False,
    progress: Literal["rich", "tqdm", "manual"] = "rich",
    postprocess: Callable[[APIResponse], APIResponse] | None = None,
) -> _LLMClient: ...


def LLMClient(
    model_names: str | list[str] = "gpt-4.1-mini",
    *,
    name: str | None = None,
    max_requests_per_minute: int = 1_000,
    max_tokens_per_minute: int = 500_000,
    max_concurrent_requests: int = 225,
    sampling_params: list[SamplingParams] | None = None,
    model_weights: list[float] | Literal["uniform", "dynamic"] = "uniform",
    fallback_models: list[str] | None = None,
    max_attempts: int = 5,
    request_timeout: int = 30,
    cache: Any = None,
    cache_ttl: Literal["5m", "1h"] | None = None,
    extra_headers: dict[str, str] | None = None,
    extra_body: dict[str, Any] | None = None,
    thinking_prefix_mismatch: ThinkingPrefixMismatchBehavior = "error",
    use_responses_api: bool = False,
    stateless_responses: bool | None = None,
    background: bool = False,
    temperature: float = 1.0,
    top_p: float = 1.0,
    json_mode: bool = False,
    max_new_tokens: int = 512,
    reasoning_effort: ReasoningEffortValue | Literal["default"] | None = "default",
    effort: ReasoningEffortValue | Literal["default"] | None = None,
    global_effort: ReasoningEffortValue | Literal["default"] | None = None,
    verbosity: Literal["low", "medium", "high"] | None = None,
    thinking_budget: int | None = None,
    task_budget: int | None = None,
    logprobs: bool = False,
    top_logprobs: int | None = None,
    force_local_mcp: bool = False,
    progress: Literal["rich", "tqdm", "manual"] = "rich",
    postprocess: Callable[[APIResponse], APIResponse] | None = None,
) -> _LLMClient:
    """
    Create an LLMClient with model_names as a positional argument.

    Args:
        model_names: Model name(s) to use - can be a single string or list of strings
        fallback_models: Ordered retry models. Each request starts its chain at
            the selected primary, followed by these models (excluding duplicates
            of that primary); other weighted primaries are not inserted. Agent
            rounds restart at that primary. Different-model errors advance and
            wrap around, skipping blocklisted models. Same-model errors stay put
            unless remaining attempts must be reserved for untried fallbacks.
            The budget is max(max_attempts, chain length), so each non-blocklisted
            fallback is attempted before failure, without extending that budget.
            Success stops immediately. Provider errors that disable retries
            still advance through remaining untried fallbacks, then stop.
            Reasoning fallbacks with tools use Responses when
            supported, regardless of the primary's use_responses_api setting.
            Without fallbacks, existing random multi-model retries are unchanged.
        cache_ttl: Anthropic prompt-cache duration ("5m" or "1h"). None
            preserves provider defaults. Applies to emitted message, tool, and
            automatic cache breakpoints; ignored by other providers.
        **kwargs: All other LLMClient configuration options (keyword-only)

    Returns:
        Configured LLMClient instance
    """
    # Handle default for mutable argument
    if sampling_params is None:
        sampling_params = []

    # Simply pass everything to the Pydantic constructor
    return _LLMClient(
        model_names=model_names,
        name=name,
        max_requests_per_minute=max_requests_per_minute,
        max_tokens_per_minute=max_tokens_per_minute,
        max_concurrent_requests=max_concurrent_requests,
        sampling_params=sampling_params,
        model_weights=model_weights,
        fallback_models=fallback_models or [],
        max_attempts=max_attempts,
        request_timeout=request_timeout,
        cache=cache,
        cache_ttl=cache_ttl,
        extra_headers=extra_headers,
        extra_body=extra_body,
        thinking_prefix_mismatch=thinking_prefix_mismatch,
        use_responses_api=use_responses_api,
        stateless_responses=stateless_responses,
        background=background,
        temperature=temperature,
        top_p=top_p,
        json_mode=json_mode,
        max_new_tokens=max_new_tokens,
        **normalize_effort_aliases(
            {
                "reasoning_effort": reasoning_effort,
                "effort": effort,
                **(
                    {"global_effort": global_effort}
                    if global_effort is not None
                    else {}
                ),
            }
        ),
        verbosity=verbosity,
        thinking_budget=thinking_budget,
        task_budget=task_budget,
        logprobs=logprobs,
        top_logprobs=top_logprobs,
        force_local_mcp=force_local_mcp,
        progress=progress,
        postprocess=postprocess,
    )
