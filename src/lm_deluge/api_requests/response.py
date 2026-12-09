import json
import random
from dataclasses import dataclass
from typing import Literal

from lm_deluge.prompt import Conversation, Message
from lm_deluge.usage import Usage

from ..config import SamplingParams
from ..models import APIModel
from .outcomes import ErrorKind, StopReason, classify_error, normalize_stop_reason


@dataclass
class APIResponse:
    # request information
    id: int  # should be unique to the request within a given prompt-processing call
    model_internal: str  # our internal model tag
    prompt: Conversation | dict  # dict if converted to log
    sampling_params: SamplingParams

    # http response information
    status_code: int | None
    is_error: bool | None
    error_message: str | None

    # completion information - unified usage tracking
    usage: Usage | None = None

    # response content - structured format
    content: Message | None = None

    # optional or calculated automatically
    thinking: str | None = None  # if model shows thinking tokens
    model_external: str | None = None  # the model tag used by the API
    region: str | None = None
    logprobs: list | None = None
    finish_reason: str | None = None  # make required later
    cost: float | None = None  # calculated automatically
    cache_hit: bool = False  # manually set if true (provider-side caching)
    local_cache_hit: bool = False  # set if hit our local dynamic cache
    # set to true if is_error and should be retried with a different model
    retry_with_different_model: bool | None = False
    # set to true if should NOT retry with the same model (unrecoverable error)
    give_up_if_no_other_models: bool | None = False
    # OpenAI Responses API specific - used for computer use continuation
    response_id: str | None = None
    # Anthropic container ID - for reusing container across requests with skills
    container_id: str | None = None
    # Anthropic beta response metadata describing dropped/rewritten input blocks.
    input_transformations: list[dict] | None = None
    # Raw API response for debugging
    raw_response: dict | None = None
    # Responses API automatic tool-loop metadata (in-memory only)
    trajectory: Conversation | None = None
    loop_stop_reason: Literal["no_tool_calls", "max_rounds", "error"] | None = None

    stop_reason: StopReason | None = None
    error_kind: ErrorKind | None = None

    @property
    def completion(self) -> str | None:
        """Backward compatibility: extract text from content Message."""
        if self.content is not None:
            return self.content.completion
        return None

    @property
    def input_tokens(self) -> int | None:
        """Get input tokens from usage object."""
        return self.usage.input_tokens if self.usage else None

    @property
    def output_tokens(self) -> int | None:
        """Get output tokens from usage object."""
        return self.usage.output_tokens if self.usage else None

    @property
    def cache_read_tokens(self) -> int | None:
        """Get cache read tokens from usage object."""
        return self.usage.cache_read_tokens if self.usage else None

    @property
    def cache_write_tokens(self) -> int | None:
        """Get cache write tokens from usage object."""
        return self.usage.cache_write_tokens if self.usage else None

    def __post_init__(self):
        if self.is_error:
            if self.error_kind is None:
                self.error_kind = classify_error(
                    self.status_code, self.raw_response or self.error_message
                )
        elif self.stop_reason is None:
            self.stop_reason = normalize_stop_reason(
                self.finish_reason, self.content, self.raw_response
            )
        # calculate cost & get external model name
        self.id = int(self.id)
        api_model = APIModel.from_registry(self.model_internal)
        self.model_external = api_model.name
        self.cost = None
        # Price at the tier the provider reports serving (OpenAI and Sail echo
        # service_tier); tiers without an override use the base registry costs.
        served_tier = (
            self.raw_response.get("service_tier")
            if isinstance(self.raw_response, dict)
            else None
        )
        tier_costs = api_model.service_tier_costs.get(served_tier or "", {})
        input_cost = tier_costs.get("input_cost", api_model.input_cost)
        cached_input_cost = tier_costs.get(
            "cached_input_cost", api_model.cached_input_cost
        )
        output_cost = tier_costs.get("output_cost", api_model.output_cost)
        cache_write_cost = tier_costs.get(
            "cache_write_cost", api_model.cache_write_cost
        )
        if (
            self.usage is not None
            and input_cost is not None
            and output_cost is not None
        ):
            # Calculate input cost, accounting for cached vs non-cached tokens
            # Different providers report tokens differently:
            # - Anthropic (including Bedrock): input_tokens excludes cache tokens.
            # - OpenAI (including Bedrock)/Gemini: input_tokens includes cache tokens.
            cache_read_tokens = self.usage.cache_read_tokens or 0
            cache_write_tokens = self.usage.cache_write_tokens or 0
            is_openai_bedrock = api_model.api_spec == "bedrock" and (
                api_model.name.startswith("openai.") or ".openai." in api_model.name
            )
            inclusive_input = (
                api_model.api_spec not in ("anthropic", "bedrock") or is_openai_bedrock
            )

            if not inclusive_input:
                # For Anthropic: input_tokens already excludes cache, so use directly
                non_cached_input_tokens = self.usage.input_tokens
            else:
                # OpenAI-style input totals include both cache reads and writes.
                non_cached_input_tokens = (
                    self.usage.input_tokens - cache_read_tokens - cache_write_tokens
                )

            self.cost = (
                non_cached_input_tokens * input_cost / 1e6
                + self.usage.output_tokens * output_cost / 1e6
            )

            # Add cost for cache read tokens (at reduced rate)
            if cache_read_tokens > 0 and cached_input_cost is not None:
                self.cost += cache_read_tokens * cached_input_cost / 1e6

            # Registry defaults of zero/None mean no separate write rate. For
            # inclusive usage, those tokens still incur the ordinary input cost.
            write_cost = cache_write_cost
            if inclusive_input and not write_cost:
                write_cost = input_cost
            if cache_write_tokens > 0 and write_cost is not None:
                one_hour_tokens = (
                    min(cache_write_tokens, self.usage.cache_write_1h_tokens)
                    if not inclusive_input
                    else 0
                )
                self.cost += (
                    (cache_write_tokens - one_hour_tokens) * write_cost
                    + one_hour_tokens * input_cost * 2
                ) / 1e6
        elif self.content is not None and self.completion is not None:
            pass
            # print(
            #     f"Warning: Completion provided without token counts for model {self.model_internal}."
            # )
        if isinstance(self.prompt, Conversation):
            # APIResponse prompt snapshots are diagnostic metadata, not durable
            # conversation logs. Keep their historical compact behavior so a
            # response does not retain prompt media bytes in memory.
            self.prompt = self.prompt.to_log(lossless=False)

    def to_dict(self):
        return {
            "id": self.id,
            "model_internal": self.model_internal,
            "model_external": self.model_external,
            "region": self.region,
            "prompt": self.prompt,
            "sampling_params": self.sampling_params.__dict__,
            "status_code": self.status_code,
            "is_error": self.is_error,
            "error_message": self.error_message,
            "completion": self.completion,  # computed property
            "content": self.content.to_log() if self.content else None,
            "usage": self.usage.to_dict() if self.usage else None,
            "finish_reason": self.finish_reason,
            "stop_reason": self.stop_reason,
            "error_kind": self.error_kind,
            "input_transformations": self.input_transformations,
            "cost": self.cost,
        }

    @classmethod
    def from_dict(cls, data: dict):
        # Handle backward compatibility for content/completion
        content = None
        if "content" in data and data["content"] is not None:
            # Reconstruct message from log format
            content = Message.from_log(data["content"])
        elif "completion" in data and data["completion"] is not None:
            # Backward compatibility: create a Message with just text
            content = Message.ai(data["completion"])

        usage = None
        if "usage" in data and data["usage"] is not None:
            usage = Usage.from_dict(data["usage"])

        return cls(
            id=data.get("id", random.randint(0, 1_000_000_000)),
            model_internal=data["model_internal"],
            prompt=Conversation.from_log(data["prompt"]),
            sampling_params=SamplingParams.from_serialized(data["sampling_params"]),
            status_code=data["status_code"],
            is_error=data["is_error"],
            error_message=data["error_message"],
            usage=usage,
            content=content,
            thinking=data.get("thinking"),
            model_external=data.get("model_external"),
            region=data.get("region"),
            logprobs=data.get("logprobs"),
            finish_reason=data.get("finish_reason"),
            stop_reason=data.get("stop_reason"),
            error_kind=data.get("error_kind"),
            input_transformations=data.get("input_transformations"),
            cost=data.get("cost"),
            cache_hit=data.get("cache_hit", False),
        )

    def write_to_file(self, filename):
        """
        Writes the APIResponse as a line to a file.
        If file exists, appends to it.
        """
        with open(filename, "a") as f:
            f.write(json.dumps(self.to_dict()) + "\n")
