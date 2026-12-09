import functools
import json
import math
import os
import random
import uuid
import warnings
from collections.abc import Sequence
from typing import Any, cast

from aiohttp import ClientResponse

from lm_deluge.api_requests.context import RequestContext
from lm_deluge.warnings import maybe_warn

from ..config import SamplingParams, named_reasoning_effort
from ..models import APIModel, normalize_reasoning_effort
from ..prompt import Conversation, Message, Text, Thinking, ThoughtSignature, ToolCall
from ..prompt.file import File
from ..usage import Usage
from .base import APIRequestBase, APIResponse, parse_retry_after
from .streaming import read_provider_stream


def _is_gemini_3_or_later(model_name: str) -> bool:
    # Gemini 4 keeps the Gemini 3 thinking levels, thought signatures, and
    # media resolution controls.
    name = model_name.lower()
    return "gemini-3" in name or "gemini-4" in name


async def _build_gemini_request(
    model: APIModel,
    prompt: Conversation,
    tools: Sequence[Any] | None,
    sampling_params: SamplingParams,
) -> dict:
    reasoning_effort = normalize_reasoning_effort(
        model, sampling_params.reasoning_effort
    )
    system_message, messages = prompt.to_gemini()

    # For Gemini 3, inject dummy signatures when missing for function calls
    is_gemini_3 = _is_gemini_3_or_later(model.name)
    if is_gemini_3:
        dummy_sig = "context_engineering_is_the_way_to_go"
        for msg in messages:
            if "parts" in msg:
                for part in msg["parts"]:
                    # For function calls, inject dummy signature if missing
                    if "functionCall" in part and "thoughtSignature" not in part:
                        part["thoughtSignature"] = dummy_sig
                        maybe_warn(
                            "WARN_GEMINI3_MISSING_SIGNATURE",
                            part_type="function call",
                        )

    generation_config: dict[str, Any] = {
        "maxOutputTokens": sampling_params.max_new_tokens,
    }
    if not model.omit_default_sampling_params:
        generation_config["temperature"] = sampling_params.temperature
        generation_config["topP"] = sampling_params.top_p
    request_json: dict[str, Any] = {
        "contents": messages,
        "generationConfig": generation_config,
    }

    # Add system instruction if present
    if system_message:
        request_json["systemInstruction"] = {"parts": [{"text": system_message}]}

    # Handle reasoning models (thinking)
    is_gemini_3 = _is_gemini_3_or_later(model.name)
    if reasoning_effort == "default" and (
        sampling_params.thinking_budget is None or is_gemini_3
    ):
        # Send no level or budget so the provider default applies. Gemini 2.5
        # needs includeThoughts to return thoughts (as its budget path does);
        # Gemini 3+ requests carry no thinkingConfig, matching explicit levels.
        if model.reasoning_model and not is_gemini_3:
            generation_config["thinkingConfig"] = {"includeThoughts": True}
    elif is_gemini_3:
        # Gemini 3+ accepts the normalized named level directly.
        effort = named_reasoning_effort(reasoning_effort)
        generation_config["thinkingConfig"] = {"thinkingLevel": effort}

    elif model.reasoning_model:
        if (
            sampling_params.thinking_budget is not None
            and reasoning_effort != "default"
        ):
            maybe_warn("WARN_THINKING_BUDGET_AND_REASONING_EFFORT")

        if (
            sampling_params.thinking_budget is not None
            and sampling_params.thinking_budget > 0
        ):
            thinking_config = {
                "includeThoughts": True,
                "thinkingBudget": sampling_params.thinking_budget,
            }
        elif sampling_params.thinking_budget == -1:
            # dynamic thinking
            thinking_config = {"includeThoughts": True, "thinkingBudget": -1}
        elif reasoning_effort not in [None, "default", "none"]:
            effort_key = named_reasoning_effort(reasoning_effort)
            level_map = {
                "minimal": 256,
                "low": 1024,
                "medium": 4096,
                "high": 16384,
            }
            assert effort_key in level_map
            budget = level_map[effort_key]
            if "flash-lite" in model.id:
                budget = max(budget, 512)
            thinking_config = {"includeThoughts": True, "thinkingBudget": budget}
        elif "2.5-pro" in model.id:
            # 2.5 pro must think.
            thinking_config = {"includeThoughts": True, "thinkingBudget": 128}
        else:
            # no thoughts head empty
            thinking_config = {"includeThoughts": False, "thinkingBudget": 0}

        generation_config["thinkingConfig"] = thinking_config

    else:
        if reasoning_effort != "default":
            maybe_warn("WARN_REASONING_UNSUPPORTED", model_name=model.name)

    # Add tools if provided
    if tools:
        request_tools = []
        function_declarations = []

        for tool in tools:
            if isinstance(tool, dict) and tool.get("type") == "gemini_computer_use":
                # Gemini computer use tool - add as separate tool entry
                env_map = {
                    "browser": "ENVIRONMENT_BROWSER",
                    "android": "ENVIRONMENT_ANDROID",
                }
                env = env_map.get(
                    tool.get("environment", "browser"), "ENVIRONMENT_BROWSER"
                )
                cu_tool: dict = {
                    "computerUse": {
                        "environment": env,
                    }
                }
                excluded = tool.get("excluded_predefined_functions")
                if excluded:
                    cu_tool["computerUse"]["excludedPredefinedFunctions"] = excluded
                request_tools.append(cu_tool)
            elif hasattr(tool, "dump_for"):
                # Regular Tool object
                function_declarations.append(cast(Any, tool).dump_for("google"))
            elif isinstance(tool, dict):
                # Raw dict tool - assume it's a function declaration
                function_declarations.append(tool)

        if function_declarations:
            request_tools.append({"functionDeclarations": function_declarations})

        if request_tools:
            request_json["tools"] = request_tools

    # Handle JSON mode
    if sampling_params.json_mode and model.supports_json:
        generation_config["responseMimeType"] = "application/json"

    # Handle global media resolution for Gemini 3.
    if sampling_params.media_resolution is not None:
        is_gemini_3 = _is_gemini_3_or_later(model.name)
        if is_gemini_3:
            # generationConfig.mediaResolution is a scalar enum. The lowercase
            # library values map directly to Gemini's uppercase enum names.
            generation_config["mediaResolution"] = (
                sampling_params.media_resolution.upper()
            )
        else:
            # Warn if trying to use media_resolution on non-Gemini-3 models
            maybe_warn(
                "WARN_MEDIA_RESOLUTION_UNSUPPORTED",
                model_name=model.name,
            )

    return request_json


class GeminiRequest(APIRequestBase):
    def __init__(self, context: RequestContext):
        super().__init__(context=context)

        # Warn if cache is specified for Gemini model
        if self.context.cache is not None:
            maybe_warn(
                "WARN_CACHING_UNSUPPORTED",
                model_name=self.context.model_name,
                cache_param=self.context.cache,
            )

        # Skills are only supported by Anthropic
        if self.context.skills:
            raise NotImplementedError(
                "Skills are only supported by Anthropic. "
                "Use an Anthropic model (e.g., claude-4.5-haiku) to use skills."
            )

        self.model = APIModel.from_registry(self.context.model_name)

    async def build_request(self):
        self.url = f"{self.model.api_base}/models/{self.model.name}:generateContent"
        if self.context.on_text_delta is not None:
            self.url = (
                self.url.removesuffix(":generateContent")
                + ":streamGenerateContent?alt=sse"
            )
        api_key = os.getenv(self.model.api_key_env_var)
        if not api_key:
            raise ValueError(
                f"API key environment variable {self.model.api_key_env_var} not set"
            )
        self.request_header = self.merge_headers(
            {"Content-Type": "application/json", "x-goog-api-key": api_key},
            exclude_patterns=["anthropic", "openai", "mistral", "x-goog-api-key"],
        )

        self.request_json = await _build_gemini_request(
            self.model,
            self.context.prompt,
            self.context.tools,  # type: ignore
            self.context.sampling_params,
        )

    async def handle_response(self, http_response: ClientResponse) -> APIResponse:
        if (
            self.context.on_text_delta is not None
            and 200 <= http_response.status < 300
            and "text/event-stream" in http_response.headers.get("Content-Type", "")
        ):
            http_response = await read_provider_stream(
                http_response, self.context, "gemini"
            )
        is_error = False
        error_message = None
        thinking = None
        content = None
        usage = None
        status_code = http_response.status
        mimetype = http_response.headers.get("Content-Type", None)
        data = None
        assert self.context.status_tracker

        if status_code >= 200 and status_code < 300:
            try:
                data = await http_response.json()
            except Exception as e:
                is_error = True
                error_message = (
                    f"Error calling .json() on response w/ status {status_code}: {e}"
                )

            if not is_error:
                assert data
                try:
                    # Parse Gemini response format
                    parts = []

                    if "candidates" in data and data["candidates"]:
                        candidate = data["candidates"][0]
                        if "content" in candidate and "parts" in candidate["content"]:
                            for part in candidate["content"]["parts"]:
                                # Extract thought signature if present
                                raw_sig = part.get("thoughtSignature")
                                thought_sig = (
                                    ThoughtSignature(raw_sig, provider="gemini")
                                    if raw_sig is not None
                                    else None
                                )

                                if part.get("thought") and "text" in part:
                                    parts.append(
                                        Thinking(
                                            content=part["text"],
                                            thought_signature=thought_sig,
                                        )
                                    )
                                elif "text" in part:
                                    parts.append(
                                        Text(
                                            part["text"],
                                            thought_signature=thought_sig,
                                        )
                                    )
                                elif "thought" in part:
                                    # Thought with optional signature
                                    parts.append(
                                        Thinking(
                                            content=part["thought"],
                                            thought_signature=thought_sig,
                                        )
                                    )
                                elif "functionCall" in part:
                                    func_call = part["functionCall"]
                                    # Generate a unique ID since Gemini doesn't provide one
                                    tool_id = (
                                        func_call.get("id")
                                        or f"call_{uuid.uuid4().hex[:8]}"
                                    )
                                    parts.append(
                                        ToolCall(
                                            id=tool_id,
                                            name=func_call["name"],
                                            arguments=func_call.get("args", {}),
                                            thought_signature=thought_sig,
                                        )
                                    )
                                elif thought_sig:
                                    parts.append(
                                        Text("", thought_signature=thought_sig)
                                    )

                    content = Message("assistant", parts)

                    # Extract usage information if present
                    if "usageMetadata" in data:
                        usage_data = data["usageMetadata"]
                        usage = Usage.from_gemini_usage(usage_data)

                except Exception as e:
                    is_error = True
                    error_message = f"Error parsing Gemini response: {str(e)}"

        elif mimetype and "json" in mimetype.lower():
            is_error = True
            try:
                data = await http_response.json()
                error_message = json.dumps(data)
            except Exception:
                error_message = (
                    f"HTTP {status_code} with JSON content type but failed to parse"
                )
        else:
            is_error = True
            text = await http_response.text()
            error_message = text

        # Handle special kinds of errors
        retry_with_different_model = status_code in [
            529,
            429,
            400,
            401,
            403,
            404,
            413,
            500,
            502,
            503,
            504,
        ]
        # Auth errors (401, 403) and model not found (404) are unrecoverable - blocklist this model
        give_up_if_no_other_models = status_code in [401, 403, 404]
        if is_error and error_message is not None:
            if "rate limit" in error_message.lower() or status_code == 429:
                retry_after = parse_retry_after(http_response)
                error_message += " (Rate limit error, triggering cooldown.)"
                self.context.status_tracker.rate_limit_exceeded(retry_after)
            if (
                "context length" in error_message.lower()
                or "token limit" in error_message.lower()
            ):
                error_message += " (Context length exceeded, set retries to 0.)"
                self.context.attempts_left = 0

        return APIResponse(
            id=self.context.task_id,
            status_code=status_code,
            is_error=is_error,
            error_message=error_message,
            prompt=self.context.prompt,
            content=content,
            thinking=thinking,
            model_internal=self.context.model_name,
            sampling_params=self.context.sampling_params,
            usage=usage,
            raw_response=data,
            finish_reason=(data.get("candidates") or [{}])[0].get("finishReason")
            if data
            else None,
            retry_with_different_model=retry_with_different_model,
            give_up_if_no_other_models=give_up_if_no_other_models,
        )


def _invalid_vertex_override(choice: object) -> str | None:
    """Why one DELUGE_VERTEX_REGIONS_JSON value is unusable, or None if valid."""
    if isinstance(choice, str):
        return None if choice.strip() else "an empty location"
    if isinstance(choice, list):
        if not choice:
            return "an empty list"
        if not all(isinstance(r, str) and r.strip() for r in choice):
            return "a list with a non-string or empty location"
        return None
    if isinstance(choice, dict):
        if not choice:
            return "an empty weights object"
        weights = list(choice.values())
        if not all(isinstance(r, str) and r.strip() for r in choice):
            return "an empty location in weights"
        if not all(
            isinstance(w, (int, float))
            and not isinstance(w, bool)
            and math.isfinite(w)
            and w >= 0
            for w in weights
        ):
            return "weights that aren't finite non-negative numbers"
        if sum(weights) <= 0:
            return "weights that sum to zero"
        return None
    return f"a {type(choice).__name__} instead of a location, list or weights"


@functools.lru_cache(maxsize=8)
def _vertex_overrides(raw: str) -> dict:
    """Parse DELUGE_VERTEX_REGIONS_JSON. Anything invalid is ignored as a whole,
    with a warning (once per value), so requests fall back to VERTEX_LOCATION
    instead of failing or silently using part of a malformed config."""
    try:
        overrides = json.loads(raw)
    except json.JSONDecodeError as e:
        problem = f"is not valid JSON ({e.msg})"
    else:
        if not isinstance(overrides, dict):
            problem = "must be a JSON object mapping models to locations"
        else:
            problem = next(
                (
                    f"maps {key!r} to {reason}"
                    for key, value in overrides.items()
                    if (reason := _invalid_vertex_override(value))
                ),
                None,
            )
            if problem is None:
                return overrides
    warnings.warn(
        f"Ignoring DELUGE_VERTEX_REGIONS_JSON: it {problem}. "
        "Using VERTEX_LOCATION (default 'global') for every model.",
        stacklevel=2,
    )
    return {}


def _vertex_location(model_name: str, model_id: str | None) -> str:
    """The Vertex location for one model.

    DELUGE_VERTEX_REGIONS_JSON overrides it per model, keyed by registry ID or
    model name, with a location, a list of locations, or weights, e.g.
    '{"gemini-4-hydrogen-vertex": "us"}'. Which locations serve a model
    depends on the Google Cloud project, so one VERTEX_LOCATION can't fit
    every model. Without an override (or with an invalid one, which is ignored
    with a warning): VERTEX_LOCATION, then "global".
    """
    raw = os.getenv("DELUGE_VERTEX_REGIONS_JSON", "").strip()
    overrides = _vertex_overrides(raw) if raw else {}
    choice = overrides.get(model_id) if model_id else None
    if choice is None:
        choice = overrides.get(model_name)
    if isinstance(choice, str):
        return choice.strip().lower()
    if isinstance(choice, list):
        return random.choice(choice).strip().lower()
    if isinstance(choice, dict):
        regions = list(choice)
        weights = [choice[r] for r in regions]
        return random.choices(regions, weights=weights)[0].strip().lower()
    return os.getenv("VERTEX_LOCATION", "global").lower()


def vertex_generate_content_url(model_name: str, model_id: str | None = None) -> str:
    """generateContent URL for a Vertex model (location: see _vertex_location).

    API-key requests omit the project (Vertex derives it from the key).
    Live-verified for "global" and "us"; regional endpoints are untested.
    """
    location = _vertex_location(model_name, model_id)
    if location == "global":
        base = "https://aiplatform.googleapis.com"
    elif location in {"us", "eu"}:
        base = f"https://aiplatform.{location}.rep.googleapis.com"
    else:
        base = f"https://{location}-aiplatform.googleapis.com"
    return f"{base}/v1beta1/publishers/google/models/{model_name}:generateContent"


class VertexGeminiRequest(GeminiRequest):
    async def build_request(self):
        self.url = vertex_generate_content_url(self.model.name, self.model.id)
        if self.context.on_text_delta is not None:
            self.url = (
                self.url.removesuffix(":generateContent")
                + ":streamGenerateContent?alt=sse"
            )
        api_key = os.getenv(self.model.api_key_env_var)
        if not api_key:
            raise ValueError(
                f"API key environment variable {self.model.api_key_env_var} not set"
            )
        self.request_header = self.merge_headers(
            {"Content-Type": "application/json"},
            exclude_patterns=["anthropic", "openai", "mistral", "x-goog-api-key"],
        )
        self.request_header["x-goog-api-key"] = api_key
        for message in self.context.prompt.messages:
            for part in message.parts:
                if (
                    isinstance(part, File)
                    and part.is_remote
                    and part.remote_provider == "google"
                ):
                    raise ValueError(
                        "Gemini Files API uploads cannot be used with Vertex AI; "
                        "provide the file as local bytes or a path for inline data."
                    )
        self.request_json = await _build_gemini_request(
            self.model,
            self.context.prompt,
            self.context.tools,
            self.context.sampling_params,
        )
