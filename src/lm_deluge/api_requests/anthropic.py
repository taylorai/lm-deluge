import json
import os

from aiohttp import ClientResponse

from lm_deluge.api_requests.context import RequestContext
from lm_deluge.tool import MCPServer, Skill, Tool
from lm_deluge.usage import Usage
from lm_deluge.util.schema import (
    prepare_output_schema,
    transform_schema_for_anthropic,
)
from lm_deluge.warnings import maybe_warn

from ..config import named_reasoning_effort
from ..models import APIModel, normalize_reasoning_effort
from ..prompt import Conversation
from .anthropic_utils import (
    is_anthropic_thinking_prefix_mismatch,
    parse_anthropic_response_content,
)
from .base import APIRequestBase, APIResponse, parse_retry_after
from .message_threads import (
    MESSAGE_THREADS_BETA,
    REPLAY_ERROR_CODES,
    UNSUPPORTED_ERROR_CODE,
    ThreadPlan,
    plan_thread_request,
    record_thread_turn,
    supports_message_threads,
    thread_error_code,
)
from .streaming import apply_cache_ttl, read_anthropic_stream


def _add_beta(headers: dict, beta: str):
    if "anthropic-beta" in headers and headers["anthropic-beta"]:
        if beta not in headers["anthropic-beta"]:
            headers["anthropic-beta"] += f",{beta}"
    else:
        headers["anthropic-beta"] = beta


def _is_claude_46(model: APIModel) -> bool:
    return model.id in {"claude-4.6-opus", "claude-4.6-sonnet"} or "4-6" in model.name


def _is_claude_5_5_sonnet(model: APIModel) -> bool:
    return model.id == "claude-5.5-sonnet" or "claude-sonnet-5-5" in model.name


def _is_claude_5_sonnet(model: APIModel) -> bool:
    # "claude-sonnet-5" is a prefix of "claude-sonnet-5-5", so exclude 5.5.
    return (
        model.id == "claude-5-sonnet" or "claude-sonnet-5" in model.name
    ) and not _is_claude_5_5_sonnet(model)


def _is_claude_5_sonnet_family(model: APIModel) -> bool:
    return _is_claude_5_sonnet(model) or _is_claude_5_5_sonnet(model)


def _is_claude_5_5_haiku(model: APIModel) -> bool:
    return model.id == "claude-5.5-haiku" or "claude-haiku-5-5" in model.name


def _is_claude_5_5_opus(model: APIModel) -> bool:
    return model.id == "claude-5.5-opus" or "claude-opus-5-5" in model.name


def _is_claude_5_opus(model: APIModel) -> bool:
    # "claude-opus-5" is a prefix of "claude-opus-5-5", so exclude 5.5.
    return (
        model.id == "claude-5-opus" or "claude-opus-5" in model.name
    ) and not _is_claude_5_5_opus(model)


def _is_claude_fable(model: APIModel) -> bool:
    return "claude-fable-5" in model.name


def _is_claude_fable_51(model: APIModel) -> bool:
    return model.id == "claude-fable-5.1" or "claude-fable-5-1" in model.name


def _is_claude_fable_52(model: APIModel) -> bool:
    return model.id == "claude-fable-5.2" or "claude-fable-5-2" in model.name


def _is_claude_fable_51_or_newer(model: APIModel) -> bool:
    """Fable models that bind thinking blocks and reject forced tool use."""
    return _is_claude_fable_51(model) or _is_claude_fable_52(model)


def _always_on_thinking_label(model: APIModel) -> str | None:
    """Display name for models whose thinking cannot be disabled, else None."""
    if _is_claude_fable(model):
        return "Claude Fable"
    if _is_claude_5_5_opus(model):
        return "Claude Opus 5.5"
    return None


def _forced_tool_choice_label(model: APIModel) -> str | None:
    """Display name for models that reject tool_choice any/tool, else None."""
    if _is_claude_fable_51(model):
        return "Claude Fable 5.1"
    if _is_claude_fable_52(model):
        return "Claude Fable 5.2"
    if _is_claude_5_5_opus(model):
        return "Claude Opus 5.5"
    if _is_claude_5_5_sonnet(model):
        return "Claude Sonnet 5.5"
    return None


def _disabled_thinking_config(model: APIModel) -> dict:
    # Sonnet 5.5 rejects type "disabled"; "between_tools" is its lowest setting.
    if _is_claude_5_5_sonnet(model):
        return {"type": "between_tools"}
    return {"type": "disabled"}


def _is_claude_47(model: APIModel) -> bool:
    return (
        model.id
        in {
            "claude-4.7-opus",
            "claude-4.8-opus",
            "claude-fable-5",
            "claude-5-opus",
        }
        or any(version in model.name for version in ("4-7", "4-8"))
        or "fable-5" in model.name
        or "claude-opus-5" in model.name
    )


def _is_claude_46_or_newer(model: APIModel) -> bool:
    return (
        _is_claude_46(model)
        or _is_claude_47(model)
        or _is_claude_5_sonnet_family(model)
        or _is_claude_5_5_haiku(model)
    )


def _removes_manual_thinking_budget(model: APIModel) -> bool:
    return (
        _is_claude_47(model)
        or _is_claude_5_sonnet_family(model)
        or _is_claude_5_5_haiku(model)
    )


def _thinks_by_default(model: APIModel) -> bool:
    """Models whose API default enables thinking without a caller override."""
    return (
        _is_claude_fable(model)
        or _is_claude_5_opus(model)
        or _is_claude_5_5_opus(model)
        or _is_claude_5_sonnet_family(model)
        or _is_claude_5_5_haiku(model)
    )


def _adaptive_thinking_config(model: APIModel) -> dict:
    thinking_config: dict = {"type": "adaptive"}
    # Claude 4.7+ default display to "omitted" (empty thinking text), so ask for
    # summarized thinking to let callers observe reasoning; signatures replay
    # identically either way.
    if _is_claude_47(model) or _thinks_by_default(model):
        thinking_config["display"] = "summarized"
    return thinking_config


def _supports_ga_effort(model: APIModel) -> bool:
    # Version checks are name-aware so Bedrock variants of the same models
    # (e.g. claude-4.6-opus-bedrock) are recognized too. Opus 4.5 supports GA
    # effort on the direct API only — Bedrock rejects output_config on it with
    # "Extra inputs are not permitted" (verified live).
    return _is_claude_46_or_newer(model) or model.id == "claude-4.5-opus"


def _anthropic_output_effort(
    effort: str | None, model: APIModel | None = None
) -> str | None:
    """Map the independent global_effort/verbosity output-control parameter."""
    if effort is None:
        return None
    if effort == "minimal":
        return "low"
    if effort == "xhigh":
        # xhigh is a real Anthropic effort value on 4.7+; older models
        # don't accept it, so we map it to "max" there.
        if model is not None and ("xhigh" in model.reasoning_efforts):
            return "xhigh"
        return "max"
    if effort in {"low", "medium", "high", "max"}:
        return effort
    return None


def _requested_output_effort(sampling_params) -> str | None:
    return sampling_params.verbosity or sampling_params.global_effort


def _transform_tool_schema_for_anthropic(tool: dict) -> dict:
    """Strip Anthropic-unsupported schema constraints from tool payloads."""
    transformed_tool = dict(tool)

    input_schema = transformed_tool.get("input_schema")
    if isinstance(input_schema, dict):
        transformed_tool["input_schema"] = transform_schema_for_anthropic(input_schema)

    custom_tool = transformed_tool.get("custom")
    if isinstance(custom_tool, dict):
        transformed_custom_tool = dict(custom_tool)
        custom_input_schema = transformed_custom_tool.get("input_schema")
        if isinstance(custom_input_schema, dict):
            transformed_custom_tool["input_schema"] = transform_schema_for_anthropic(
                custom_input_schema
            )
        transformed_tool["custom"] = transformed_custom_tool

    return transformed_tool


def _validate_anthropic_request_config(
    model: APIModel, context: RequestContext, request_json: dict
) -> None:
    thinking = request_json.get("thinking")
    thinking_enabled = isinstance(thinking, dict) and thinking.get("type") in {
        "adaptive",
        "enabled",
    }

    if (
        model.provider == "anthropic"
        and thinking_enabled
        and "temperature" in request_json
        and request_json["temperature"] != 1.0
    ):
        raise ValueError(
            f"Invalid config for model '{context.model_name}': Anthropic requires "
            "temperature=1 when thinking is enabled or adaptive. Set temperature=1, "
            "or disable thinking with reasoning_effort='none'."
        )

    disable_limited_label = (
        "Claude Opus 5"
        if _is_claude_5_opus(model)
        else "Claude Haiku 5.5"
        if _is_claude_5_5_haiku(model)
        else None
    )
    if disable_limited_label is not None and isinstance(thinking, dict):
        output_config = request_json.get("output_config")
        effort = (
            output_config.get("effort") if isinstance(output_config, dict) else None
        )
        if thinking.get("type") == "disabled" and effort in {"xhigh", "max"}:
            raise ValueError(
                f"Invalid config for model '{context.model_name}': "
                f"{disable_limited_label} cannot disable thinking at effort "
                f"'{effort}'. Use effort='high' or lower, or keep thinking enabled."
            )

    if _is_claude_5_5_sonnet(model) and isinstance(thinking, dict):
        output_config = request_json.get("output_config")
        effort = (
            output_config.get("effort") if isinstance(output_config, dict) else None
        )
        if thinking.get("type") == "disabled":
            raise ValueError(
                f"Invalid config for model '{context.model_name}': Claude Sonnet "
                "5.5 does not accept thinking type 'disabled'. Use "
                "reasoning_effort='none' (sent as 'between_tools') instead."
            )
        if thinking.get("type") == "between_tools" and effort in {"xhigh", "max"}:
            raise ValueError(
                f"Invalid config for model '{context.model_name}': Claude Sonnet "
                f"5.5 cannot turn thinking off at effort '{effort}'. Use "
                "effort='high' or lower, or keep thinking enabled."
            )

    always_on_label = _always_on_thinking_label(model)
    if (
        always_on_label is not None
        and isinstance(thinking, dict)
        and thinking.get("type") == "disabled"
    ):
        raise ValueError(
            f"Invalid config for model '{context.model_name}': "
            f"{always_on_label} thinking is always on and cannot be disabled."
        )

    forced_tool_label = _forced_tool_choice_label(model)
    tool_choice = request_json.get("tool_choice")
    if (
        forced_tool_label is not None
        and isinstance(tool_choice, dict)
        and tool_choice.get("type") in {"any", "tool"}
    ):
        raise ValueError(
            f"Invalid config for model '{context.model_name}': "
            f"{forced_tool_label} does not support forced tool use. Use "
            "tool_choice type 'auto' or 'none'."
        )


def _validate_always_on_thinking_context(
    model: APIModel, context: RequestContext
) -> None:
    label = _always_on_thinking_label(model)
    if label is None:
        return

    sampling_params = context.sampling_params
    if sampling_params.reasoning_effort == "none":
        raise ValueError(
            f"Invalid config for model '{context.model_name}': {label} "
            "thinking is always on; reasoning_effort='none' cannot be honored. "
            "Use reasoning_effort='low' for the least reasoning."
        )
    if (
        sampling_params.thinking_budget is not None
        and sampling_params.thinking_budget <= 0
    ):
        raise ValueError(
            f"Invalid config for model '{context.model_name}': {label} "
            "thinking is always on; a non-positive thinking_budget cannot be "
            "honored. Use reasoning_effort='low' for the least reasoning."
        )

    requested_output_effort = _requested_output_effort(sampling_params)
    if requested_output_effort == "none":
        raise ValueError(
            f"Invalid config for model '{context.model_name}': {label} "
            "does not support output effort 'none'. Use 'low' instead."
        )


def _apply_thinking_binding_controls(
    model: APIModel,
    context: RequestContext,
    request_json: dict,
    *,
    bedrock: bool = False,
) -> bool:
    # Opus 5.5 / Sonnet 5.5 binding controls are not yet verified on Bedrock,
    # where the beta header is rejected until AWS enables it per model.
    if not (
        _is_claude_fable_51_or_newer(model)
        or (_is_claude_5_5_opus(model) and not bedrock)
        or (_is_claude_5_5_sonnet(model) and not bedrock)
    ):
        return False

    # Sonnet 5.5 rejects block_binding alongside between_tools thinking.
    thinking = request_json.get("thinking")
    if (
        _is_claude_5_5_sonnet(model)
        and isinstance(thinking, dict)
        and thinking.get("type") == "between_tools"
    ):
        return False

    behavior = context.thinking_prefix_mismatch
    if behavior not in {"error", "drop_block"}:
        raise ValueError(
            "thinking_prefix_mismatch must be either 'error' or 'drop_block'"
        )

    if not isinstance(thinking, dict) or thinking.get("type") != "adaptive":
        label = _always_on_thinking_label(model) or "Claude Sonnet 5.5"
        raise ValueError(
            f"Invalid config for model '{context.model_name}': "
            f"{label} thinking binding controls require adaptive thinking."
        )

    thinking["block_binding"] = {"prefix_mismatch_behavior": behavior}
    return True


def apply_anthropic_reasoning_config(
    model: APIModel,
    context: RequestContext,
    request_json: dict,
) -> None:
    """Apply output-effort and extended-thinking settings to a Messages-format
    request body (in place). Shared by the direct Anthropic and Bedrock request
    builders, which supply a normalized context, so both routes forward the
    same reasoning arguments.
    """
    sampling_params = context.sampling_params

    if model.provider == "deepseek" and model.reasoning_model:
        # DeepSeek's Anthropic-format API thinks by default, takes effort via
        # output_config, and toggles thinking with enabled/disabled (no budgets).
        # A non-positive thinking_budget means thinking off; positive budgets
        # have no DeepSeek equivalent, so the effort (or default) applies.
        effort = sampling_params.reasoning_effort
        budget = sampling_params.thinking_budget
        if effort == "none" or (budget is not None and budget <= 0):
            request_json["thinking"] = {"type": "disabled"}
        elif effort != "default":
            request_json["output_config"] = {"effort": named_reasoning_effort(effort)}
        return

    requested_output_effort = _requested_output_effort(sampling_params)
    default_output_effort = (
        "high"
        if _supports_ga_effort(model)
        and (
            sampling_params.reasoning_effort != "default"
            or sampling_params.thinking_budget is not None
        )
        else None
    )
    effort = _anthropic_output_effort(
        requested_output_effort or default_output_effort, model=model
    )
    if _supports_ga_effort(model) and effort is not None:
        request_json["output_config"] = {"effort": effort}
    elif requested_output_effort is not None:
        maybe_warn("WARN_GLOBAL_EFFORT_UNSUPPORTED", model_name=context.model_name)

    # handle thinking
    if model.reasoning_model:
        if (
            sampling_params.thinking_budget is not None
            and sampling_params.reasoning_effort != "default"
        ):
            maybe_warn("WARN_THINKING_BUDGET_AND_REASONING_EFFORT")

        # Claude 4.6+ models support adaptive thinking mode.
        if (
            sampling_params.reasoning_effort == "default"
            and sampling_params.thinking_budget is None
        ):
            if _thinks_by_default(model):
                request_json["thinking"] = _adaptive_thinking_config(model)
        elif _is_claude_46_or_newer(model) and sampling_params.thinking_budget is None:
            if sampling_params.reasoning_effort == "none":
                # Opus 4.7/4.8 default thinking off, so omission disables it.
                # Models with always-on thinking are rejected by the Fable
                # validation above. Opus 5 needs an explicit wire value.
                if not _is_claude_47(model) or _is_claude_5_opus(model):
                    request_json["thinking"] = _disabled_thinking_config(model)
            else:
                request_json["thinking"] = _adaptive_thinking_config(model)
                # Map reasoning_effort to output_config.effort for newer Claude models.
                if sampling_params.reasoning_effort != "default":
                    mapped = named_reasoning_effort(sampling_params.reasoning_effort)
                    if mapped is not None:
                        if "output_config" not in request_json:
                            request_json["output_config"] = {}
                        output_config = request_json["output_config"]
                        assert isinstance(output_config, dict)
                        output_config["effort"] = mapped
        elif (
            sampling_params.thinking_budget is not None
            and _removes_manual_thinking_budget(model)
        ):
            # 4.7 rejects budget_tokens with 400. Translate to adaptive + effort.
            budget = sampling_params.thinking_budget
            if budget <= 0:
                translated_effort = "none"
            elif budget < 2048:
                translated_effort = "low"
            elif budget < 8192:
                translated_effort = "medium"
            elif budget < 32768:
                translated_effort = "high"
            else:
                # Budgets past high get the next level up: xhigh where the
                # model has it, otherwise max (or the nearest supported level).
                translated_effort = named_reasoning_effort(
                    normalize_reasoning_effort(
                        model,
                        "xhigh" if "xhigh" in model.reasoning_efforts else "max",
                    )
                )
            maybe_warn("WARN_CLAUDE_47_BUDGET_TOKENS_REMOVED", effort=translated_effort)
            if translated_effort != "none":
                request_json["thinking"] = _adaptive_thinking_config(model)
                mapped = translated_effort
                if mapped is not None:
                    if "output_config" not in request_json:
                        request_json["output_config"] = {}
                    output_config = request_json["output_config"]
                    assert isinstance(output_config, dict)
                    output_config["effort"] = mapped
            elif not _is_claude_47(model) or _is_claude_5_opus(model):
                # Opus 5 defaults thinking on, so a zero budget must send an
                # explicit disabled value (omission would enable thinking).
                request_json["thinking"] = _disabled_thinking_config(model)
        elif sampling_params.thinking_budget is not None:
            if _is_claude_46(model):
                maybe_warn("WARN_CLAUDE_46_BUDGET_TOKENS_DEPRECATED")
            budget = sampling_params.thinking_budget
            if budget > 0:
                request_json["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": budget,
                }
                if "top_p" in request_json:
                    request_json["top_p"] = max(request_json["top_p"], 0.95)
                request_json["temperature"] = 1.0
                max_tokens = request_json["max_tokens"]
                assert isinstance(max_tokens, int)
                request_json["max_tokens"] = max_tokens + budget
            else:
                request_json["thinking"] = {"type": "disabled"}
                if "kimi" in model.id and "thinking" in model.id:
                    maybe_warn("WARN_KIMI_THINKING_NO_REASONING")
        elif sampling_params.reasoning_effort != "default":
            effort = named_reasoning_effort(sampling_params.reasoning_effort)
            # translate reasoning effort of low, medium, high to budget tokens
            budget = {
                "none": 0,
                "minimal": 256,
                "low": 1024,
                "medium": 4096,
                "high": 16384,
            }.get(effort)
            assert isinstance(budget, int)
            if budget > 0:
                request_json["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": budget,
                }
                if "top_p" in request_json:
                    request_json["top_p"] = max(request_json["top_p"], 0.95)
                request_json["temperature"] = 1.0
                max_tokens = request_json["max_tokens"]
                assert isinstance(max_tokens, int)
                request_json["max_tokens"] = max_tokens + budget
            else:
                request_json["thinking"] = {"type": "disabled"}
                if "kimi" in model.id and "thinking" in model.id:
                    maybe_warn("WARN_KIMI_THINKING_NO_REASONING")

    else:
        if (
            sampling_params.reasoning_effort != "default"
            or sampling_params.thinking_budget is not None
        ) and not _is_claude_47(model):
            request_json["thinking"] = {"type": "disabled"}
        if sampling_params.reasoning_effort != "default":
            print("ignoring reasoning_effort for non-reasoning model")


def _build_anthropic_request(
    model: APIModel,
    context: RequestContext,
):
    if model.reasoning_model:
        sampling = context.sampling_params
        effort = normalize_reasoning_effort(model, sampling.reasoning_effort)
        context = context.copy(
            sampling_params=sampling.model_copy(update={"reasoning_effort": effort})
        )
    prompt = context.prompt
    cache_pattern = context.cache
    tools = context.tools
    sampling_params = context.sampling_params
    _validate_always_on_thinking_context(model, context)
    system_message, messages = prompt.to_anthropic(cache_pattern=cache_pattern)
    # if not system_message:
    #     print("WARNING: system_message is None")
    base_headers = {
        "x-api-key": os.getenv(model.api_key_env_var),
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }

    # Check if any messages contain uploaded files (file_id)
    # If so, add the files-api beta header
    for msg in prompt.messages:
        for file in msg.files:
            if file.is_remote and file.remote_provider == "anthropic":
                _add_beta(base_headers, "files-api-2025-04-14")
                break

    request_json = {
        "model": model.name,
        "messages": messages,
        "temperature": sampling_params.temperature,
        "top_p": sampling_params.top_p,
        "max_tokens": sampling_params.max_new_tokens,
    }

    # Claude 4.6+ models do not support assistant prefill (last assistant turn).
    if (
        _is_claude_46_or_newer(model)
        and messages
        and messages[-1].get("role") == "assistant"
    ):
        raise ValueError(
            "Claude 4.6+ models do not support assistant prefill. "
            "End the prompt with a user/tool message instead."
        )

    apply_anthropic_reasoning_config(model, context, request_json)

    if system_message is not None:
        request_json["system"] = system_message

    # handle temp + top_p for opus 4.1/sonnet 4.5.
    # TODO: make clearer / more user-friendly so there can be NotGiven
    # and user can control which one they want to use
    if "4-1" in model.name or "4-5" in model.name or "4-6" in model.name:
        request_json.pop("top_p")

    if _is_claude_46(model):
        thinking = request_json.get("thinking")
        thinking_enabled = isinstance(thinking, dict) and thinking.get("type") in {
            "adaptive",
            "enabled",
        }
        if thinking_enabled:
            request_json.pop("temperature", None)

    # Claude 4.7+ rejects non-default temperature, top_p, top_k with a 400.
    if _is_claude_47(model):
        request_json.pop("top_p", None)
        request_json.pop("temperature", None)

    # Claude Sonnet 5/5.5 and Haiku 5.5 reject non-default sampling parameters.
    # Because lm-deluge always materializes defaults, omit them entirely.
    if _is_claude_5_sonnet_family(model) or _is_claude_5_5_haiku(model):
        request_json.pop("top_p", None)
        request_json.pop("temperature", None)

    _validate_anthropic_request_config(model, context, request_json)

    # task_budget is Opus 4.7+ / Sonnet 5.5 only (beta).
    if sampling_params.task_budget is not None:
        if _is_claude_47(model) or _is_claude_5_5_sonnet(model):
            _add_beta(base_headers, "task-budgets-2026-03-13")
            output_config_tb: dict = request_json.get("output_config") or {}  # type: ignore[assignment]
            output_config_tb["task_budget"] = {
                "type": "tokens",
                "total": sampling_params.task_budget,
            }
            request_json["output_config"] = output_config_tb
        else:
            maybe_warn("WARN_TASK_BUDGET_UNSUPPORTED", model_name=context.model_name)

    # print(request_json)
    # Handle structured outputs (output_config.format) - GA version
    if context.output_schema:
        if model.supports_json:
            base_schema = prepare_output_schema(context.output_schema)

            # Apply Anthropic-specific transformations (move unsupported constraints to description)
            transformed_schema = transform_schema_for_anthropic(base_schema)

            # GA structured outputs use output_config.format (no beta header needed)
            if "output_config" not in request_json:
                request_json["output_config"] = {}
            request_json["output_config"]["format"] = {  # type: ignore[index]
                "type": "json_schema",
                "schema": transformed_schema,
            }
        else:
            print(
                f"WARNING: Model {model.name} does not support structured outputs. Ignoring output_schema."
            )
    elif sampling_params.json_mode:
        # Anthropic doesn't support basic json_mode without a schema
        maybe_warn("WARN_ANTHROPIC_JSON_MODE_UNSUPPORTED")

    # Note: Strict tools are now GA, no beta header needed

    if tools:
        mcp_servers = []
        tool_definitions = []
        for tool in tools:
            if isinstance(tool, Tool):
                # Only use strict mode if model supports structured outputs
                use_strict = sampling_params.strict_tools and model.supports_json
                tool_definitions.append(tool.dump_for("anthropic", strict=use_strict))
            elif isinstance(tool, dict) and "url" in tool:
                _add_beta(base_headers, "mcp-client-2025-04-04")
                mcp_servers.append(tool)
            elif isinstance(tool, dict):
                tool_definition = _transform_tool_schema_for_anthropic(tool)
                tool_definitions.append(tool_definition)

                # add betas if needed
                tool_type = tool_definition.get("type")
                if tool_type in [
                    "computer_20241022",
                    "text_editor_20241022",
                    "bash_20241022",
                ]:
                    _add_beta(base_headers, "computer-use-2024-10-22")
                elif tool_type == "computer_20251124":
                    # Claude Opus 4.5 - newest computer use with zoom support
                    _add_beta(base_headers, "computer-use-2025-11-24")
                elif tool_type == "computer_20250124":
                    _add_beta(base_headers, "computer-use-2025-01-24")
                elif tool_type == "code_execution_20250522":
                    _add_beta(base_headers, "code-execution-2025-05-22")
                elif tool_type in ["memory_20250818", "clear_tool_uses_20250919"]:
                    _add_beta(base_headers, "context-management-2025-06-27")

            elif isinstance(tool, MCPServer):
                _add_beta(base_headers, "mcp-client-2025-04-04")
                mcp_servers.append(tool.for_anthropic())

        # Add cache control to last tool if tools_only caching is specified
        if cache_pattern == "tools_only" and tool_definitions:
            tool_definitions[-1]["cache_control"] = {"type": "ephemeral"}

        request_json["tools"] = tool_definitions
        if len(mcp_servers) > 0:
            request_json["mcp_servers"] = mcp_servers

    # Handle Anthropic Skills
    skills = context.skills
    if skills:
        # Add required beta headers for skills
        _add_beta(base_headers, "code-execution-2025-08-25")
        _add_beta(base_headers, "skills-2025-10-02")

        # Build skills list for container
        skill_definitions = []
        for skill in skills:
            if isinstance(skill, Skill):
                skill_definitions.append(skill.for_anthropic())
            elif isinstance(skill, dict):
                # Allow raw dict format as well
                skill_definitions.append(skill)

        # Add container with skills (and optional container ID for reuse)
        container: dict = {"skills": skill_definitions}
        if context.container_id:
            container["id"] = context.container_id
        request_json["container"] = container

        # If skills are present, code_execution tool is required
        # Check if it's already in tools, if not add it
        has_code_execution = False
        if tools:
            for tool in tools:
                if isinstance(tool, dict) and tool.get("type", "").startswith(
                    "code_execution"
                ):
                    has_code_execution = True
                    break
        if not has_code_execution:
            # Add code_execution tool if not already present
            if "tools" not in request_json:
                request_json["tools"] = []
            assert isinstance(request_json["tools"], list)
            request_json["tools"].append(
                {"type": "code_execution_20250825", "name": "code_execution"}
            )

    # Automatic prompt caching: add top-level cache_control flag
    if cache_pattern == "automatic":
        request_json["cache_control"] = {"type": "ephemeral"}

    # Provider-specific passthrough params (e.g., inference_geo).
    if context.extra_body:
        passthrough = dict(context.extra_body)

        deprecated_output_format = passthrough.pop("output_format", None)
        if isinstance(deprecated_output_format, dict):
            if "output_config" not in request_json:
                request_json["output_config"] = {}
            request_json["output_config"]["format"] = deprecated_output_format  # type: ignore[index]

        output_config = passthrough.pop("output_config", None)
        if isinstance(output_config, dict):
            if "output_config" not in request_json:
                request_json["output_config"] = {}
            request_output_config = request_json["output_config"]
            if isinstance(request_output_config, dict):
                request_output_config.update(output_config)

        for key, value in passthrough.items():
            if key in {"model", "messages"}:
                continue
            request_json[key] = value

    if _apply_thinking_binding_controls(model, context, request_json):
        _add_beta(base_headers, "thinking-binding-controls-2026-08-01")

    # Passthrough fields may have changed thinking or output_config.effort.
    _validate_anthropic_request_config(model, context, request_json)

    # print("request json:", request_json)
    apply_cache_ttl(request_json, context.cache_ttl)
    return request_json, base_headers


class AnthropicRequest(APIRequestBase):
    def __init__(self, context: RequestContext):
        super().__init__(context=context)

        self.model = APIModel.from_registry(self.context.model_name)
        self._thread_plan: ThreadPlan | None = None
        self._thread_recovery = False

        # Lock images as bytes if caching is enabled
        if self.context.cache is not None:
            self.context.prompt.lock_images_as_bytes()

    async def build_request(self):
        self.url = f"{self.model.api_base}/messages"
        self.request_json, base_headers = _build_anthropic_request(
            self.model, self.context
        )
        if self.context.on_text_delta is not None:
            self.request_json["stream"] = True
        self.request_header = self.merge_headers(
            base_headers, exclude_patterns=["openai", "gemini", "mistral"]
        )
        self._thread_plan = None
        thread = self.context.message_thread
        if (
            thread is not None
            and not thread.unthreaded
            and supports_message_threads(self.model)
        ):
            _add_beta(self.request_header, MESSAGE_THREADS_BETA)
            self._thread_plan = plan_thread_request(
                thread,
                self.model,
                self.request_json,
                self.request_header,
                recovery=self._thread_recovery,
            )

    async def execute_once(self) -> APIResponse:
        response = await super().execute_once()
        thread = self.context.message_thread
        plan = self._thread_plan
        if thread is None or plan is None:
            return response
        if not response.is_error:
            reply = None
            if response.content is not None:
                # Digest the reply as the next turn's Conversation will send it,
                # so continuing can check the caller didn't edit it.
                _, reply = Conversation([response.content]).to_anthropic()
            record_thread_turn(thread, plan, self.model, response.raw_response, reply)
            return response

        # Thread errors are rejected before the model runs and cost no tokens,
        # so recover here instead of spending a client-level retry (which
        # would also treat a thread_not_found 404 as "model not found").
        code = thread_error_code(response.raw_response)
        if code == UNSUPPORTED_ERROR_CODE or (
            code == "thread_not_found" and plan.mode == "continue" and thread.replayed
        ):
            # The API can't thread this conversation: send it without `thread`.
            thread.unthreaded = True
            thread.reset()
            return await self.execute_once()
        if code in REPLAY_ERROR_CODES and plan.mode == "continue":
            thread.reset()
            self._thread_recovery = True
            return await self.execute_once()
        return response

    async def handle_response(self, http_response: ClientResponse) -> APIResponse:
        data = None
        is_error = False
        error_message = None
        thinking = None
        content = None
        usage = None
        container_id = None
        input_transformations = None
        finish_reason = None
        status_code = http_response.status
        mimetype = http_response.headers.get("Content-Type", None)
        rate_limits = {}
        assert self.context.status_tracker
        for header in [
            "anthropic-ratelimit-requests-limit",
            "anthropic-ratelimit-requests-remaining",
            "anthropic-ratelimit-requests-reset",
            "anthropic-ratelimit-tokens-limit",
            "anthropic-ratelimit-tokens-remaining",
            "anthropic-ratelimit-tokens-reset",
        ]:
            rate_limits[header] = http_response.headers.get(header, None)
        if 200 <= status_code < 300 and self.context.on_text_delta is not None:
            http_response = await read_anthropic_stream(http_response, self.context)
            status_code = http_response.status
            mimetype = http_response.headers.get("Content-Type")
        if status_code >= 200 and status_code < 300:
            try:
                data = await http_response.json()
                content, thinking = parse_anthropic_response_content(
                    data["content"],
                    summarized_thinking=_is_claude_47(self.model),
                )
                usage = Usage.from_anthropic_usage(data["usage"])
                if (
                    self.context.cache_ttl == "1h"
                    and "cache_creation" not in data["usage"]
                    and "ephemeral_1h_input_tokens" not in data["usage"]
                ):
                    usage.cache_write_1h_tokens = usage.cache_write_tokens
                finish_reason = data.get("stop_reason")
                input_transformations = data.get("input_transformations")
                if input_transformations:
                    maybe_warn(
                        "WARN_ANTHROPIC_THINKING_BLOCKS_DROPPED",
                        count=len(input_transformations),
                    )

                # Extract container ID if present (for skills/code execution)
                container_data = data.get("container")
                if container_data:
                    container_id = container_data.get("id")
            except Exception as e:
                is_error = True
                response_text = await http_response.text()
                error_message = f"Error calling .json() on response w/ status {status_code}: {e}. Response: {response_text[:500]}"
        elif mimetype and "json" in mimetype.lower():
            is_error = True  # expected status is 200, otherwise it's an error
            data = await http_response.json()
            error_message = json.dumps(data)

        else:
            is_error = True
            text = await http_response.text()
            error_message = text

        # handle special kinds of errors. TODO: make sure these are correct for anthropic
        retry_with_different_model = status_code in [529, 429, 400, 401, 403, 404, 413]
        # Auth errors (401, 403) and model not found (404) are unrecoverable - blocklist this model
        give_up_if_no_other_models = status_code in [401, 403, 404]
        if is_error and error_message is not None:
            if (
                "rate limit" in error_message.lower()
                or "overloaded" in error_message.lower()
            ):
                retry_after = parse_retry_after(http_response)
                error_message += " (Rate limit error, triggering cooldown.)"
                self.context.status_tracker.rate_limit_exceeded(retry_after)
            if "context length" in error_message:
                error_message += " (Context length exceeded, set retries to 0.)"
                self.context.attempts_left = 0
            is_thinking_prefix_mismatch = is_anthropic_thinking_prefix_mismatch(
                error_message
            )
            if is_thinking_prefix_mismatch:
                error_message += (
                    " (Thinking-prefix mismatch is permanent for this request; "
                    "automatic retries are disabled.)"
                )
                self.context.attempts_left = 0
                retry_with_different_model = False
            else:
                retry_with_different_model = True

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
            finish_reason=finish_reason,
            container_id=container_id,
            input_transformations=input_transformations,
            raw_response=data,
            retry_with_different_model=retry_with_different_model,
            give_up_if_no_other_models=give_up_if_no_other_models,
        )
