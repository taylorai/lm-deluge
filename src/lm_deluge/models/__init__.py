from __future__ import annotations

import os
import random
import warnings
from dataclasses import dataclass, field

from ..api_requests.bedrock_auth import has_bedrock_auth
from ..api_requests.context import RequestContext
from ..config import ReasoningSupport
from ..reasoning import normalize_reasoning_effort as normalize_reasoning_effort
from ..warnings import maybe_warn
from .anthropic import ANTHROPIC_MODELS
from .arcee import ARCEE_MODELS

# Import and register all provider models
from .azure import AZURE_MODELS
from .bedrock import BEDROCK_MODELS
from .cerebras import CEREBRAS_MODELS
from .cloudflare import CLOUDFLARE_MODELS
from .cohere import COHERE_MODELS
from .deepseek import DEEPSEEK_MODELS
from .fireworks import FIREWORKS_MODELS
from .google import GOOGLE_MODELS
from .grok import XAI_MODELS
from .groq import GROQ_MODELS
from .inception import INCEPTION_MODELS
from .kimi import KIMI_MODELS
from .meta import META_MODELS
from .minimax import MINIMAX_MODELS
from .mistral import MISTRAL_MODELS
from .moondream import MOONDREAM_MODELS
from .nvidia import NVIDIA_MODELS
from .openai import OPENAI_MODELS
from .openrouter import OPENROUTER_MODELS
from .perceptron import PERCEPTRON_MODELS
from .sail import SAIL_MODELS
from .tinker import TINKER_MODELS
from .together import TOGETHER_MODELS
from .zai import ZAI_MODELS


@dataclass
class APIModel:
    id: str
    name: str
    api_base: str
    api_key_env_var: str
    api_spec: str
    api_key_env_var_fallbacks: list[str] = field(default_factory=list)
    provider: str = ""  # The actual provider (anthropic, openai, together, etc.)
    cached_input_cost: float | None = 0  # $ per million cached/read input tokens
    cache_write_cost: float | None = 0  # $ per million cache write tokens
    input_cost: float | None = 0  # $ per million input tokens
    output_cost: float | None = 0  # $ per million output tokens
    supports_json: bool = False
    supports_images: bool = False
    supports_logprobs: bool = False
    supports_responses: bool = False
    reasoning_efforts: tuple[ReasoningSupport, ...] = ()
    supports_verbosity: bool = False
    omit_default_sampling_params: bool = False
    stateless_responses: bool = False
    requires_stateless_responses: bool = False
    # Service tiers accepted for this model (empty = not validated). Tiers
    # priced differently from the base costs override them here, keyed by
    # tier, e.g. {"flex": {"input_cost": ..., "output_cost": ...}}.
    service_tiers: tuple[str, ...] = ()
    service_tier_costs: dict[str, dict[str, float]] = field(default_factory=dict)
    regions: list[str] | dict[str, int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.reasoning_efforts = tuple(self.reasoning_efforts)
        self.service_tiers = tuple(self.service_tiers)

    @property
    def reasoning_model(self) -> bool:
        return bool(self.reasoning_efforts)

    @classmethod
    def from_registry(cls, name: str):
        if name not in registry:
            raise ValueError(f"Model {name} not found in registry")
        cfg = registry[name]
        if isinstance(cfg, APIModel):
            return cfg
        return cls(**_translate_legacy_reasoning(cfg))

    def sample_region(self):
        if isinstance(self.regions, list):
            regions = self.regions
            weights = [1] * len(regions)
        elif isinstance(self.regions, dict):
            regions = list(self.regions.keys())
            weights = self.regions.values()
        else:
            raise ValueError("no regions to sample")
        return random.sample(regions, 1, counts=weights)[0]

    @property
    def api_key_env_vars(self) -> tuple[str, ...]:
        """Credential environment variables in deterministic precedence order."""
        return tuple(
            name
            for name in (self.api_key_env_var, *self.api_key_env_var_fallbacks)
            if name
        )

    def resolve_api_key(self) -> str | None:
        """Return the first configured credential for this model."""
        for env_var in self.api_key_env_vars:
            value = os.environ.get(env_var)
            if value:
                return value
        return None

    def check_reasoning_effort(self, effort: object) -> None:
        """Reject numeric reasoning effort for models that only take named levels."""
        if isinstance(effort, (int, float)) and "numeric" not in self.reasoning_efforts:
            raise ValueError(
                f"Model '{self.id}' does not support numeric reasoning_effort "
                f"({effort!r}); use a named level like 'low' or 'high'."
            )

    def make_request(self, context: RequestContext):
        from ..api_requests.common import CLASSES

        self.check_reasoning_effort(context.sampling_params.reasoning_effort)
        if (
            context.sampling_params.verbosity is not None
            and not self.supports_verbosity
        ):
            maybe_warn("WARN_VERBOSITY_UNSUPPORTED", model_name=context.model_name)

        api_spec = self.api_spec
        if (
            context.use_responses_api
            and self.supports_responses
            and api_spec == "openai"
        ):
            api_spec = "openai-responses"

        request_class = CLASSES.get(api_spec, None)
        if request_class is None:
            raise ValueError(f"Unsupported API spec: {api_spec}")
        return request_class(context=context)


_LEGACY_REASONING_FLAGS = {
    "supports_reasoning_none": "none",
    "supports_minimal_reasoning": "minimal",
    "supports_xhigh": "xhigh",
    "supports_max_reasoning": "max",
    "supports_float_reasoning_effort": "numeric",
}
_REASONING_ORDER: tuple[ReasoningSupport, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
    "numeric",
)


def _translate_legacy_reasoning(config: dict) -> dict:
    """Accept old registration dictionaries for one deprecation release."""
    config = dict(config)
    # Unsetting an effort now always omits it, so this flag has no effect.
    if config.pop("omit_default_reasoning_effort", None) is not None:
        warnings.warn(
            "omit_default_reasoning_effort is deprecated and has no effect: "
            "lm-deluge never sends an effort the caller did not set.",
            DeprecationWarning,
            stacklevel=3,
        )
    legacy = {
        key: config.pop(key)
        for key in ("reasoning_model", *_LEGACY_REASONING_FLAGS)
        if key in config
    }
    if any(value is not None for value in legacy.values()):
        warnings.warn(
            "Legacy reasoning flags are deprecated; use reasoning_efforts instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        levels = set(config.get("reasoning_efforts", ()))
        if legacy.get("reasoning_model"):
            levels.update(("low", "medium", "high"))
        levels.update(
            level for flag, level in _LEGACY_REASONING_FLAGS.items() if legacy.get(flag)
        )
        config["reasoning_efforts"] = tuple(
            level for level in _REASONING_ORDER if level in levels
        )
    return config


registry: dict[str, APIModel] = {}


def register_model(
    id: str,
    name: str,
    api_base: str,
    api_key_env_var: str,
    api_spec: str = "openai",
    provider: str = "",
    input_cost: float | None = 0,  # $ per million input tokens
    cached_input_cost: float | None = 0,
    cache_write_cost: float | None = 0,  # $ per million cache write tokens
    output_cost: float | None = 0,  # $ per million output tokens
    supports_json: bool = False,
    supports_images: bool = False,
    supports_logprobs: bool = False,
    supports_responses: bool = False,
    reasoning_model: bool | None = None,
    supports_minimal_reasoning: bool | None = None,
    supports_xhigh: bool | None = None,
    supports_max_reasoning: bool | None = None,
    supports_reasoning_none: bool | None = None,
    supports_float_reasoning_effort: bool | None = None,
    supports_verbosity: bool = False,
    omit_default_sampling_params: bool = False,
    omit_default_reasoning_effort: bool | None = None,  # deprecated, no effect
    stateless_responses: bool = False,
    requires_stateless_responses: bool = False,
    regions: list[str] | dict[str, int] = field(default_factory=list),
    aliases: list[str] | None = None,
    api_key_env_var_fallbacks: list[str] | None = None,
    # Parameters added after the legacy positional ones above.
    reasoning_efforts: tuple[ReasoningSupport, ...] | list[ReasoningSupport] = (),
    service_tiers: tuple[str, ...] | list[str] = (),
    service_tier_costs: dict[str, dict[str, float]] | None = None,
    # tokens_per_minute: int | None = None,
    # requests_per_minute: int | None = None,
) -> APIModel:
    """Register a model configuration and return the created APIModel.

    If ``aliases`` is provided, each alias is also inserted into the
    registry pointing to the **same** APIModel instance so that e.g.
    ``APIModel.from_registry("claude-sonnet-4-6")`` resolves to the
    canonical ``"claude-4.6-sonnet"`` entry.
    """
    reasoning_config = _translate_legacy_reasoning(
        {
            "reasoning_efforts": reasoning_efforts,
            "reasoning_model": reasoning_model,
            "supports_minimal_reasoning": supports_minimal_reasoning,
            "supports_xhigh": supports_xhigh,
            "supports_max_reasoning": supports_max_reasoning,
            "supports_reasoning_none": supports_reasoning_none,
            "supports_float_reasoning_effort": supports_float_reasoning_effort,
            "omit_default_reasoning_effort": omit_default_reasoning_effort,
        }
    )
    model = APIModel(
        id=id,
        name=name,
        api_base=api_base,
        api_key_env_var=api_key_env_var,
        api_key_env_var_fallbacks=list(api_key_env_var_fallbacks or []),
        api_spec=api_spec,
        provider=provider,
        cached_input_cost=cached_input_cost,
        cache_write_cost=cache_write_cost,
        input_cost=input_cost,
        output_cost=output_cost,
        supports_json=supports_json,
        supports_images=supports_images,
        supports_logprobs=supports_logprobs,
        supports_responses=supports_responses,
        reasoning_efforts=tuple(reasoning_config["reasoning_efforts"]),
        supports_verbosity=supports_verbosity,
        omit_default_sampling_params=omit_default_sampling_params,
        stateless_responses=stateless_responses,
        requires_stateless_responses=requires_stateless_responses,
        service_tiers=tuple(service_tiers),
        service_tier_costs=dict(service_tier_costs or {}),
        regions=regions,
        # tokens_per_minute=tokens_per_minute,
        # requests_per_minute=requests_per_minute,
    )
    if model.id in registry:
        existing = registry[model.id]
        print(
            f"WARNING: model id '{model.id}' already registered"
            f" (existing name='{existing.name}', new name='{model.name}')"
        )
    registry[model.id] = model
    for alias in aliases or []:
        if alias in registry:
            existing = registry[alias]
            # Only warn if the alias collides with a *different* model
            if existing.id != model.id:
                print(
                    f"WARNING: alias '{alias}' for '{model.id}' collides"
                    f" with existing model '{existing.id}'"
                )
        registry[alias] = model
    return model


# Register all models from all providers
# Maps each model dict to its provider name
_PROVIDER_MODELS = [
    (AZURE_MODELS, "azure"),
    (ANTHROPIC_MODELS, "anthropic"),
    (ZAI_MODELS, "zai"),
    (ARCEE_MODELS, "arcee"),
    (BEDROCK_MODELS, "bedrock"),
    (CLOUDFLARE_MODELS, "cloudflare"),
    (COHERE_MODELS, "cohere"),
    (DEEPSEEK_MODELS, "deepseek"),
    (FIREWORKS_MODELS, "fireworks"),
    (GOOGLE_MODELS, "google"),
    (XAI_MODELS, "xai"),
    (KIMI_MODELS, "kimi"),
    (META_MODELS, "meta"),
    (MINIMAX_MODELS, "minimax"),
    (MISTRAL_MODELS, "mistral"),
    (MOONDREAM_MODELS, "moondream"),
    (NVIDIA_MODELS, "nvidia"),
    (OPENAI_MODELS, "openai"),
    (OPENROUTER_MODELS, "openrouter"),
    (PERCEPTRON_MODELS, "perceptron"),
    (SAIL_MODELS, "sail"),
    (TINKER_MODELS, "tinker"),
    (TOGETHER_MODELS, "together"),
    (GROQ_MODELS, "groq"),
    (INCEPTION_MODELS, "inception"),
    (CEREBRAS_MODELS, "cerebras"),
]

for model_dict, provider_name in _PROVIDER_MODELS:
    for model_id, cfg in model_dict.items():
        # The mapping key is the canonical registry ID unless a provider entry
        # deliberately overrides it.
        register_model(**{"id": model_id, **cfg}, provider=provider_name)  # type: ignore[arg-type]


# print("Valid models:", registry.keys())


def find_models(
    *,
    provider: str | None = None,
    supports_json: bool | None = None,
    supports_images: bool | None = None,
    supports_logprobs: bool | None = None,
    reasoning_model: bool | None = None,
    min_input_cost: float | None = None,
    max_input_cost: float | None = None,
    min_output_cost: float | None = None,
    max_output_cost: float | None = None,
    name_contains: str | None = None,
    has_api_key: bool | None = None,
    sort_by: str | None = None,
    limit: int | None = None,
) -> list[APIModel]:
    """
    Find models matching the given criteria.

    All parameters are optional filters. Only models matching ALL specified
    criteria are returned.

    Args:
        provider: Filter by provider (e.g., "openai", "anthropic", "together", "fireworks")
        supports_json: Filter by JSON mode support
        supports_images: Filter by image input support
        supports_logprobs: Filter by logprobs support
        reasoning_model: Filter by reasoning model capability
        min_input_cost: Minimum input cost ($ per million tokens)
        max_input_cost: Maximum input cost ($ per million tokens)
        min_output_cost: Minimum output cost ($ per million tokens)
        max_output_cost: Maximum output cost ($ per million tokens)
        name_contains: Filter by substring in model ID (case-insensitive)
        has_api_key: Filter to only models whose API key env var is set in the environment
        sort_by: Sort results by "input_cost", "output_cost", "-input_cost", "-output_cost"
        limit: Maximum number of results to return

    Returns:
        List of APIModel objects matching all criteria
    """
    # Deduplicate: aliases create multiple registry entries for the same model.
    results = list({m.id: m for m in registry.values()}.values())

    if provider is not None:
        results = [m for m in results if m.provider == provider]

    if supports_json is not None:
        results = [m for m in results if m.supports_json == supports_json]

    if supports_images is not None:
        results = [m for m in results if m.supports_images == supports_images]

    if supports_logprobs is not None:
        results = [m for m in results if m.supports_logprobs == supports_logprobs]

    if reasoning_model is not None:
        results = [m for m in results if m.reasoning_model == reasoning_model]

    if min_input_cost is not None:
        results = [
            m
            for m in results
            if m.input_cost is not None and m.input_cost >= min_input_cost
        ]

    if max_input_cost is not None:
        results = [
            m
            for m in results
            if m.input_cost is not None and m.input_cost <= max_input_cost
        ]

    if min_output_cost is not None:
        results = [
            m
            for m in results
            if m.output_cost is not None and m.output_cost >= min_output_cost
        ]

    if max_output_cost is not None:
        results = [
            m
            for m in results
            if m.output_cost is not None and m.output_cost <= max_output_cost
        ]

    if name_contains is not None:
        name_lower = name_contains.lower()
        results = [m for m in results if name_lower in m.id.lower()]

    if has_api_key is not None:
        if has_api_key:
            results = [m for m in results if _has_model_auth(m)]
        else:
            results = [m for m in results if not _has_model_auth(m)]

    if sort_by is not None:
        reverse = sort_by.startswith("-")
        field = sort_by.lstrip("-")
        if field == "input_cost":
            results = [m for m in results if m.input_cost is not None]
            results.sort(key=lambda m: m.input_cost or 0, reverse=reverse)
        elif field == "output_cost":
            results = [m for m in results if m.output_cost is not None]
            results.sort(key=lambda m: m.output_cost or 0, reverse=reverse)

    if limit is not None:
        results = results[:limit]

    return results


def _has_model_auth(model: APIModel) -> bool:
    if model.api_spec == "bedrock":
        return has_bedrock_auth()
    return model.resolve_api_key() is not None
