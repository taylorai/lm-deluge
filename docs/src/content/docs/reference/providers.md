---
title: Supported Providers
description: Inspect every model registered with LM Deluge and the environment variables they require.
---

All model metadata lives in `lm_deluge.models`. At import time, each provider module registers its models with the global `registry`, so you can inspect them programmatically:

```python
from lm_deluge.models import registry

print(len(registry), "models available")
print(next(iter(registry.values())))
```

`registry` maps **model IDs** (the values you pass to `LLMClient`) to `APIModel` objects containing API base URLs, env vars, pricing, and capability flags (`supports_json`, `supports_logprobs`, `supports_responses`, `reasoning_efforts`). To see the external name sent to the provider, inspect `APIModel.name`.

`APIModel.reasoning_efforts` is a tuple of supported levels: `none`, `minimal`,
`low`, `medium`, `high`, `xhigh`, `max`, or `numeric` (float effort). An empty tuple
means no reasoning support; the read-only `reasoning_model` property and
`find_models(reasoning_model=True)` remain available. Registry dictionaries may
supply a list, which is normalized to a tuple.

If you don't set `reasoning_effort`, LM Deluge sends no effort, thinking level,
or thinking budget: the provider's default applies. The request value defaults
to `"default"`; an explicit `None` is accepted as the same value for compatibility.
`"default"` passes through normalization unchanged and is never a supported level
in `APIModel.reasoning_efforts`. Thinking text may still be requested without
changing whether the model thinks.

Provider defaults vary by model: for example, medium on GPT-6, Opus 5.5 and
Haiku 5.5; high on Fable, Sonnet 5.5 and Gemini 4 Neon/Hydrogen; and max on
Kimi K3. Set the effort explicitly when cost or latency matters.

Anthropic documents that disabling thinking on Claude Opus 5 can cause tool
calls or XML tags to leak into text.

`effort` is an alias of `reasoning_effort` and accepts the same named levels, numeric values, `"default"`, and `None`. If explicit aliases disagree, construction raises `ValueError`; `None` and `"default"` count as unspecified. Don't use `global_effort`: it is deprecated, emits `DeprecationWarning`, and will be removed. Its meaning changed in 0.0.179: it used to be an alias of `verbosity` and is now an alias of `reasoning_effort`, so older code that set it to control output now changes reasoning instead. Use `reasoning_effort` (or `effort`) for reasoning and `verbosity` for output length. `verbosity` is independent: it accepts only `"low"`, `"medium"`, `"high"`, or `None`, and is sent only for OpenAI models that support verbosity (including Azure and Bedrock). Other models ignore it with a one-time warning.

On Claude models with GA effort support, explicit `reasoning_effort` also sets `output_config.effort`. Claude 4.5 Opus sends both its thinking token budget and that effort. `"none"` omits output effort; the provider default never invents a high output effort.

All providers share one fallback policy for unsupported named efforts, warning
once per model and conversion. The first supported substitute is selected:

| Requested | Substitutes, in preference order |
| --- | --- |
| none | minimal, low, medium, high, xhigh, max |
| minimal | none, low, medium, high, xhigh, max |
| low | minimal, medium, none, high, xhigh, max |
| medium | high, low, xhigh, minimal, max, none |
| high | xhigh, medium, max, low, minimal, none |
| xhigh | high, max, medium, low, minimal, none |
| max | xhigh, high, medium, low, minimal, none |

Numeric effort raises `ValueError` unless `numeric` is supported. Providers then
map supported levels to their API's effort names or thinking budgets. For one
release, `register_model` and legacy registry dictionaries still accept the old
reasoning flags, translating them with a `DeprecationWarning`; new code should
pass `reasoning_efforts` directly.

## Provider Modules

| Module | Provider | Required Environment Variables |
| --- | --- | --- |
| `lm_deluge.models.openai` | OpenAI (GPT-4.1, GPT-5, o-series, Codex, computer-use preview) | `OPENAI_API_KEY` |
| `lm_deluge.models.openrouter` | OpenRouter-hosted models | `OPENROUTER_API_KEY` |
| `lm_deluge.models.anthropic` / `lm_deluge.models.bedrock` | Anthropic (direct or via AWS Bedrock) | `ANTHROPIC_API_KEY` (direct) or AWS credentials for Bedrock |
| `lm_deluge.models.google` | Google Gemini | `GEMINI_API_KEY` |
| `lm_deluge.models.cohere` | Cohere Command + Embed models | `COHERE_API_KEY` |
| `lm_deluge.models.mistral` | Mistral models | `MISTRAL_API_KEY` |
| `lm_deluge.models.meta` | Meta Model API (Muse Spark) | `META_API_KEY` or `MODEL_API_KEY` |
| `lm_deluge.models.deepseek` | DeepSeek | `DEEPSEEK_API_KEY` |
| `lm_deluge.models.groq` | Groq-hosted Llama and Mixtral | `GROQ_API_KEY` |
| `lm_deluge.models.grok` | xAI Grok models | `GROK_API_KEY` |
| `lm_deluge.models.fireworks` | Fireworks-hosted models | `FIREWORKS_API_KEY` |
| `lm_deluge.models.together` | Together.ai models | `TOGETHER_API_KEY` |
| `lm_deluge.models.tinker` | Thinking Machines Inkling models via Tinker (`inkling-2-mini`, `inkling-2-mini-free`, `inkling-2-small`, `inkling-small`, `inkling`); `tinker://` checkpoint paths are registered automatically | `TINKER_API_KEY` |
| `lm_deluge.models.sail` | Sail Research open-weight models (`kimi-k3.1-pro-sail`, `glm-5.3-sail`, `glm-5.3-flash-sail`, `deepseek-v4.1-flash-1017-sail`, `deepseek-v4-flash-0731-sail`, `gemma-4-31b-sail`, `gemma-4-31b-nvfp4-sail`, `gemma-4-12b-sail`, `qwen3.6-35b-a3b-sail`) | `SAIL_API_KEY` |
| `lm_deluge.models.cerebras` | Cerebras inference | `CEREBRAS_API_KEY` |
| `lm_deluge.models.nvidia` | NVIDIA hosted NIM catalog | `NVIDIA_API_KEY` |
| `lm_deluge.models.kimi` | Moonshot/Kimi | `KIMI_API_KEY` |
| `lm_deluge.models.minimax` | MiniMax | `MINIMAX_API_KEY` |

Some providers (including Anthropic and Meta models) can also be accessed through AWS Bedrock using separate Bedrock registry entries and AWS credentials.

Muse Spark models support Chat Completions by default and the Responses API with
`use_responses_api=True`. For Meta Model API credentials, `META_API_KEY` takes
precedence over Meta's generic `MODEL_API_KEY` name. The contributor-tier model may
use prompts and completions to train future Meta models.

`LLMClient(..., stateless_responses=True)` enables client-managed Responses history
with encrypted reasoning replay. `False` selects stored Responses history, while the
default `None` uses the model's preferred mode. Muse Spark only supports stateless
mode and rejects `stateless_responses=False`.

### Sail service tiers

Sail models accept `service_tier="asap"` (the default), `"balanced"`, or `"flex"`
on any request method, e.g. `process_prompts_async(..., service_tier="balanced")`.
Flex requires `LLMClient(..., use_responses_api=True, background=True)`, and asap
cannot run in the background. `qwen3.6-35b-a3b-sail` is flex-only.

Retries never start duplicate work on Sail. Each request carries an
`Idempotency-Key` that stays the same across retries, so Sail returns the
original result (waiting out any `409 Retry-After` while it is still running). A
background attempt that hits `request_timeout` leaves the response running, and
the next attempt resumes polling it. Each timeout still uses up a retry, though,
and the first turn of a run can queue for up to 5 minutes on balanced and 1 hour
on flex, so lm-deluge warns when `request_timeout` is shorter than that (set it
to e.g. `300` or `3600`).

## Discovering Models at Runtime

```python
from lm_deluge.models import registry

anthropic = [cfg for cfg in registry.values() if cfg.api_spec == "anthropic"]
reasoning = [cfg for cfg in registry.values() if cfg.reasoning_model]

for cfg in reasoning:
    print(cfg.id, cfg.name, cfg.supports_responses)
```

Use this approach to build CLI selectors, validate configuration files, or dynamically choose models that support JSON mode, logprobs, background tasks, etc.

## Cost Metadata

Each `APIModel` includes `input_cost`, `cached_input_cost`, `cache_write_cost`, and `output_cost` (all per million tokens). `APIResponse.cost` is calculated automatically when the provider returns token usage data. Models with tier-dependent pricing (Sail) also carry `service_tier_costs`, applied from the `service_tier` the provider reports serving.

For the latest provider-specific pricing and rate limits, consult the upstream provider documentation; LM Deluge stores the values that were current when the model definitions were last updated.
