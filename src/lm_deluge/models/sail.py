# Sail Research (https://docs.sailresearch.com). OpenAI-compatible Chat
# Completions and Responses APIs. Pick a tier per request with service_tier:
#
#   asap     - default, low latency, foreground only
#   balanced - up to 5 min queueing on the first turn, foreground or background
#   flex     - up to 1 hour queueing on the first turn, background Responses only
#
# Registry costs are the ASAP prices; service_tier_costs holds the others and is
# applied from the tier Sail reports serving. Prices are USD per 1M tokens (2026-11).

SAIL_API_BASE = "https://api.sailresearch.com/v1"
SAIL_API_KEY_ENV_VAR = "SAIL_API_KEY"


def _sail_model(
    name: str,
    prices: dict[str, tuple[float, float, float]],
    *,
    supports_images: bool = False,
    reasoning_efforts: list[str] | None = None,
) -> dict:
    """Build a Sail registry entry. ``prices`` maps tier -> (input, cached, output).

    The first tier listed is the one Sail serves when service_tier is omitted.
    """
    tier_costs = {
        tier: {"input_cost": i, "cached_input_cost": c, "output_cost": o}
        for tier, (i, c, o) in prices.items()
    }
    default_tier = next(iter(prices))
    return {
        "name": name,
        "api_base": SAIL_API_BASE,
        "api_key_env_var": SAIL_API_KEY_ENV_VAR,
        "api_spec": "openai",
        "supports_json": True,
        "supports_responses": True,
        "supports_images": supports_images,
        "reasoning_efforts": reasoning_efforts or [],
        "service_tiers": list(prices),
        "service_tier_costs": tier_costs,
        **tier_costs[default_tier],
    }


SAIL_MODELS = {
    "kimi-k3.1-pro-sail": _sail_model(
        "moonshotai/Kimi-K3.1-Pro",
        {
            "asap": (1.50, 0.20, 10.00),
            "balanced": (1.20, 0.15, 8.00),
            "flex": (0.70, 0.10, 6.00),
        },
        supports_images=True,
        reasoning_efforts=["low", "medium", "high"],
    ),
    # Sail returns 400 for reasoning effort "none" on GLM-5.3.
    "glm-5.3-sail": _sail_model(
        "zai-org/GLM-5.3",
        {
            "asap": (0.98, 0.18, 3.08),
            "balanced": (0.50, 0.12, 2.50),
            "flex": (0.40, 0.08, 1.80),
        },
        reasoning_efforts=["low", "medium", "high", "max"],
    ),
    # NVIDIA NVFP4 quant.
    "glm-5.3-flash-sail": _sail_model(
        "zai-org/GLM-5.3-Flash",
        {
            "asap": (0.11, 0.02, 0.35),
            "balanced": (0.08, 0.02, 0.28),
            "flex": (0.05, 0.01, 0.18),
        },
        supports_images=True,
        reasoning_efforts=["none", "low", "medium", "high", "max"],
    ),
    "deepseek-v4.1-flash-1017-sail": _sail_model(
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        {
            "asap": (0.09, 0.006, 0.30),
            "balanced": (0.07, 0.005, 0.22),
            "flex": (0.05, 0.004, 0.15),
        },
        supports_images=True,
        reasoning_efforts=["none", "low", "medium", "high", "max"],
    ),
    "deepseek-v4-flash-0731-sail": _sail_model(
        "deepseek-ai/DeepSeek-V4-Flash-0731",
        {
            "asap": (0.09, 0.02, 0.18),
            "balanced": (0.07, 0.02, 0.14),
            "flex": (0.05, 0.01, 0.09),
        },
        reasoning_efforts=["none", "low", "medium", "high", "max"],
    ),
    "gemma-4-31b-sail": _sail_model(
        "google/gemma-4-31B-it",
        {
            "asap": (0.40, 0.20, 0.60),
            "balanced": (0.12, 0.08, 0.60),
            "flex": (0.06, 0.02, 0.30),
        },
        supports_images=True,
        reasoning_efforts=["low", "medium", "high"],
    ),
    "gemma-4-31b-nvfp4-sail": _sail_model(
        "nvidia/Gemma-4-31B-IT-NVFP4",
        {
            "asap": (0.14, 0.07, 0.40),
            "balanced": (0.11, 0.06, 0.32),
            "flex": (0.07, 0.04, 0.20),
        },
        supports_images=True,
        reasoning_efforts=["low", "medium", "high"],
    ),
    "gemma-4-12b-sail": _sail_model(
        "google/gemma-4-12B-it",
        {
            "asap": (0.30, 0.15, 2.00),
            "balanced": (0.10, 0.07, 2.00),
            "flex": (0.05, 0.02, 1.00),
        },
        supports_images=True,
        reasoning_efforts=["low", "medium", "high"],
    ),
    # Flex-only model.
    "qwen3.6-35b-a3b-sail": _sail_model(
        "Qwen/Qwen3.6-35B-A3B",
        {"flex": (0.05, 0.02, 0.40)},
        supports_images=True,
        reasoning_efforts=["low", "medium", "high"],
    ),
}
