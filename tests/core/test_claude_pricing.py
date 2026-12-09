"""Claude registry prices, first-party and Bedrock.

Expected values are Anthropic's published list prices, USD per million tokens
(https://platform.claude.com/docs/en/about-claude/pricing, checked 2026-12-09):
input, output, cache hit, 5-minute cache write. The first-party API and
Bedrock global endpoints are list price. Regional (``us.``) endpoints carry a 10 percent premium starting
with the Claude 4.5 generation, per the same page's cloud platform note.
"""

import math

from lm_deluge.api_requests.response import APIResponse
from lm_deluge.config import SamplingParams
from lm_deluge.models import APIModel
from lm_deluge.models.anthropic import ANTHROPIC_MODELS
from lm_deluge.models.bedrock import BEDROCK_MODELS
from lm_deluge.usage import Usage

LIST_PRICES = {
    "claude-fable-5.2": (8, 40, 0.20, 10),
    "claude-fable-5.1": (10, 50, 0.25, 12.5),
    "claude-fable-5": (10, 50, 1.00, 12.5),
    "claude-5.5-opus": (4, 20, 0.20, 5),
    "claude-5-opus": (5, 25, 0.50, 6.25),
    "claude-4.8-opus": (5, 25, 0.50, 6.25),
    "claude-4.7-opus": (5, 25, 0.50, 6.25),
    "claude-4.6-opus": (5, 25, 0.50, 6.25),
    "claude-4.5-opus": (5, 25, 0.50, 6.25),
    "claude-4.1-opus": (15, 75, 1.50, 18.75),
    "claude-4-opus": (15, 75, 1.50, 18.75),
    "claude-5.5-sonnet": (2, 10, 0.10, 2.5),
    "claude-5-sonnet": (2, 10, 0.20, 2.5),
    "claude-4.6-sonnet": (3, 15, 0.30, 3.75),
    "claude-4.5-sonnet": (3, 15, 0.30, 3.75),
    "claude-4-sonnet": (3, 15, 0.30, 3.75),
    "claude-5.5-haiku": (0.10, 0.50, 0.01, 0.125),
    "claude-4.5-haiku": (1, 5, 0.10, 1.25),
}
# Earlier than the 4.5 generation: no regional premium.
NO_REGIONAL_PREMIUM = {"claude-4.1-opus", "claude-4-opus", "claude-4-sonnet"}
REGISTRIES = {**ANTHROPIC_MODELS, **BEDROCK_MODELS}


def expected_prices() -> dict[str, tuple[float, ...]]:
    expected = {}
    for family, prices in LIST_PRICES.items():
        for suffix in ("", "-bedrock", "-bedrock-global"):
            model_id = family + suffix
            if model_id not in REGISTRIES:
                continue
            premium = suffix == "-bedrock" and family not in NO_REGIONAL_PREMIUM
            expected[model_id] = tuple(p * (1.1 if premium else 1) for p in prices)
    return expected


def test_claude_prices_match_published_rates() -> None:
    for model_id, expected in expected_prices().items():
        model = APIModel.from_registry(model_id)
        actual = (
            model.input_cost,
            model.output_cost,
            model.cached_input_cost,
            model.cache_write_cost,
        )
        assert all(
            a is not None and math.isclose(a, e) for a, e in zip(actual, expected)
        ), f"{model_id}: {actual} != {expected}"


def test_every_claude_model_has_a_published_price() -> None:
    # Claude 3 models are not on the published page; every other model must be.
    claude = {
        model_id
        for model_id in ANTHROPIC_MODELS
        if model_id.startswith("claude-") and not model_id.startswith("claude-3")
    } | {
        model_id
        for model_id, spec in BEDROCK_MODELS.items()
        if ".anthropic.claude" in spec["name"] and "claude-3-" not in model_id
    }
    missing = claude - set(expected_prices())
    assert not missing, f"no published price checked for {sorted(missing)}"


def test_cache_tokens_are_billed_not_free() -> None:
    # 1M cache reads + 1M 5-minute cache writes on Opus 4.6 (global):
    # $0.50 + $6.25. Missing cache prices used to price both at $0.
    response = APIResponse(
        id=0,
        model_internal="claude-4.6-opus-bedrock-global",
        prompt={},
        sampling_params=SamplingParams(),
        status_code=200,
        is_error=False,
        error_message=None,
        usage=Usage(cache_read_tokens=1_000_000, cache_write_tokens=1_000_000),
    )
    assert response.cost is not None and math.isclose(response.cost, 6.75)


if __name__ == "__main__":
    test_claude_prices_match_published_rates()
    test_every_claude_model_has_a_published_price()
    test_cache_tokens_are_billed_not_free()
    print("All Claude pricing tests passed.")
