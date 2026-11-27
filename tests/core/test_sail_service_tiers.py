"""Offline tests for Sail models and per-request service tiers."""

import asyncio

from lm_deluge import Conversation
from lm_deluge.api_requests.context import RequestContext
from lm_deluge.api_requests.openai import (
    _build_oa_chat_request,
    _build_oa_responses_request,
)
from lm_deluge.api_requests.response import APIResponse
from lm_deluge.config import SamplingParams
from lm_deluge.models import APIModel
from lm_deluge.usage import Usage


def _context(model_name: str, **kwargs) -> RequestContext:
    return RequestContext(
        task_id=1,
        model_name=model_name,
        prompt=Conversation().user("hi"),
        sampling_params=SamplingParams(max_new_tokens=16),
        **kwargs,
    )


def _raises(fn, match: str) -> None:
    try:
        fn()
    except ValueError as e:
        assert match in str(e), str(e)
    else:
        raise AssertionError("expected ValueError")


def test_sail_models_registered() -> None:
    model = APIModel.from_registry("glm-5.3-sail")
    assert model.provider == "sail"
    assert model.name == "zai-org/GLM-5.3"
    assert model.api_base == "https://api.sailresearch.com/v1"
    assert model.api_key_env_var == "SAIL_API_KEY"
    assert model.supports_responses
    assert model.service_tiers == ("asap", "balanced", "flex")
    # Base costs are the ASAP (default) prices.
    assert (model.input_cost, model.output_cost) == (0.98, 3.08)
    assert model.service_tier_costs["flex"]["output_cost"] == 1.80
    assert "none" not in model.reasoning_efforts

    qwen = APIModel.from_registry("qwen3.6-35b-a3b-sail")
    assert qwen.service_tiers == ("flex",)


def test_chat_sends_requested_tier() -> None:
    model = APIModel.from_registry("glm-5.3-sail")
    body = asyncio.run(
        _build_oa_chat_request(model, _context(model.id, service_tier="balanced"))
    )
    assert body["service_tier"] == "balanced"
    assert body["model"] == "zai-org/GLM-5.3"

    body = asyncio.run(_build_oa_chat_request(model, _context(model.id)))
    assert "service_tier" not in body


def test_responses_background_flex() -> None:
    model = APIModel.from_registry("glm-5.3-sail")
    ctx = _context(
        model.id, service_tier="flex", use_responses_api=True, background=True
    )
    body = asyncio.run(_build_oa_responses_request(model, ctx))
    assert body["service_tier"] == "flex"
    assert body["background"] is True


def test_sail_tier_validation() -> None:
    # Unsupported tier for the model.
    _raises(
        lambda: _context(
            "glm-5.3-sail", service_tier="priority"
        ).validate_request_config(),
        "Supported tiers: asap, balanced, flex",
    )
    # Flex needs background Responses.
    _raises(
        lambda: _context("glm-5.3-sail", service_tier="flex").validate_request_config(),
        "requires use_responses_api=True and background=True",
    )
    # Flex-only models default to flex, so they need background too.
    _raises(
        lambda: _context("qwen3.6-35b-a3b-sail").validate_request_config(),
        "requires use_responses_api=True and background=True",
    )
    _raises(
        lambda: _context(
            "qwen3.6-35b-a3b-sail", service_tier="balanced"
        ).validate_request_config(),
        "Supported tiers: flex",
    )
    # Explicit asap can't run in the background.
    _raises(
        lambda: _context(
            "glm-5.3-sail", service_tier="asap", use_responses_api=True, background=True
        ).validate_request_config(),
        "asap tier does not support background",
    )
    # Background with no tier is fine: Sail picks balanced/flex itself.
    _context(
        "glm-5.3-sail", use_responses_api=True, background=True
    ).validate_request_config()
    _context(
        "qwen3.6-35b-a3b-sail", use_responses_api=True, background=True
    ).validate_request_config()


def test_openai_tiers_unchanged() -> None:
    model = APIModel.from_registry("gpt-4.1-mini")
    assert model.service_tiers == ()
    body = asyncio.run(
        _build_oa_chat_request(model, _context(model.id, service_tier="priority"))
    )
    assert body["service_tier"] == "priority"


def _response(raw: dict | None) -> APIResponse:
    return APIResponse(
        id=1,
        model_internal="glm-5.3-sail",
        prompt=Conversation().user("hi"),
        sampling_params=SamplingParams(),
        status_code=200,
        is_error=False,
        error_message=None,
        usage=Usage(input_tokens=1_000_000, output_tokens=1_000_000),
        raw_response=raw,
    )


def test_cost_uses_served_tier() -> None:
    assert abs(_response({"service_tier": "asap"}).cost - (0.98 + 3.08)) < 1e-9
    assert abs(_response({"service_tier": "balanced"}).cost - (0.50 + 2.50)) < 1e-9
    assert abs(_response({"service_tier": "flex"}).cost - (0.40 + 1.80)) < 1e-9
    # No served tier reported: fall back to base (ASAP) prices.
    assert abs(_response(None).cost - (0.98 + 3.08)) < 1e-9


if __name__ == "__main__":
    test_sail_models_registered()
    test_chat_sends_requested_tier()
    test_responses_background_flex()
    test_sail_tier_validation()
    test_openai_tiers_unchanged()
    test_cost_uses_served_tier()
    print("All Sail service tier tests passed.")
