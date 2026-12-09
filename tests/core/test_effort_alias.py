"""Effort aliases share one reasoning control; verbosity stays independent."""

import asyncio
import os
import warnings
from functools import partial

from lm_deluge import Conversation, LLMClient
from lm_deluge.api_requests.anthropic import _build_anthropic_request
from lm_deluge.api_requests.context import RequestContext
from lm_deluge.api_requests.gemini import _build_gemini_request
from lm_deluge.api_requests.openai import (
    _build_oa_chat_request,
    _build_oa_responses_request,
)
from lm_deluge.client import _LLMClient
from lm_deluge.config import SamplingParams
from lm_deluge.models import APIModel
from lm_deluge.server.adapters import anthropic_request_to_sampling_params
from lm_deluge.server.models_anthropic import AnthropicMessagesRequest
from lm_deluge.server.models_openai import OpenAIChatCompletionsRequest


def _context(model, **params):
    return RequestContext(
        task_id=0,
        model_name=model,
        prompt=Conversation().user("Hello"),
        sampling_params=SamplingParams(**params),
    )


def _reject(factory, **params):
    try:
        factory(**params)
    except ValueError as exc:
        return str(exc)
    raise AssertionError(f"Expected invalid parameters: {params}")


def test_aliases():
    factories = (SamplingParams, LLMClient, partial(_LLMClient, model_names="gpt-5"))
    for factory in factories:
        for value in (
            None,
            "default",
            "none",
            "minimal",
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        ):
            result = factory(effort=value)
            assert result.reasoning_effort == ("default" if value is None else value)
            assert "effort" not in result.model_dump()
            assert "global_effort" not in result.model_dump()
            if hasattr(result, "sampling_params"):
                assert (
                    result.sampling_params[0].reasoning_effort
                    == result.reasoning_effort
                )
        for params in (
            {"effort": "low", "reasoning_effort": "low"},
            {"effort": "low", "reasoning_effort": None},
            {"effort": "default", "reasoning_effort": "low"},
        ):
            assert factory(**params).reasoning_effort == "low"
        message = _reject(factory, effort="low", reasoning_effort="high")
        assert "effort and reasoning_effort" in message and "differ" in message
    assert SamplingParams(effort=0.5).reasoning_effort == 0.5
    assert LLMClient("inkling-2-mini", effort=0.5).reasoning_effort == 0.5
    assert LLMClient("gpt-5-high", effort="low").reasoning_effort == "low"
    assert LLMClient("gpt-5-high", effort=None).reasoning_effort == "high"


def test_deprecated_global_effort():
    for factory in (
        SamplingParams,
        LLMClient,
        partial(_LLMClient, model_names="gpt-5"),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = factory(global_effort="low", effort="low", reasoning_effort="low")
            assert result.reasoning_effort == "low"
            assert result.verbosity is None
            assert len(caught) == 1
            assert caught[0].category is DeprecationWarning
            assert (
                str(caught[0].message)
                == "global_effort is deprecated; use reasoning_effort (or effort)"
            )
            for params in ({"effort": "high"}, {"reasoning_effort": "high"}):
                message = _reject(factory, global_effort="low", **params)
                assert "global_effort" in message and "differ" in message


def test_verbosity_validation():
    for factory in (
        SamplingParams,
        LLMClient,
        partial(_LLMClient, model_names="gpt-5"),
        partial(OpenAIChatCompletionsRequest, model="gpt-5", messages=[]),
    ):
        for value in ("none", "minimal", "xhigh", "max", 0.5):
            _reject(factory, verbosity=value)
        for value in (None, "low", "medium", "high"):
            assert factory(verbosity=value).verbosity == value


def test_verbosity_requests():
    model = APIModel.from_registry("gpt-5")
    context = _context(model.id, verbosity="low", effort="high")
    body = asyncio.run(_build_oa_chat_request(model, context))
    assert body["verbosity"] == "low"
    assert body["reasoning_effort"] == "high"
    body = asyncio.run(_build_oa_responses_request(model, context))
    assert body["text"]["verbosity"] == "low"
    assert body["reasoning"]["effort"] == "high"
    for name in ("claude-4.6-opus", "gemini-3.5-flash"):
        os.environ.pop("WARN_VERBOSITY_UNSUPPORTED", None)
        model = APIModel.from_registry(name)
        context = _context(name, verbosity="high")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.make_request(context)
            model.make_request(context)
        assert len(caught) == 1
        assert "verbosity is only supported on OpenAI models" in str(caught[0].message)
        assert os.environ["WARN_VERBOSITY_UNSUPPORTED"] == "1"
        assert context.sampling_params.reasoning_effort == "default"
        if name.startswith("claude"):
            body, _ = _build_anthropic_request(model, context)
            assert "output_config" not in body
        else:
            body = asyncio.run(
                _build_gemini_request(
                    model, context.prompt, context.tools, context.sampling_params
                )
            )
        assert "verbosity" not in str(body)


def test_anthropic_effort():
    for name in ("claude-4.5-opus", "claude-4.6-opus"):
        model = APIModel.from_registry(name)
        body, _ = _build_anthropic_request(model, _context(name, effort="none"))
        assert "output_config" not in body
        assert body["thinking"] == {"type": "disabled"}
        for budget in (0, 4096):
            body, _ = _build_anthropic_request(
                model, _context(name, thinking_budget=budget)
            )
            # An explicit budget must not invent an unrelated high effort.
            assert "output_config" not in body
    name = "claude-4.5-opus"
    body, _ = _build_anthropic_request(
        APIModel.from_registry(name), _context(name, effort="low")
    )
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert body["output_config"]["effort"] == "low"


def test_proxy_adaptive_default():
    # Adaptive with no effort keeps thinking on for models that don't think by
    # default (Claude 4.6-4.8), and stays at the provider default otherwise.
    for model_id, expected in (
        ("claude-4.6-opus", "high"),
        ("claude-4.7-opus", "high"),
        ("claude-5-opus", "default"),
        ("claude-fable-5", "default"),
    ):
        model = APIModel.from_registry(model_id)
        req = AnthropicMessagesRequest(
            model=model.name, max_tokens=64, messages=[], thinking={"type": "adaptive"}
        )
        params = anthropic_request_to_sampling_params(req, model)
        assert params.reasoning_effort == expected, (model_id, params)
        context = RequestContext(
            task_id=0,
            model_name=model_id,
            prompt=Conversation().user("hi"),
            sampling_params=params,
        )
        body, _ = _build_anthropic_request(model, context)
        assert body["thinking"]["type"] == "adaptive", (model_id, body)

    for thinking in ({"type": "adaptive"}, {"type": "disabled"}):
        req = AnthropicMessagesRequest(
            model="claude-opus-4-6", max_tokens=64, messages=[], thinking=thinking
        )
        params = anthropic_request_to_sampling_params(req)
        expected = "high" if thinking["type"] == "adaptive" else "default"
        assert params.reasoning_effort == expected
        req.output_config = {"effort": "low"}
        params = anthropic_request_to_sampling_params(req)
        assert params.reasoning_effort == "low"
        assert params.thinking_budget == (0 if thinking["type"] == "disabled" else None)


if __name__ == "__main__":
    test_aliases()
    test_deprecated_global_effort()
    test_verbosity_validation()
    test_verbosity_requests()
    test_anthropic_effort()
    test_proxy_adaptive_default()
    print("All effort alias tests passed!")
