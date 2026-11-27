"""Reasoning capabilities, shared fallbacks, and registration compatibility."""

import os
import unittest
import warnings
from unittest.mock import patch

from lm_deluge import Conversation
from lm_deluge.api_requests.anthropic import _build_anthropic_request
from lm_deluge.api_requests.bedrock import _build_anthropic_bedrock_request
from lm_deluge.api_requests.context import RequestContext
from lm_deluge.api_requests.gemini import _build_gemini_request
from lm_deluge.api_requests.openai import (
    _build_oa_chat_request,
    _build_oa_responses_request,
)
from lm_deluge.config import SamplingParams
from lm_deluge.models import (
    APIModel,
    find_models,
    normalize_reasoning_effort,
    register_model,
    registry,
)


class ReasoningEffortsTests(unittest.TestCase):
    def test_registered_model_fallbacks(self):
        cases = [
            ("gpt-5", "none", "minimal"),
            ("gpt-6-sol", "minimal", "none"),
            ("gpt-5.2", "minimal", "none"),
            ("gpt-6-sol", "max", "max"),
            ("claude-4.6-opus", "xhigh", "high"),
            ("claude-4.7-opus", "max", "max"),
            ("claude-4.5-sonnet", "minimal", "none"),
            ("claude-fable-5", "none", "low"),
            ("claude-fable-5", "minimal", "low"),
            ("gemini-3.5-flash", "none", "minimal"),
            ("gemini-4-hydrogen", "minimal", "low"),
            ("glm-5.3-openrouter", "xhigh", "high"),
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, requested, expected in cases:
                with self.subTest(model=name, requested=requested):
                    model = APIModel.from_registry(name)
                    self.assertEqual(
                        normalize_reasoning_effort(model, requested), expected
                    )
                    self.assertIn(expected, model.reasoning_efforts)

    def test_sparse_support_fallback_order(self):
        # Sparse configurations exercise substitutions beyond the common low/high
        # clamps. Every requested level reaches the first available substitute.
        model = APIModel(
            "sparse",
            "sparse",
            "",
            "",
            "openai",
            reasoning_efforts=("none", "medium", "max"),
        )
        expected = {
            "none": "none",
            "minimal": "none",
            "low": "medium",
            "medium": "medium",
            "high": "medium",
            "xhigh": "max",
            "max": "max",
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for requested, replacement in expected.items():
                self.assertEqual(
                    normalize_reasoning_effort(model, requested), replacement
                )
            for only_level in (
                "none",
                "minimal",
                "low",
                "medium",
                "high",
                "xhigh",
                "max",
            ):
                model.reasoning_efforts = (only_level,)
                for requested in expected:
                    self.assertEqual(
                        normalize_reasoning_effort(model, requested), only_level
                    )

    def test_numeric_gating(self):
        numeric = APIModel.from_registry("inkling-2-mini")
        self.assertEqual(normalize_reasoning_effort(numeric, 0.5), 0.5)
        for name in ("gpt-5", "gpt-4.1-mini", "claude-4.6-opus"):
            with (
                self.subTest(model=name),
                self.assertRaisesRegex(
                    ValueError, "does not support numeric reasoning_effort"
                ),
            ):
                normalize_reasoning_effort(APIModel.from_registry(name), 0.5)

    def test_property_and_tuple_normalization(self):
        model = register_model(
            "test-reasoning-tuple", "test", "", "", reasoning_efforts=["low", "high"]
        )
        try:
            self.assertEqual(model.reasoning_efforts, ("low", "high"))
            self.assertTrue(model.reasoning_model)
            self.assertIn(model, find_models(reasoning_model=True))
            with self.assertRaises(AttributeError):
                model.reasoning_model = False  # type: ignore[misc]
            model.reasoning_efforts = ()
            self.assertFalse(model.reasoning_model)
            self.assertIn(model, find_models(reasoning_model=False))
        finally:
            registry.pop(model.id)

    def test_legacy_registration(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = register_model(
                "test-legacy-reasoning",
                "test",
                "",
                "",
                reasoning_model=True,
                supports_reasoning_none=True,
                supports_minimal_reasoning=True,
                supports_xhigh=True,
                supports_max_reasoning=True,
                supports_float_reasoning_effort=True,
            )
        try:
            self.assertEqual(
                model.reasoning_efforts,
                ("none", "minimal", "low", "medium", "high", "xhigh", "max", "numeric"),
            )
            self.assertEqual(len(caught), 1)
            self.assertIs(caught[0].category, DeprecationWarning)
        finally:
            registry.pop(model.id)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = register_model(
                "test-legacy-false", "test", "", "", reasoning_model=False
            )
        try:
            self.assertFalse(model.reasoning_model)
            self.assertEqual(len(caught), 1)
        finally:
            registry.pop(model.id)

    def test_legacy_registry_dictionary(self):
        config = {
            "id": "test-legacy-dict",
            "name": "test",
            "api_base": "",
            "api_key_env_var": "",
            "api_spec": "openai",
            "reasoning_model": True,
            "supports_xhigh": True,
        }
        registry[config["id"]] = config  # type: ignore[assignment]
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = APIModel.from_registry(config["id"])
            self.assertEqual(
                model.reasoning_efforts, ("low", "medium", "high", "xhigh")
            )
            self.assertEqual(len(caught), 1)
            self.assertIs(caught[0].category, DeprecationWarning)
            self.assertIn(
                "reasoning_model", config
            )  # Translation does not mutate input.
        finally:
            registry.pop(config["id"])

    def test_warning_once_per_model_and_conversion(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            for _ in range(2):
                normalize_reasoning_effort(
                    APIModel.from_registry("gpt-6-sol"), "minimal"
                )
            normalize_reasoning_effort(APIModel.from_registry("gpt-6-luna"), "minimal")
            normalize_reasoning_effort(APIModel.from_registry("gpt-6-sol"), "none")
        self.assertEqual(len(caught), 2)  # none is supported and needs no warning.

    def test_model_defaults(self):
        for name, expected in (
            ("gemini-4-hydrogen", "default"),
            ("gemini-4-argon", "default"),
            ("mercury-2", "default"),
        ):
            self.assertEqual(
                normalize_reasoning_effort(APIModel.from_registry(name), None), expected
            )


class ProviderReasoningEffortsTests(unittest.IsolatedAsyncioTestCase):
    async def test_anthropic_and_bedrock_share_policy_without_mutating_input(self):
        for name in ("claude-4.5-sonnet", "claude-4.6-opus", "claude-fable-5"):
            model = APIModel.from_registry(name)
            context = RequestContext(
                0,
                name,
                Conversation().user("Hello"),
                SamplingParams(reasoning_effort="none"),
            )
            with (
                warnings.catch_warnings(),
                patch.dict(os.environ, {"AWS_BEARER_TOKEN_BEDROCK": "dummy"}),
            ):
                warnings.simplefilter("ignore")
                direct, _ = _build_anthropic_request(model, context)
                bedrock = APIModel.from_registry(name + "-bedrock")
                body, *_ = await _build_anthropic_bedrock_request(
                    bedrock, context.copy(model_name=bedrock.id)
                )
            # Models that can turn thinking off honor none; always-on Fable
            # clamps to its lowest level.
            self.assertEqual(
                direct["thinking"]["type"],
                "adaptive" if name == "claude-fable-5" else "disabled",
            )
            self.assertEqual(body["thinking"], direct["thinking"])
            self.assertEqual(context.sampling_params.reasoning_effort, "none")
            if name == "claude-fable-5":
                self.assertEqual(direct["output_config"]["effort"], "low")

    async def test_openai_chat_and_responses_share_policy(self):
        model = APIModel.from_registry("gpt-6-sol")
        context = RequestContext(
            0,
            model.id,
            Conversation().user("Hello"),
            SamplingParams(reasoning_effort="minimal"),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            chat = await _build_oa_chat_request(model, context)
            responses = await _build_oa_responses_request(
                model, context.copy(use_responses_api=True)
            )
        # gpt-6-sol has no minimal tier; minimal prefers none over low.
        self.assertEqual(chat["reasoning_effort"], "none")
        self.assertEqual(responses["reasoning"]["effort"], "none")
        self.assertEqual(context.sampling_params.reasoning_effort, "minimal")

    async def test_gemini_supported_levels_map_to_wire_and_budgets(self):
        for name in ("gemini-3.5-flash", "gemini-2.5-flash"):
            model = APIModel.from_registry(name)
            sampling = SamplingParams(reasoning_effort="none")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                body = await _build_gemini_request(
                    model, Conversation().user("Hello"), None, sampling
                )
            thinking = body["generationConfig"]["thinkingConfig"]
            if name == "gemini-3.5-flash":
                self.assertEqual(thinking, {"thinkingLevel": "minimal"})
            else:
                self.assertEqual(
                    thinking, {"thinkingBudget": 0, "includeThoughts": False}
                )
            self.assertEqual(sampling.reasoning_effort, "none")

    async def test_deepseek_thinking_toggle_and_effort(self):
        # DeepSeek turns thinking off with a toggle and clamps medium/xhigh to
        # high; the Anthropic-format endpoint takes effort via output_config.
        def context(name, effort):
            return RequestContext(
                0,
                name,
                Conversation().user("Hello"),
                SamplingParams(reasoning_effort=effort),
            )

        chat_model = APIModel.from_registry("deepseek-v4-flash")
        anthropic_model = APIModel.from_registry("deepseek-v4-flash-anthropic-compat")
        with (
            warnings.catch_warnings(),
            patch.dict(os.environ, {"DEEPSEEK_API_KEY": "dummy"}),
        ):
            warnings.simplefilter("ignore")
            cases = {
                "default": ({}, {}),
                "none": (
                    {"thinking": {"type": "disabled"}},
                    {"thinking": {"type": "disabled"}},
                ),
                "medium": (
                    {"reasoning_effort": "high"},
                    {"output_config": {"effort": "high"}},
                ),
                "max": (
                    {"reasoning_effort": "max"},
                    {"output_config": {"effort": "max"}},
                ),
            }
            for effort, (chat_expected, anthropic_expected) in cases.items():
                with self.subTest(effort=effort):
                    chat = await _build_oa_chat_request(
                        chat_model, context(chat_model.id, effort)
                    )
                    for key in ("thinking", "reasoning_effort"):
                        self.assertEqual(chat.get(key), chat_expected.get(key))
                    body, _ = _build_anthropic_request(
                        anthropic_model, context(anthropic_model.id, effort)
                    )
                    for key in ("thinking", "output_config"):
                        self.assertEqual(body.get(key), anthropic_expected.get(key))


if __name__ == "__main__":
    unittest.main()
