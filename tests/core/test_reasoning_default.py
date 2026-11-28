"""Default reasoning leaves provider effort and thinking budgets unspecified."""

import os
import unittest
from unittest.mock import patch

from lm_deluge import Conversation, LLMClient, Tool
from lm_deluge.api_requests.context import RequestContext
from lm_deluge.config import SamplingParams
from lm_deluge.models import APIModel, register_model, registry
from lm_deluge.prompt import Image
from lm_deluge.reasoning import normalize_reasoning_effort
from lm_deluge.server.adapters import openai_request_to_sampling_params
from lm_deluge.server.models_openai import OpenAIChatCompletionsRequest


class ReasoningDefaultTests(unittest.TestCase):
    def test_default_and_legacy_none(self):
        self.assertEqual(SamplingParams().reasoning_effort, "default")
        self.assertEqual(
            SamplingParams(reasoning_effort=None).reasoning_effort, "default"
        )
        for effort in (None, "default"):
            client = LLMClient(model_names="gpt-6-sol", reasoning_effort=effort)
            self.assertEqual(client.reasoning_effort, "default")
            self.assertEqual(client.sampling_params[0].reasoning_effort, "default")
        request = OpenAIChatCompletionsRequest(
            model="gpt-6-sol", messages=[], reasoning_effort=None
        )
        self.assertEqual(request.reasoning_effort, "default")
        self.assertEqual(
            openai_request_to_sampling_params(request).reasoning_effort, "default"
        )

    def test_default_never_clamps(self):
        for model in registry.values():
            self.assertEqual(normalize_reasoning_effort(model, "default"), "default")
            self.assertNotIn("default", model.reasoning_efforts)

    def test_suffix_and_per_model_defaults(self):
        client = LLMClient(model_names="gpt-6-sol-high", reasoning_effort=None)
        self.assertEqual(client.sampling_params[0].reasoning_effort, "high")
        client.with_models(["gpt-6-sol-high", "gpt-6-luna"])
        # An already explicit client effort continues to apply to every model.
        self.assertEqual(
            [sp.reasoning_effort for sp in client.sampling_params], ["high", "high"]
        )
        client = LLMClient(model_names="gpt-6-sol")
        client.with_models(["gpt-6-sol-high", "gpt-6-luna"])
        self.assertEqual(
            [sp.reasoning_effort for sp in client.sampling_params], ["high", "default"]
        )

    def test_chat_tools_still_require_explicit_none(self):
        context = RequestContext(
            0,
            "gpt-6-sol",
            Conversation().user("Hello"),
            SamplingParams(),
            tools=[
                Tool(name="test", description="Test", parameters={}, run=lambda: "ok")
            ],
        )
        with self.assertRaisesRegex(ValueError, "explicitly set"):
            context.validate_request_config()


class DefaultRequestTests(unittest.IsolatedAsyncioTestCase):
    async def body(self, name, responses=False, prompt=None, **sampling):
        model = APIModel.from_registry(name)
        env = {key: "dummy" for key in model.api_key_env_vars}
        env.update(
            AWS_BEARER_TOKEN_BEDROCK="dummy",
            AWS_REGION="us-east-1",
            CLOUDFLARE_ACCOUNT_ID="dummy",
        )
        with patch.dict(os.environ, env):
            context = RequestContext(
                0,
                name,
                (prompt or Conversation().user("Hello")),
                SamplingParams(**sampling),
                use_responses_api=responses,
            )
            request = model.make_request(context)
            await request.build_request()
            return request.request_json

    async def test_openai(self):
        for name in ("gpt-6-sol", "mercury-2", "inkling-2-mini"):
            body = await self.body(name)
            self.assertNotIn("reasoning_effort", body)
            if name == "gpt-6-sol":
                self.assertNotIn("temperature", body)
                self.assertNotIn("top_p", body)
        body = await self.body("gpt-6-sol", responses=True)
        self.assertEqual(body["reasoning"], {"summary": "auto"})
        self.assertNotIn("temperature", body)
        self.assertNotIn("top_p", body)

    async def test_anthropic_off_by_default(self):
        for name in (
            "claude-4.5-sonnet",
            "claude-4.6-opus",
            "claude-4.7-opus",
            "claude-4.6-opus-bedrock",
        ):
            with self.subTest(model=name):
                body = await self.body(name)
                self.assertNotIn("thinking", body)
                self.assertNotIn("output_config", body)

    async def test_anthropic_on_by_default(self):
        for name in (
            "claude-5.5-sonnet",
            "claude-fable-5",
            "claude-5.5-opus",
            "claude-5.5-haiku",
            "claude-5-opus",
            "claude-5-sonnet",
            "claude-fable-5.1-bedrock",
        ):
            with self.subTest(model=name):
                body = await self.body(name)
                self.assertNotIn("output_config", body)
                self.assertEqual(body["thinking"]["type"], "adaptive")
                self.assertNotIn("budget_tokens", body["thinking"])

    async def test_gemini(self):
        # Gemini 2.5 needs includeThoughts to return thoughts; Gemini 3+ gets
        # no thinkingConfig at all.
        body = await self.body("gemini-2.5-flash")
        self.assertEqual(
            body["generationConfig"]["thinkingConfig"], {"includeThoughts": True}
        )
        body = await self.body("gemini-4-hydrogen")
        self.assertNotIn("thinkingConfig", body["generationConfig"])

    async def test_cloudflare(self):
        body = await self.body("glm-5.3-cf")
        self.assertNotIn("reasoning_effort", body)

    async def test_moondream_default_omits_reasoning(self):
        prompt = Conversation().user("Describe this", image=Image("tests/image.jpg"))
        for name in ("moondream-cloud", "moondream3.1-9b-a2b-cf"):
            body = await self.body(name, prompt=prompt)
            self.assertNotIn("reasoning", body)

    async def test_default_keeps_sampling_outside_openai(self):
        # Only OpenAI models restrict sampling params when reasoning by default.
        for name in ("inkling-2-mini", "glm-5.3-cf", "grok-4.7"):
            with self.subTest(model=name):
                body = await self.body(name, temperature=0.3, top_p=0.8)
                self.assertEqual((body["temperature"], body["top_p"]), (0.3, 0.8))
        body = await self.body("gpt-6-sol", temperature=0.3, top_p=0.8)
        self.assertNotIn("temperature", body)
        body = await self.body("o3", temperature=0.3, top_p=0.8)
        # o3 has xhigh, so its sampling params are dropped like other GPT-5.2+.
        self.assertNotIn("temperature", body)

    async def test_deepseek_none_keeps_sampling(self):
        body = await self.body(
            "deepseek-v4-flash", reasoning_effort="none", temperature=0.3, top_p=0.8
        )
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertEqual((body["temperature"], body["top_p"]), (0.3, 0.8))

    async def test_deepseek_anthropic_zero_budget_disables_thinking(self):
        body = await self.body("deepseek-v4-flash-anthropic-compat", thinking_budget=0)
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertNotIn("output_config", body)

    async def test_large_budget_maps_to_top_level(self):
        # Budgets past the high range pick xhigh when available, else max.
        for name, expected in (
            ("claude-5-sonnet", "max"),
            ("claude-4.7-opus", "xhigh"),
        ):
            with self.subTest(model=name):
                body = await self.body(name, thinking_budget=40_000)
                self.assertEqual(body["output_config"]["effort"], expected)

    async def test_claude_5_default_display_is_summarized(self):
        # Claude 5+ default display is "omitted", which hides thinking text.
        for name in ("claude-5-sonnet", "claude-5.5-sonnet", "claude-5.5-haiku"):
            with self.subTest(model=name):
                body = await self.body(name)
                self.assertEqual(body["thinking"]["display"], "summarized")

    def test_raw_none_override_cannot_enable_astra_chat_tools(self):
        context = RequestContext(
            0,
            "gpt-6-astra",
            Conversation().user("Hello"),
            SamplingParams(),
            tools=[
                Tool(name="test", description="Test", parameters={}, run=lambda: "ok")
            ],
            extra_body={"reasoning_effort": "none"},
        )
        with self.assertRaisesRegex(ValueError, "cannot disable reasoning"):
            context.validate_request_config()


class LegacyRegistrationTests(unittest.TestCase):
    def test_omit_default_reasoning_effort_is_accepted(self):
        with self.assertWarns(DeprecationWarning):
            model = register_model(
                id="legacy-omit-default-effort",
                name="legacy",
                api_base="https://example.invalid/v1",
                api_key_env_var="LEGACY_KEY",
                reasoning_model=True,
                omit_default_reasoning_effort=True,
            )
        self.assertEqual(model.reasoning_efforts, ("low", "medium", "high"))


if __name__ == "__main__":
    unittest.main()
