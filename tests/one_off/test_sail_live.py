"""Live Sail tests. Needs SAIL_API_KEY.

Flex can queue for up to an hour, so it only runs with SAIL_TEST_FLEX=1.
"""

import asyncio
import os

from lm_deluge import Conversation, LLMClient, Tool
from lm_deluge.models import APIModel

MODEL = os.getenv("SAIL_TEST_MODEL", "glm-5.3-flash-sail")


def _check(resp, tier: str) -> None:
    assert not resp.is_error, resp.error_message
    assert resp.completion, resp.raw_response
    served = (resp.raw_response or {}).get("service_tier")
    assert served == tier, f"asked for {tier}, served {served}"
    costs = APIModel.from_registry(MODEL).service_tier_costs[tier]
    u = resp.usage
    expected = (
        (u.input_tokens - u.cache_read_tokens) * costs["input_cost"]
        + u.cache_read_tokens * costs["cached_input_cost"]
        + u.output_tokens * costs["output_cost"]
    ) / 1e6
    assert resp.cost is not None and abs(resp.cost - expected) < 1e-12, (
        resp.cost,
        expected,
    )
    print(f"  ok [{tier}] {resp.completion.strip()[:60]!r} usage={u} cost={resp.cost}")


async def _one(client: LLMClient, tier: str | None, prompt: str):
    [resp] = await client.process_prompts_async(
        [Conversation().user(prompt)], service_tier=tier, show_progress=False
    )
    return resp


async def main() -> None:
    assert os.getenv("SAIL_API_KEY"), "SAIL_API_KEY not set"
    prompt = "Reply with just the word 'pong'."

    chat = LLMClient(MODEL, max_new_tokens=256, request_timeout=600)
    print("chat, default tier (asap)")
    _check(await _one(chat, None, prompt), "asap")
    print("chat, balanced")
    _check(await _one(chat, "balanced", prompt), "balanced")

    responses = LLMClient(
        MODEL, max_new_tokens=256, request_timeout=600, use_responses_api=True
    )
    print("responses, asap foreground")
    _check(await _one(responses, "asap", prompt), "asap")

    background = LLMClient(
        MODEL,
        max_new_tokens=256,
        request_timeout=900,
        use_responses_api=True,
        background=True,
    )
    print("responses, balanced background")
    _check(await _one(background, "balanced", prompt), "balanced")

    print("chat, tool call on asap")

    async def get_weather(city: str) -> str:
        return f"It is sunny in {city}."

    _conv, resp = await chat.run_agent_loop(
        Conversation().user("Use the tool to get the weather in Paris, then answer."),
        tools=[Tool.from_function(get_weather)],
        max_rounds=4,
    )
    assert not resp.is_error, resp.error_message
    assert "sunny" in (resp.completion or "").lower(), resp.completion
    print(f"  ok {resp.completion.strip()[:80]!r}")

    if os.getenv("SAIL_TEST_FLEX"):
        flex = LLMClient(
            MODEL,
            max_new_tokens=256,
            request_timeout=3600,
            use_responses_api=True,
            background=True,
        )
        print("responses, flex background (may queue up to 1h)")
        _check(await _one(flex, "flex", prompt), "flex")

    print("All Sail live tests passed.")


if __name__ == "__main__":
    asyncio.run(main())
