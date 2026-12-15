"""Live check: a fixed system message cached for 1 hour is read by requests
whose second system message differs.

bop run lm-deluge -- .venv/bin/python tests/one_off/test_system_cache_live.py
"""

import asyncio
import uuid

from lm_deluge import Conversation, LLMClient

MODELS = ["claude-5.5-opus-bedrock-global", "claude-opus-5.5"]


async def ask(model: str, base: str, variable: str):
    client = LLMClient(
        model, max_new_tokens=200, reasoning_effort="low", progress="manual"
    )
    conversation = (
        Conversation().system(base, cache="1h").system(variable).user("Reply with OK.")
    )
    _, response = await client.run_agent_loop(
        conversation, max_rounds=1, cache="last_2_user_messages"
    )
    return response.usage


async def main():
    for model in MODELS:
        # A fresh prefix per run, long enough to cache on every Claude model.
        base = f"[{uuid.uuid4().hex}]\n" + "\n".join(
            f"Guideline {i}: cite the controlling statute and the date it took effect."
            for i in range(700)
        )
        first = await ask(
            model, base, "The user practices in Ohio. Current date: December 15, 2026."
        )
        second = await ask(
            model, base, "The user practices in Texas. Current date: December 16, 2026."
        )
        print(model, "first:", first.to_dict(), flush=True)
        print(model, "second:", second.to_dict(), flush=True)
        # The first request writes the fixed block for an hour; the second,
        # with a different second system message, reads it.
        assert first.cache_write_1h_tokens > 4000, first
        assert second.cache_read_tokens == first.cache_write_1h_tokens, second
        print(f"PASS {model}")


if __name__ == "__main__":
    asyncio.run(main())
