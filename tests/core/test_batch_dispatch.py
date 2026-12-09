"""Batch jobs dispatch by provider, so OpenAI-format providers never upload
their prompts to OpenAI's Batch API. No network: submitters are stubbed."""

import asyncio

import lm_deluge.client as client_module
from lm_deluge import LLMClient

calls: list[tuple[str, str]] = []


def _stub(name: str):
    async def submit(model, *args, **kwargs):
        calls.append((name, model))
        return [f"{name}-batch"]

    return submit


client_module.submit_batches_oa = _stub("openai")
client_module.submit_batches_anthropic = _stub("anthropic")
client_module.submit_batches_gemini = _stub("gemini")


async def _submit(model: str):
    return await LLMClient(model).submit_batch_job(["hi"])


async def test_first_party_providers_dispatch() -> None:
    assert await _submit("gpt-4.1-mini") == ["openai-batch"]
    assert await _submit("claude-4.5-haiku") == ["anthropic-batch"]
    assert await _submit("gemini-2.5-flash") == ["gemini-batch"]


async def test_compatible_providers_rejected() -> None:
    # OpenAI-format (Sail, Together, Azure) and Anthropic-format (Kimi) models
    # from other providers must be rejected before any submitter runs.
    for model in [
        "glm-5.3-sail",
        "qwen-3-235b-together",
        "kimi-k3.1-pro-azure",
        "kimi-k2.6",
    ]:
        before = len(calls)
        try:
            await _submit(model)
        except ValueError as e:
            assert "not supported" in str(e), str(e)
        else:
            raise AssertionError(f"{model} batch was not rejected")
        assert len(calls) == before, f"{model} reached a submitter"


async def main() -> None:
    await test_first_party_providers_dispatch()
    await test_compatible_providers_rejected()
    print("All batch dispatch tests passed.")


if __name__ == "__main__":
    asyncio.run(main())
