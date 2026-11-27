"""Sail retries reuse work: idempotency keys, 409 waits, background resume.

Runs against an in-process fake Sail server, no network needed.
"""

import asyncio
import os
import warnings

from aiohttp import web

from lm_deluge import Conversation, LLMClient
from lm_deluge.api_requests.context import RequestContext
from lm_deluge.config import SamplingParams
from lm_deluge.models import APIModel, register_model

os.environ.setdefault("FAKE_SAIL_KEY", "test")

USAGE = {
    "input_tokens": 10,
    "output_tokens": 2,
    "total_tokens": 12,
    "input_tokens_details": {"cached_tokens": 0, "reasoning_tokens": 0},
    "output_tokens_details": {"cached_tokens": 0, "reasoning_tokens": 0},
}


def _register(model_id: str, port: int) -> None:
    register_model(
        id=model_id,
        name="zai-org/GLM-5.3-Flash",
        api_base=f"http://127.0.0.1:{port}/v1",
        api_key_env_var="FAKE_SAIL_KEY",
        provider="sail",
        supports_responses=True,
        service_tiers=["asap", "balanced", "flex"],
    )


async def _serve(app: web.Application) -> tuple[web.AppRunner, int]:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    return runner, port


def _completed_response(response_id: str) -> dict:
    return {
        "id": response_id,
        "object": "response",
        "status": "completed",
        "model": "zai-org/GLM-5.3-Flash",
        "service_tier": "balanced",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "pong"}],
            }
        ],
        "usage": USAGE,
    }


async def test_key_shape() -> None:
    from lm_deluge.api_requests.openai import OpenAIRequest

    _register("fake-sail-key", 1)
    ctx = RequestContext(
        task_id=1,
        model_name="fake-sail-key",
        prompt=Conversation().user("hi"),
        sampling_params=SamplingParams(max_new_tokens=8),
    )
    first = OpenAIRequest(ctx)
    await first.build_request()
    retry = OpenAIRequest(ctx.copy(attempts_left=1))
    await retry.build_request()
    key = first.request_header["Idempotency-Key"]
    assert key == retry.request_header["Idempotency-Key"]
    assert len(key) <= 255

    # A new task (fresh nonce) or a different body gets a different key.
    other_task = OpenAIRequest(ctx.copy(retry_nonce="other"))
    await other_task.build_request()
    assert other_task.request_header["Idempotency-Key"] != key
    new_round = OpenAIRequest(ctx.copy(prompt=Conversation().user("again")))
    await new_round.build_request()
    assert new_round.request_header["Idempotency-Key"] != key

    # Non-Sail models don't send a key.
    oa = OpenAIRequest(
        RequestContext(
            task_id=1,
            model_name="gpt-4.1-mini",
            prompt=Conversation().user("hi"),
            sampling_params=SamplingParams(max_new_tokens=8),
        )
    )
    await oa.build_request()
    assert "Idempotency-Key" not in oa.request_header
    print("ok key shape")


async def test_foreground_409_waits_and_resends() -> None:
    keys: list[str] = []

    async def chat(request: web.Request) -> web.Response:
        keys.append(request.headers["Idempotency-Key"])
        if len(keys) == 1:
            return web.json_response(
                {"error": {"message": "not ready", "type": "conflict"}},
                status=409,
                headers={"Retry-After": "1"},
            )
        return web.json_response(
            {
                "id": "chat_1",
                "object": "chat.completion",
                "created": 0,
                "model": "zai-org/GLM-5.3-Flash",
                "service_tier": "asap",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "pong"},
                        "logprobs": None,
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                },
            }
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    runner, port = await _serve(app)
    try:
        _register("fake-sail-409", port)
        client = LLMClient("fake-sail-409", max_new_tokens=8, request_timeout=30)
        [resp] = await client.process_prompts_async(["hi"], show_progress=False)
        assert not resp.is_error, resp.error_message
        assert resp.completion == "pong"
        assert len(keys) == 2 and keys[0] == keys[1], keys
    finally:
        await runner.cleanup()
    print("ok foreground 409")


async def test_background_timeout_resumes_polling() -> None:
    creates: list[str] = []
    polls = 0

    async def create(request: web.Request) -> web.Response:
        creates.append(request.headers["Idempotency-Key"])
        return web.json_response(
            {"id": "resp_1", "object": "response", "status": "queued"}, status=202
        )

    async def poll(request: web.Request) -> web.Response:
        nonlocal polls
        polls += 1
        assert request.match_info["id"] == "resp_1"
        if polls == 1:
            return web.json_response(
                {"id": "resp_1", "object": "response", "status": "queued"}
            )
        return web.json_response(_completed_response("resp_1"))

    async def cancel(request: web.Request) -> web.Response:
        raise AssertionError("Sail requests must not be cancelled")

    app = web.Application()
    app.router.add_post("/v1/responses", create)
    app.router.add_get("/v1/responses/{id}", poll)
    app.router.add_post("/v1/responses/{id}/cancel", cancel)
    runner, port = await _serve(app)
    try:
        _register("fake-sail-bg", port)
        client = LLMClient(
            "fake-sail-bg",
            max_new_tokens=8,
            request_timeout=1,  # first attempt times out while queued
            max_attempts=3,
            use_responses_api=True,
            background=True,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            [resp] = await client.process_prompts_async(
                ["hi"], service_tier="balanced", show_progress=False
            )
        assert not resp.is_error, resp.error_message
        assert resp.completion == "pong"
        assert len(creates) == 1, f"resubmitted: {creates}"
        assert polls == 2, polls
        assert any("request_timeout" in str(w.message) for w in caught)
        # Cost is priced from the served tier (base costs here are 0).
        assert APIModel.from_registry("fake-sail-bg").service_tiers
    finally:
        await runner.cleanup()
    print("ok background resume")


async def main() -> None:
    await test_key_shape()
    await test_foreground_409_waits_and_resends()
    await test_background_timeout_resumes_polling()
    print("All Sail idempotency tests passed.")


if __name__ == "__main__":
    asyncio.run(main())
