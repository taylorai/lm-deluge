"""Offline Vertex Gemini request and registry checks."""

import asyncio
import os
import warnings
from unittest.mock import patch

from lm_deluge.api_requests.context import RequestContext
from lm_deluge.api_requests.gemini import GeminiRequest, VertexGeminiRequest
from lm_deluge.config import SamplingParams
from lm_deluge.models import APIModel
from lm_deluge.models.google import GOOGLE_MODELS
from lm_deluge.prompt import Conversation
from lm_deluge.prompt.file import File


def context(model_name, prompt=None, sampling_params=None, **kwargs):
    return RequestContext(
        task_id=1,
        model_name=model_name,
        prompt=prompt or Conversation().user("Hello"),
        sampling_params=sampling_params or SamplingParams(max_new_tokens=128),
        **kwargs,
    )


async def main():
    with patch.dict(os.environ, {"VERTEX_API_KEY": "secret", "GEMINI_API_KEY": "dev"}):
        for location, host in (
            ("global", "aiplatform.googleapis.com"),
            ("us", "aiplatform.us.rep.googleapis.com"),
            ("eu", "aiplatform.eu.rep.googleapis.com"),
            ("us-central1", "us-central1-aiplatform.googleapis.com"),
        ):
            with patch.dict(os.environ, {"VERTEX_LOCATION": location}):
                request = VertexGeminiRequest(context("gemini-3-flash-preview-vertex"))
                await request.build_request()
                assert request.url == (
                    f"https://{host}/v1beta1/publishers/google/models/"
                    "gemini-3-flash-preview:generateContent"
                )
                assert "secret" not in request.url
                assert request.request_header["x-goog-api-key"] == "secret"

        prompt = Conversation().user("Describe this", file=b"%PDF-1.4")
        vertex = VertexGeminiRequest(context("gemini-3-flash-preview-vertex", prompt))
        gemini = GeminiRequest(context("gemini-3-flash-preview", prompt))
        await vertex.build_request()
        await gemini.build_request()
        assert vertex.request_json == gemini.request_json
        assert "inlineData" in vertex.request_json["contents"][0]["parts"][1]

        poisoned = VertexGeminiRequest(
            context(
                "gemini-3-flash-preview-vertex",
                extra_headers={"X-Goog-Api-Key": "wrong", "X-Custom": "ok"},
            )
        )
        await poisoned.build_request()
        assert poisoned.request_header["x-goog-api-key"] == "secret"
        assert "X-Goog-Api-Key" not in poisoned.request_header
        assert poisoned.request_header["X-Custom"] == "ok"

        remote = File(
            data=None,
            is_remote=True,
            remote_provider="google",
            file_id="https://generativelanguage.googleapis.com/files/abc",
        )
        blocked = VertexGeminiRequest(
            context(
                "gemini-3-flash-preview-vertex",
                Conversation().user("Read", file=remote),
            )
        )
        try:
            await blocked.build_request()
        except ValueError as exc:
            assert "Gemini Files API" in str(exc)
        else:
            raise AssertionError("Gemini Files API upload was accepted")

    with patch.dict(os.environ, {"VERTEX_API_KEY": ""}):
        missing = VertexGeminiRequest(context("gemini-3-flash-preview-vertex"))
        try:
            await missing.build_request()
        except ValueError as exc:
            assert "VERTEX_API_KEY" in str(exc)
        else:
            raise AssertionError("missing Vertex API key was accepted")

    variants = [key for key in GOOGLE_MODELS if key.endswith("-vertex")]
    assert variants
    for variant in variants:
        sibling = variant.removesuffix("-vertex")
        vertex_model = APIModel.from_registry(variant)
        gemini_model = APIModel.from_registry(sibling)
        assert isinstance(
            vertex_model.make_request(context(variant)), VertexGeminiRequest
        )
        assert vertex_model.name == gemini_model.name
        for field in (
            "cached_input_cost",
            "reasoning_model",
            "omit_default_sampling_params",
            "input_cost",
            "cached_input_cost",
            "output_cost",
            "supports_images",
            "supports_json",
        ):
            assert getattr(vertex_model, field) == getattr(gemini_model, field)
    # Retired or Vertex-unavailable models must not get -vertex variants.
    for dead in ("gemini-3-pro-preview", "gemini-3.1-flash-lite-preview"):
        assert f"{dead}-vertex" not in GOOGLE_MODELS
    for added in ("gemini-3.1-pro-preview-vertex", "gemini-3.5-flash-lite-vertex"):
        assert added in GOOGLE_MODELS

    # 3.1 Pro accepts thinkingLevel=medium (live-probed 2026-10-02).
    pro = VertexGeminiRequest(
        context(
            "gemini-3.1-pro-preview-vertex",
            sampling_params=SamplingParams(
                max_new_tokens=128, reasoning_effort="medium"
            ),
        )
    )
    with patch.dict(os.environ, {"VERTEX_API_KEY": "secret"}):
        await pro.build_request()
    assert pro.request_json["generationConfig"]["thinkingConfig"] == {
        "thinkingLevel": "medium"
    }
    print(f"PASS: Vertex Gemini offline checks ({len(variants)} registry variants)")


async def per_model_location():
    # Which Vertex locations serve a model depends on the Google Cloud project
    # (one project's API key 404s Gemini 4 on "global" but serves it on "us",
    # while its Gemini 3 Flash Preview works only on "global"), so the location
    # can be set per model and other models keep VERTEX_LOCATION.
    us_host = "aiplatform.us.rep.googleapis.com"
    global_host = "aiplatform.googleapis.com"
    for overrides in (
        '{"gemini-4-hydrogen-vertex": "us"}',
        '{"gemini-4-hydrogen": ["us"]}',
        '{"gemini-4-hydrogen-vertex": {"us": 1}}',
    ):
        env = {"VERTEX_API_KEY": "secret", "DELUGE_VERTEX_REGIONS_JSON": overrides}
        with patch.dict(os.environ, env):
            os.environ.pop("VERTEX_LOCATION", None)
            hydrogen = VertexGeminiRequest(context("gemini-4-hydrogen-vertex"))
            flash = VertexGeminiRequest(context("gemini-3-flash-preview-vertex"))
            await hydrogen.build_request()
            await flash.build_request()
            assert hydrogen.url.startswith(f"https://{us_host}/"), hydrogen.url
            assert flash.url.startswith(f"https://{global_host}/"), flash.url

    # Invalid config is ignored as a whole with a warning; every model then
    # uses VERTEX_LOCATION (default global) instead of failing the request.
    for bad_json in (
        "{not json",
        '["us"]',
        '{"gemini-4-hydrogen-vertex": []}',
        '{"gemini-4-hydrogen-vertex": ""}',
        '{"gemini-4-hydrogen-vertex": 42}',
        '{"gemini-4-hydrogen-vertex": ["us", 42]}',
        '{"gemini-4-hydrogen-vertex": {"us": -1, "eu": 2}}',
        '{"gemini-4-hydrogen-vertex": {"us": 0}}',
        '{"gemini-4-hydrogen-vertex": {"us": true}}',
        '{"gemini-4-hydrogen-vertex": "us", "gemini-3-flash-preview": []}',
    ):
        env = {"VERTEX_API_KEY": "secret", "DELUGE_VERTEX_REGIONS_JSON": bad_json}
        with patch.dict(os.environ, env), warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            os.environ.pop("VERTEX_LOCATION", None)
            hydrogen = VertexGeminiRequest(context("gemini-4-hydrogen-vertex"))
            await hydrogen.build_request()
            assert hydrogen.url.startswith(f"https://{global_host}/"), (
                bad_json,
                hydrogen.url,
            )
            messages = [str(x.message) for x in w]
            assert any("DELUGE_VERTEX_REGIONS_JSON" in m for m in messages), (
                bad_json,
                messages,
            )
    print("PASS: per-model Vertex location")


if __name__ == "__main__":
    asyncio.run(main())
    asyncio.run(per_model_location())
