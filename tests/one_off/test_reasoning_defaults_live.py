"""Live check that every reasoning-effort setting builds a request each provider accepts.

Covers one or more models per distinct request-building path (OpenAI Chat and
Responses, Azure, Anthropic budget/adaptive/always-on, Bedrock, Gemini, Vertex,
Cloudflare, OpenRouter, Tinker, and others) across the provider default plus
every named effort level (and numeric effort where supported), with and without
tools. Unsupported levels are clamped by lm-deluge, so every combination should
succeed except combinations lm-deluge deliberately rejects client-side (GPT-6
Chat Completions with tools needs reasoning_effort="none").

Requires provider API keys in the environment; models whose keys are missing are
skipped. Run from the repository root:

    .venv/bin/python tests/one_off/test_reasoning_defaults_live.py [--out results.json] [model_id ...]
"""

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from lm_deluge import Conversation, LLMClient, Tool
from lm_deluge.models import APIModel

# One or more models per distinct request-building path.
MODELS = [
    # OpenAI (Chat Completions; Responses variants added below)
    "gpt-6-sol",
    "gpt-6.1-terra",
    "gpt-6-astra",
    "gpt-6.2-sol",
    "gpt-5.4-nano",
    "gpt-5-nano",
    "gpt-6.1-sol-azure",
    "gpt-6-luna-azure",
    # Anthropic: budget-only (<=4.5), adaptive default-off (4.6, 4.7),
    # default-on (Sonnet 5, Opus 5, Sonnet 5.5, Haiku 5.5), always-on
    "claude-4.5-haiku",
    "claude-4.6-sonnet",
    "claude-4.7-opus",
    "claude-5-sonnet",
    "claude-5-opus",
    "claude-5.5-sonnet",
    "claude-5.5-haiku",
    "claude-fable-5-2",
    "claude-opus-5-5",
    # Bedrock (Anthropic format and OpenAI models)
    "claude-4.5-haiku-bedrock",
    "claude-4.6-sonnet-bedrock",
    "claude-5.5-sonnet-bedrock",
    "gpt-6-luna-bedrock",
    "gpt-oss-120b-bedrock",
    # Gemini API and Vertex: budget (2.5) and level (3.x / 4) models
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-argon",
    "gemini-4-neon",
    "gemini-2.5-flash-vertex",
    "gemini-3.5-flash-vertex",
    # Other OpenAI-compatible and Anthropic-compatible providers
    "glm-5.3-openrouter",
    "glm-5.3-cf",
    "deepseek-v4.1-flash-1017-cf",
    "grok-4.7",
    "kimi-k2.6",
    "mercury-2",
    "muse-spark-1.3",
    "inkling-2-mini-free",
    # DeepSeek: thinking toggle (OpenAI and Anthropic formats); Azure is off by default
    "deepseek-v4-flash",
    "deepseek-v4-flash-anthropic-compat",
    "deepseek-v4-flash-azure",
]

# Models that also get a Responses API pass.
RESPONSES_MODELS = {
    "gpt-6-sol",
    "gpt-6.1-terra",
    "gpt-6.2-sol",
    "gpt-5.4-nano",
    "gpt-5-nano",
    "gpt-6-luna-azure",
    "muse-spark-1.3",
}

NAMED_EFFORTS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
TOOL_EFFORTS = ["default", "none", "high", "max"]
PROMPT = "What is 17 * 23? Reply with just the number."
TOOL_PROMPT = "What's the weather in Paris? Use the tool."
CONCURRENCY = 12


async def _get_weather(city: str) -> str:
    return f"Sunny and 21C in {city}"


WEATHER_TOOL = Tool(
    name="get_weather",
    description="Get the current weather for a city",
    run=_get_weather,
    parameters={"city": {"type": "string", "description": "City name"}},
    required=["city"],
)


def _supports_numeric(model: APIModel) -> bool:
    efforts = getattr(model, "reasoning_efforts", ())
    return "numeric" in efforts or bool(
        getattr(model, "supports_float_reasoning_effort", False)
    )


def _has_credentials(model: APIModel) -> bool:
    if model.api_spec == "bedrock" or model.id.endswith(("-bedrock", "-global")):
        return bool(
            os.getenv("AWS_BEARER_TOKEN_BEDROCK")
            or os.getenv("BEDROCK_API_KEY")
            or os.getenv("AWS_ACCESS_KEY_ID")
        )
    env_vars = getattr(model, "api_key_env_vars", None) or (model.api_key_env_var,)
    return any(os.getenv(v) for v in env_vars if v)


def _cases(model_ids: list[str]) -> list[tuple[str, object, bool, bool]]:
    """(model_id, effort, use_tools, use_responses) for every combination."""
    cases = []
    for model_id in model_ids:
        model = APIModel.from_registry(model_id)
        efforts: list[object] = ["default", *NAMED_EFFORTS]
        if _supports_numeric(model):
            efforts.append(0.5)
        apis = [False, True] if model_id in RESPONSES_MODELS else [False]
        for use_responses in apis:
            for effort in efforts:
                cases.append((model_id, effort, False, use_responses))
            for effort in TOOL_EFFORTS:
                cases.append((model_id, effort, True, use_responses))
    return cases


async def _run_case(
    sem: asyncio.Semaphore,
    model_id: str,
    effort: object,
    use_tools: bool,
    use_responses: bool,
) -> dict:
    # None means "caller specified nothing" on both old and new code.
    effort_arg = None if effort == "default" else effort
    result = {
        "model": model_id,
        "effort": effort,
        "tools": use_tools,
        "responses": use_responses,
    }
    async with sem:
        start = time.monotonic()
        try:
            client = LLMClient(
                model_id,
                max_new_tokens=4096,
                reasoning_effort=effort_arg,
                use_responses_api=use_responses,
                max_attempts=1,
                request_timeout=240,
                progress="manual",
            )
            prompt = Conversation().user(TOOL_PROMPT if use_tools else PROMPT)
            response = await client.start(
                prompt, tools=[WEATHER_TOOL] if use_tools else None
            )
        except ValueError as exc:
            result.update(status="client_rejected", detail=str(exc)[:300])
            return result
        except Exception as exc:  # noqa: BLE001 - report crashes as failures
            result.update(status="crash", detail=f"{type(exc).__name__}: {exc}"[:300])
            return result
        result["seconds"] = round(time.monotonic() - start, 1)
        if response is None or response.is_error:
            detail = response.error_message if response else "no response"
            result.update(status="api_error", detail=str(detail)[:400])
        elif not response.content or not response.content.parts:
            result.update(status="empty", detail="no content parts")
        else:
            result.update(status="ok", detail=(response.completion or "")[:60])
    return result


def _label(r: dict) -> str:
    route = "responses" if r["responses"] else "chat"
    tools = "+tools" if r["tools"] else ""
    return f"{r['model']} [{route}{tools}] effort={r['effort']}"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*")
    parser.add_argument("--out", help="write all results as JSON here")
    args = parser.parse_args()

    requested = args.models or MODELS
    runnable, skipped = [], []
    for model_id in requested:
        model = APIModel.from_registry(model_id)
        (runnable if _has_credentials(model) else skipped).append(model_id)
    if skipped:
        print(f"Skipping (no credentials): {', '.join(skipped)}")

    cases = _cases(runnable)
    print(f"Running {len(cases)} live requests across {len(runnable)} models...")
    sem = asyncio.Semaphore(CONCURRENCY)
    results = await asyncio.gather(*(_run_case(sem, *c) for c in cases))

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))

    by_status: dict[str, list[dict]] = {}
    for r in results:
        by_status.setdefault(r["status"], []).append(r)
    print("\n" + ", ".join(f"{k}: {len(v)}" for k, v in sorted(by_status.items())))

    for status in ("client_rejected", "api_error", "crash", "empty"):
        for r in by_status.get(status, []):
            print(f"  {status.upper():16} {_label(r)}: {r.get('detail')}")

    # The only expected client-side rejection: GPT-5.4+/6.x Chat Completions
    # with function tools and reasoning enabled (see RequestContext validation).
    def expected_rejection(r: dict) -> bool:
        return (
            r["tools"]
            and not r["responses"]
            and "function tools with reasoning enabled" in (r.get("detail") or "")
        )

    unexpected = [
        r
        for r in results
        if r["status"] in ("api_error", "crash", "empty")
        or (r["status"] == "client_rejected" and not expected_rejection(r))
    ]
    if unexpected:
        print(f"\n{len(unexpected)} unexpected failures")
        sys.exit(1)
    print("\nAll reasoning-effort combinations accepted.")


if __name__ == "__main__":
    asyncio.run(main())
