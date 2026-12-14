"""Live check that thinking and tool-call events stream for every provider path.

bop run lm-deluge -- .venv/bin/python tests/one_off/test_stream_events_live.py [model ...]

For each model, one round that thinks and then calls a tool must:
- stream tool_call events naming the round's tool calls (ids too, except
  Gemini, whose ids are synthesized after the stream);
- stream thinking that adds up to the round's thinking text, where the
  provider returns any (some return encrypted or no reasoning text);
- deliver both before the round completes;
- send on_text_delta callers only text and reset events.
"""

import asyncio
import sys
import time

from lm_deluge import Conversation, LLMClient, StreamEvent, Tool

# (model, use_responses_api, effort). Chat Completions rejects tools with
# reasoning, so that path runs without it. Gemini 3 requests don't ask for
# thought text (no includeThoughts), so Gemini checks tool calls only.
MODELS = [
    ("claude-5.5-opus-bedrock-global", False, "medium"),
    ("claude-opus-5.5", False, "medium"),
    ("gpt-6-luna-bedrock", True, "medium"),
    ("gpt-6-luna-bedrock", False, "none"),
    ("gpt-6-luna", True, "medium"),
    ("gemini-3.8-flash-vertex", False, "medium"),
    ("gemini-3.8-flash", False, "medium"),
]

PROMPT = (
    "A client has three children and asks how to split a $2,350,000 estate so "
    "the eldest gets 40% and the other two split the rest equally, after a "
    "$150,000 charitable gift. Work out each share, then call record_shares "
    "once with the three amounts. Reply with one short sentence after."
)


async def record_shares(eldest: int, second: int, third: int) -> str:
    """Record the three children's shares in dollars."""
    return "recorded"


async def run(model: str, responses: bool, effort: str) -> str:
    client = LLMClient(
        model,
        effort=effort,
        max_new_tokens=8000,
        request_timeout=180,
        max_attempts=2,
        use_responses_api=responses,
        progress="manual",
    )
    start = time.monotonic()
    events: list[tuple[float, StreamEvent]] = []
    checked: list[str] = []

    async def on_stream_event(event):
        events.append((time.monotonic() - start, event))

    async def on_round_complete(conversation, response, number):
        if number != 0:
            return
        done = time.monotonic() - start
        round_events = []
        for _, event in events:
            if event.round != 0:
                continue
            if event.kind == "reset":
                round_events = []
            else:
                round_events.append(event)
        calls = [e for e in round_events if e.kind == "tool_call"]
        final_calls = response.content.tool_calls
        assert final_calls, f"{model}: the round made no tool call"
        assert [e.tool_name for e in calls] == [c.name for c in final_calls], (
            model,
            calls,
        )
        if "gemini" not in model:
            assert [e.tool_call_id for e in calls] == [c.id for c in final_calls]
        thinking = "".join(e.text for e in round_events if e.kind == "thinking")
        final_thinking = "\n\n".join(
            p.content
            for p in response.content.thinking_parts
            if p.content and p.content != "[reasoning]"
        )
        if final_thinking:
            assert thinking.split() == final_thinking.split(), (
                model,
                thinking[:200],
                final_thinking[:200],
            )
        text = "".join(e.text for e in round_events if e.kind == "text")
        assert text == (response.completion or ""), (model, text, response.completion)
        first_thinking = next(
            (t for t, e in events if e.kind == "thinking" and e.round == 0), None
        )
        first_call = next(
            (t for t, e in events if e.kind == "tool_call" and e.round == 0), None
        )
        assert first_call is not None and first_call <= done
        checked.append(
            f"first thinking {first_thinking and round(first_thinking, 1)}s, "
            f"first tool_call {round(first_call, 1)}s, round done {round(done, 1)}s, "
            f"{len(thinking)} thinking chars"
        )

    await client.run_agent_loop(
        Conversation().user(PROMPT),
        tools=[Tool.from_function(record_shares)],
        max_rounds=2,
        on_stream_event=on_stream_event,
        on_round_complete=on_round_complete,
    )
    assert checked, f"{model}: round 0 never completed"
    return checked[0]


async def text_only_callers_see_text(model: str) -> None:
    kinds: set[str] = set()

    async def on_text_delta(event):
        kinds.add(event.kind)

    client = LLMClient(model, effort="medium", max_new_tokens=8000, progress="manual")
    await client.run_agent_loop(
        Conversation().user(PROMPT),
        tools=[Tool.from_function(record_shares)],
        max_rounds=2,
        on_text_delta=on_text_delta,
    )
    assert kinds <= {"text", "reset"}, kinds


async def main():
    wanted = sys.argv[1:]
    failures = []
    for model, responses, effort in MODELS:
        if wanted and model not in wanted:
            continue
        label = f"{model} ({'responses' if responses else 'default api'}, {effort})"
        try:
            print(f"PASS {label}: {await run(model, responses, effort)}", flush=True)
        except Exception as exc:
            failures.append(label)
            print(f"FAIL {label}: {type(exc).__name__}: {exc}", flush=True)
    await text_only_callers_see_text("claude-5.5-sonnet-bedrock")
    print("PASS on_text_delta sees only text and reset")
    if failures:
        raise SystemExit(f"failed: {failures}")


if __name__ == "__main__":
    asyncio.run(main())
