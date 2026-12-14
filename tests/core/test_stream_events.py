"""Thinking and tool-call stream events, and who receives them."""

import asyncio
import os
import warnings

from lm_deluge import StreamEvent
from lm_deluge.api_requests.streaming import (
    AnthropicStreamAssembler,
    OpenAIResponsesStreamAssembler,
    resolve_stream_callback,
)


def anthropic_blocks(*blocks):
    """Anthropic stream events for (block_type, [delta texts]) pairs."""
    events = [{"type": "message_start", "message": {"content": []}}]
    for index, (kind, texts) in enumerate(blocks):
        field = {"thinking": "thinking", "text": "text"}[kind]
        events.append(
            {
                "type": "content_block_start",
                "index": index,
                "content_block": {"type": kind, field: ""},
            }
        )
        for text in texts:
            events.append(
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": f"{field}_delta", field: text},
                }
            )
        events.append({"type": "content_block_stop", "index": index})
    return events


def test_later_thinking_blocks_start_on_a_new_paragraph():
    # Claude can return several thinking blocks in one response (reasoning,
    # then a progress update); joined, they shouldn't run together.
    assembler = AnthropicStreamAssembler()
    deltas = [
        delta
        for event in anthropic_blocks(
            ("thinking", ["Checking ", "the statute."]),
            ("thinking", ["Searching now."]),
            ("text", ["Done."]),
        )
        for delta in assembler.feed(event)
    ]
    assert deltas == [
        ("thinking", "Checking "),
        ("thinking", "the statute."),
        ("thinking", "\n\nSearching now."),
        ("text", "Done."),
    ]


def test_responses_summary_parts_start_on_a_new_paragraph():
    assembler = OpenAIResponsesStreamAssembler()
    events = [
        {
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_1",
            "summary_index": 0,
            "delta": "First part.",
        },
        {
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_1",
            "summary_index": 1,
            "delta": "Second ",
        },
        {
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_1",
            "summary_index": 1,
            "delta": "part.",
        },
        {
            "type": "response.output_item.added",
            "item": {"type": "function_call", "name": "search", "call_id": "c1"},
        },
        # Reasoning items carry no call; they announce nothing.
        {"type": "response.output_item.added", "item": {"type": "reasoning"}},
    ]
    deltas = [delta for event in events for delta in assembler.feed(event)]
    assert deltas == [
        ("thinking", "First part."),
        ("thinking", "\n\nSecond "),
        ("thinking", "part."),
        ("tool_call", ("search", "c1")),
    ]


async def test_on_text_delta_sees_only_text_and_resets():
    seen: list[StreamEvent] = []

    async def on_text_delta(event):
        seen.append(event)

    callback = resolve_stream_callback(on_text_delta, None)
    assert callback is not None
    for event in [
        StreamEvent("thinking", 0, "m", "hmm"),
        StreamEvent("tool_call", 0, "m", tool_name="search", tool_call_id="c1"),
        StreamEvent("text", 0, "m", "Hi"),
        StreamEvent("reset", 0, "m"),
    ]:
        await callback(event)
    assert [event.kind for event in seen] == ["text", "reset"]


async def test_on_stream_event_sees_every_kind():
    seen: list[StreamEvent] = []

    async def on_stream_event(event):
        seen.append(event)

    callback = resolve_stream_callback(None, on_stream_event)
    assert callback is on_stream_event


async def test_both_callbacks_each_get_their_own_events():
    text_seen: list[str] = []
    all_seen: list[str] = []

    async def on_text_delta(event):
        text_seen.append(event.kind)

    async def on_stream_event(event):
        all_seen.append(event.kind)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        os.environ.pop("WARN_BOTH_STREAM_CALLBACKS", None)
        callback = resolve_stream_callback(on_text_delta, on_stream_event)
    assert any("on_stream_event" in str(w.message) for w in caught)
    assert callback is not None
    for event in [
        StreamEvent("thinking", 0, "m", "hmm"),
        StreamEvent("tool_call", 0, "m", tool_name="search", tool_call_id="c1"),
        StreamEvent("text", 0, "m", "Hi"),
        StreamEvent("reset", 0, "m"),
    ]:
        await callback(event)
    assert text_seen == ["text", "reset"]
    assert all_seen == ["thinking", "tool_call", "text", "reset"]


async def main():
    test_later_thinking_blocks_start_on_a_new_paragraph()
    test_responses_summary_parts_start_on_a_new_paragraph()
    await test_on_text_delta_sees_only_text_and_resets()
    await test_on_stream_event_sees_every_kind()
    await test_both_callbacks_each_get_their_own_events()
    print("Stream event tests passed")


if __name__ == "__main__":
    asyncio.run(main())
