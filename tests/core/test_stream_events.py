"""Thinking and tool-call stream events, and who receives them."""

import asyncio
import os
import warnings
from unittest.mock import patch

import test_background_streaming as background

from lm_deluge import Conversation, LLMClient, StreamEvent
from lm_deluge.api_requests.bedrock import BedrockRequest
from lm_deluge.api_requests.openai import parse_openai_responses_data
from lm_deluge.api_requests.response import APIResponse
from lm_deluge.api_requests.streaming import (
    AnthropicStreamAssembler,
    GeminiStreamAssembler,
    OpenAIChatStreamAssembler,
    OpenAIResponsesStreamAssembler,
    emit_deltas,
    resolve_stream_callback,
)
from lm_deluge.prompt import Message, Text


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


def chat_chunk(delta, finish_reason=None):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}


def tool_delta(position, **fields):
    return {"tool_calls": [{"index": position, **fields}]}


def test_chat_tool_names_streamed_in_fragments_are_announced_whole():
    # OpenAI sends a tool's name in one chunk, but OpenAI-compatible servers
    # may split it; announcing the first fragment would name the wrong tool.
    assembler = OpenAIChatStreamAssembler()
    chunks = [
        chat_chunk(
            tool_delta(0, id="call_a", type="function", function={"name": "get_"})
        ),
        chat_chunk(tool_delta(0, function={"name": "weather"})),
        chat_chunk(tool_delta(0, function={"arguments": '{"city": "SF"}'})),
        # A second, argument-less call is announced when the choice ends.
        chat_chunk(
            tool_delta(1, id="call_b", type="function", function={"name": "now"})
        ),
        chat_chunk({}, finish_reason="tool_calls"),
    ]
    deltas = [delta for chunk in chunks for delta in assembler.feed(chunk)]
    assert deltas == [
        ("tool_call", ("get_weather", "call_a")),
        ("tool_call", ("now", "call_b")),
    ]


def test_responses_announces_built_in_tool_calls_as_the_parser_names_them():
    assembler = OpenAIResponsesStreamAssembler()
    items = [
        {"type": "web_search_call", "id": "ws_1", "status": "in_progress"},
        {"type": "mcp_call", "id": "mcp_1", "name": "lookup", "server_label": "x"},
        {"type": "computer_call", "id": "cu_1", "call_id": "call_cu"},
        # The parser drops custom tool calls, so the stream doesn't announce them.
        {"type": "custom_tool_call", "name": "grammar", "call_id": "c9"},
    ]
    deltas = [
        delta
        for item in items
        for delta in assembler.feed(
            {"type": "response.output_item.added", "item": item}
        )
    ]
    assert deltas == [
        ("tool_call", ("web_search_call", "ws_1")),
        ("tool_call", ("lookup", "mcp_1")),
        ("tool_call", ("computer_call", "call_cu")),
    ]


def test_responses_parser_keeps_every_summary_part():
    # The stream delivers every summary part; the saved thinking must match it.
    data = {
        "output": [
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [
                    {"type": "summary_text", "text": "First part."},
                    {"type": "summary_text", "text": "Second part."},
                ],
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Done."}],
            },
        ]
    }
    message, thinking, _ = parse_openai_responses_data(data)
    assert thinking == "First part.\n\nSecond part."
    assert message.thinking_parts[0].content == "First part.\n\nSecond part."


def test_gemini_separate_thought_parts_start_on_a_new_paragraph():
    assembler = GeminiStreamAssembler()

    def chunk(*parts):
        return {
            "candidates": [
                {"index": 0, "content": {"role": "model", "parts": list(parts)}}
            ]
        }

    deltas = [
        delta
        for event in [
            chunk({"text": "Reading ", "thought": True}),
            chunk({"text": "the will.", "thought": True}),  # same thought part
            chunk({"text": "Visible."}),
            chunk({"text": "Now the trust.", "thought": True}),  # a new one
        ]
        for delta in assembler.feed(event)
    ]
    assert deltas == [
        ("thinking", "Reading "),
        ("thinking", "the will."),
        ("text", "Visible."),
        ("thinking", "\n\nNow the trust."),
    ]


async def test_background_resume_replays_no_thinking_or_tool_call_twice():
    terminal = {
        "id": "resp1",
        "status": "completed",
        "output": [
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [{"type": "summary_text", "text": "Plan."}],
            },
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "c1",
                "name": "search",
                "arguments": "{}",
            },
        ],
        "usage": {"input_tokens": 3, "output_tokens": 2},
    }
    events = [
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": {"id": "resp1", "status": "queued"},
        },
        {
            "type": "response.reasoning_summary_text.delta",
            "sequence_number": 1,
            "item_id": "rs_1",
            "summary_index": 0,
            "delta": "Plan.",
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 2,
            "item": {"type": "function_call", "call_id": "c1", "name": "search"},
        },
        {"type": "response.completed", "sequence_number": 3, "response": terminal},
    ]
    seen: list[StreamEvent] = []

    async def callback(event):
        seen.append(event)

    # The first connection drops after the tool call starts; the resume
    # replays it.
    session = background.Session(
        background.Response(events[:3]), [background.Response(events[2:])]
    )
    result = await background.request(session, callback).execute_once()
    assert not result.is_error, result.error_message
    assert [(e.kind, e.text, e.tool_name) for e in seen] == [
        ("thinking", "Plan.", ""),
        ("tool_call", "", "search"),
    ]


def scripted_bedrock(deltas_by_prompt):
    """A BedrockRequest.execute_once that streams the given deltas, then answers."""

    async def execute(request):
        ctx = request.context
        prompt = ctx.prompt.messages[0].parts[0].text
        await emit_deltas(ctx, deltas_by_prompt[prompt])
        return APIResponse(
            status_code=200,
            is_error=False,
            error_message=None,
            id=ctx.task_id,
            model_internal=ctx.model_name,
            prompt=ctx.prompt,
            sampling_params=ctx.sampling_params,
            content=Message("assistant", [Text("done")]),
        )

    return execute


async def test_run_agent_loop_delivers_every_kind_to_on_stream_event():
    client = LLMClient("claude-5.5-sonnet-bedrock", progress="manual")
    seen: list[StreamEvent] = []

    async def on_stream_event(event):
        seen.append(event)

    script = {
        "Hi": [("thinking", "Hmm."), ("tool_call", ("search", "c1")), ("text", "done")]
    }
    try:
        with patch.object(BedrockRequest, "execute_once", scripted_bedrock(script)):
            await client.run_agent_loop(
                Conversation().user("Hi"), on_stream_event=on_stream_event
            )
    finally:
        client.close()
    assert [(e.kind, e.text, e.tool_name, e.tool_call_id) for e in seen] == [
        ("thinking", "Hmm.", "", ""),
        ("tool_call", "", "search", "c1"),
        ("text", "done", "", ""),
    ]
    assert len({e.task_id for e in seen}) == 1 and seen[0].task_id is not None


async def test_batch_loops_tag_their_events_with_their_own_task_id():
    client = LLMClient("claude-5.5-sonnet-bedrock", progress="manual")
    seen: list[StreamEvent] = []

    async def on_stream_event(event):
        seen.append(event)

    script = {"first": [("text", "one")], "second": [("text", "two")]}
    try:
        with patch.object(BedrockRequest, "execute_once", scripted_bedrock(script)):
            await client.process_agent_loops_async(
                [Conversation().user("first"), Conversation().user("second")],
                on_stream_event=on_stream_event,
                show_progress=False,
            )
    finally:
        client.close()
    by_task = {e.task_id: e.text for e in seen}
    assert sorted(by_task.values()) == ["one", "two"]
    assert len(by_task) == 2


async def main():
    test_later_thinking_blocks_start_on_a_new_paragraph()
    test_responses_summary_parts_start_on_a_new_paragraph()
    await test_on_text_delta_sees_only_text_and_resets()
    await test_both_callbacks_each_get_their_own_events()
    test_chat_tool_names_streamed_in_fragments_are_announced_whole()
    test_responses_announces_built_in_tool_calls_as_the_parser_names_them()
    test_responses_parser_keeps_every_summary_part()
    test_gemini_separate_thought_parts_start_on_a_new_paragraph()
    await test_background_resume_replays_no_thinking_or_tool_call_twice()
    await test_run_agent_loop_delivers_every_kind_to_on_stream_event()
    await test_batch_loops_tag_their_events_with_their_own_task_id()
    print("Stream event tests passed")


if __name__ == "__main__":
    asyncio.run(main())
