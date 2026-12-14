"""Tool-call arguments are emitted in sorted-key order.

Provider prompt caches match on bytes. A model returns tool-call arguments in
its own key order, and stores like Postgres jsonb (shorter keys first) reorder
them, so a conversation rebuilt from a stored log must still serialize exactly
like the one first sent. Run with: python tests/core/test_tool_call_canonical_order.py
"""

import json

from lm_deluge.prompt import Conversation, Message, Text, ToolCall, ToolResult

# The model's order, nested, as it might arrive in a response.
MODEL_ORDER = {
    "commands": [{"name": "search", "queries": ["trust"], "limit": 5, "index": "ca"}],
    "reason": "check",
}


def jsonb_reordered(value):
    """Postgres jsonb key order: shorter keys first, then bytewise."""
    if isinstance(value, dict):
        keys = sorted(value, key=lambda k: (len(k.encode()), k.encode()))
        return {k: jsonb_reordered(value[k]) for k in keys}
    if isinstance(value, list):
        return [jsonb_reordered(v) for v in value]
    return value


def conversation(arguments: dict) -> Conversation:
    return (
        Conversation()
        .system("sys")
        .with_message(Message.user("go"))
        .with_message(
            Message(
                "assistant",
                [
                    Text("Searching."),
                    ToolCall(id="t1", name="batch", arguments=arguments),
                ],
            )
        )
        .with_message(Message("tool", [ToolResult(tool_call_id="t1", result="ok")]))
    )


def test_rebuilt_from_a_reordering_store_serializes_the_same():
    live = conversation(MODEL_ORDER)
    stored = jsonb_reordered(live.to_log())
    rebuilt = Conversation.from_log(stored)
    assert json.dumps(rebuilt.to_anthropic()) == json.dumps(live.to_anthropic())
    live_call, rebuilt_call = (
        next(p for m in c.messages for p in m.parts if isinstance(p, ToolCall))
        for c in (live, rebuilt)
    )
    for fmt in ("oa_chat", "oa_resp", "mistral", "nova", "gemini"):
        assert json.dumps(getattr(live_call, fmt)()) == json.dumps(
            getattr(rebuilt_call, fmt)()
        )


def test_anthropic_input_is_sorted_and_the_call_is_unchanged():
    call = ToolCall(id="t1", name="batch", arguments=MODEL_ORDER)
    emitted = call.anthropic()["input"]
    assert list(emitted) == ["commands", "reason"]
    assert list(emitted["commands"][0]) == ["index", "limit", "name", "queries"]
    assert emitted == MODEL_ORDER  # same content
    assert list(call.arguments["commands"][0]) == ["name", "queries", "limit", "index"]


def test_string_arguments_are_sorted_except_a_replayed_responses_string():
    call = ToolCall(id="t1", name="f", arguments={"b": 1, "a": 2})
    assert call.oa_chat()["function"]["arguments"] == '{"a": 2, "b": 1}'
    assert call.mistral()["function"]["arguments"] == '{"a": 2, "b": 1}'
    assert call.oa_resp()["arguments"] == '{"a": 2, "b": 1}'
    raw = ToolCall(
        id="t1",
        name="f",
        arguments={"b": 1, "a": 2},
        extra_body={"arguments_json": '{"b":1,"a":2}'},
    )
    assert raw.oa_resp()["arguments"] == '{"b":1,"a":2}'


def test_gemini_args_are_sorted():
    call = ToolCall(id="t1", name="f", arguments={"b": 1, "a": 2})
    assert list(call.gemini()["functionCall"]["args"]) == ["a", "b"]


def test_mixed_key_types_and_tuples():
    # Arguments built in Python can mix key types and hold tuples.
    call = ToolCall(id="t1", name="f", arguments={1: "x", "b": ({"d": 1, "c": 2},)})
    assert call.anthropic()["input"] == {1: "x", "b": [{"c": 2, "d": 1}]}
    assert (
        call.oa_chat()["function"]["arguments"] == '{"1": "x", "b": [{"c": 2, "d": 1}]}'
    )


if __name__ == "__main__":
    test_rebuilt_from_a_reordering_store_serializes_the_same()
    test_anthropic_input_is_sorted_and_the_call_is_unchanged()
    test_string_arguments_are_sorted_except_a_replayed_responses_string()
    test_gemini_args_are_sorted()
    test_mixed_key_types_and_tuples()
    print("All tests passed!")
