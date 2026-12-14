"""Live: sorted tool-call arguments keep thinking intact and the cache warm.

lm-deluge sends tool-call arguments in sorted-key order, so the first request
after a step replays the model's call with its keys reordered. This checks,
with real thinking, that the Claude API accepts that (no prefix-check error,
no dropped thinking blocks), and that a second turn rebuilt from a log whose
keys were reordered (as Postgres jsonb does) reads the whole first turn from
the prompt cache.

It also replays history whose calls were first sent in a different key order
than the replay (a conversation logged before arguments were sorted): the
thinking produced after those calls must still be accepted, because the
preserved-thinking check compares arguments by content, while the cache
compares bytes.

Needs ANTHROPIC_API_KEY (and BEDROCK credentials for the Bedrock model).
Run with: python tests/one_off/test_tool_call_order_cache_live.py [model ...]
"""

import asyncio
import sys

from lm_deluge import Conversation, LLMClient, Message
from lm_deluge.prompt import ToolCall
from lm_deluge.tool import Tool

FILLER = "\n".join(
    f"Rule {i}: For topic {i}, check statute {i * 7} and its exceptions."
    for i in range(450)
)


def lookup(section: str, depth: int = 1, zone: str = "ca") -> str:
    """Look up a statute section."""
    return (
        f"Section {section}: A trustee shall administer the trust in good faith. " * 30
    )


def jsonb_reordered(value):
    if isinstance(value, dict):
        keys = sorted(value, key=lambda k: (len(k.encode()), k.encode()))
        return {k: jsonb_reordered(value[k]) for k in keys}
    if isinstance(value, list):
        return [jsonb_reordered(v) for v in value]
    return value


async def check(model: str, behavior: str) -> None:
    client = LLMClient(
        model,
        max_new_tokens=4000,
        reasoning_effort="high",
        progress="manual",
        request_timeout=120,
        thinking_prefix_mismatch=behavior,
    )
    responses = []

    async def record(_conversation, response, _round):
        responses.append(response)

    tool = Tool.from_function(lookup)
    start = (
        Conversation()
        .system("You are a careful legal research assistant.\n" + FILLER)
        .with_message(
            Message.user(
                "Use the lookup tool for section 16000 with zone='ca' and depth=2, "
                "then section 16002 the same way, one call at a time. Think "
                "carefully before each call. Then relate them in two sentences."
            )
        )
    )
    turn1, response = await client.run_agent_loop(
        start,
        tools=[tool],
        max_rounds=6,
        on_round_complete=record,
        cache="last_2_user_messages",
    )
    assert not response.is_error, response.error_message
    steps = [m for m in turn1.messages if m.role == "assistant" and m.tool_calls]
    assert steps and any(p.type == "thinking" for m in steps for p in m.parts), (
        "no thinking before a tool call; the check proved nothing"
    )
    for r in responses:
        assert not r.is_error, r.error_message
        assert not getattr(r, "input_transformations", None), r.input_transformations
    first, final = responses[0].usage, responses[-1].usage
    pre_tool_prefix = first.cache_read_tokens + first.cache_write_tokens
    turn1_prefix = final.cache_read_tokens + final.cache_write_tokens
    # The check means something only if the cached prefix runs past a tool
    # call whose stored order differs from the sorted order sent.
    assert turn1_prefix > pre_tool_prefix > 0, (pre_tool_prefix, turn1_prefix)
    stored = jsonb_reordered(turn1.to_log())
    stored_orders = [
        list(part["arguments"])
        for message in stored["messages"]
        for part in message["content"]
        if part.get("type") == "tool_call"
    ]
    assert any(order != sorted(order) for order in stored_orders), stored_orders

    # Turn 2 from a stored log whose keys a database reordered.
    rebuilt = Conversation.from_log(stored)
    responses.clear()
    _, response = await client.run_agent_loop(
        rebuilt.with_message(Message.user("Which is broader? One sentence.")),
        tools=[tool],
        max_rounds=3,
        on_round_complete=record,
        cache="last_2_user_messages",
    )
    assert not response.is_error, response.error_message
    read = responses[0].usage.cache_read_tokens
    assert read >= turn1_prefix, f"turn 2 read {read} of {turn1_prefix} cached tokens"
    print(f"{model} ({behavior}): ok, turn 2 read {read} >= {turn1_prefix}")


def _unsorted_anthropic(self: ToolCall) -> dict:
    """ToolCall.anthropic as it was before 0.0.180: arguments as received."""
    return {
        "type": "tool_use",
        "id": self.id,
        "name": self.name,
        "input": self.arguments,
    }


async def check_upgrade_replay(model: str, behavior: str) -> None:
    """A conversation sent before 0.0.180 (calls in the model's key order, later
    thinking bound to that), replayed by 0.0.180 with the keys sorted."""
    client = LLMClient(
        model,
        max_new_tokens=4000,
        reasoning_effort="high",
        progress="manual",
        request_timeout=120,
        thinking_prefix_mismatch=behavior,
    )
    responses = []

    async def record(_conversation, response, _round):
        responses.append(response)

    tool = Tool.from_function(lookup)
    start = (
        Conversation()
        .system("You are a careful legal research assistant.\n" + FILLER)
        .with_message(
            Message.user(
                "Use the lookup tool for section 16000 with zone='ca' and depth=2, "
                "then section 16002 the same way, one call at a time. Think "
                "carefully before each call. Then relate them in two sentences."
            )
        )
    )
    sorted_anthropic = ToolCall.anthropic
    ToolCall.anthropic = _unsorted_anthropic  # turn 1 as an older release sent it
    try:
        turn1, response = await client.run_agent_loop(
            start,
            tools=[tool],
            max_rounds=6,
            on_round_complete=record,
            cache="last_2_user_messages",
        )
    finally:
        ToolCall.anthropic = sorted_anthropic
    assert not response.is_error, response.error_message
    # Thinking must come after a call that was sent unsorted, so it was bound
    # to an order the replay changes.
    unsorted_at = [
        i
        for i, m in enumerate(turn1.messages)
        if any(
            isinstance(p, ToolCall) and list(p.arguments) != sorted(p.arguments)
            for p in m.parts
        )
    ]
    assert unsorted_at, "the model sent its arguments already sorted; inconclusive"
    assert any(
        p.type == "thinking"
        for m in turn1.messages[unsorted_at[0] + 1 :]
        for p in m.parts
    ), "no thinking after an unsorted call; inconclusive"

    responses.clear()
    _, response = await client.run_agent_loop(
        turn1.with_message(Message.user("Which is broader? One sentence.")),
        tools=[tool],
        max_rounds=2,
        on_round_complete=record,
        cache="last_2_user_messages",
    )
    assert not response.is_error, response.error_message
    for r in responses:
        assert not getattr(r, "input_transformations", None), r.input_transformations
    print(f"{model} ({behavior}): ok, history sent unsorted replays sorted")


async def main() -> None:
    models = sys.argv[1:] or ["claude-5.5-opus", "claude-5.5-opus-bedrock-global"]
    for model in models:
        await check(model, "error")
        await check_upgrade_replay(model, "error")
        if "bedrock" not in model:
            await check(model, "drop_block")
            await check_upgrade_replay(model, "drop_block")


if __name__ == "__main__":
    asyncio.run(main())
