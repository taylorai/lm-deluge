"""Live: does Gemini care about the key order of replayed function-call args?

Gemini 3+ attaches thought signatures to function calls and rejects history
whose signatures don't validate. lm-deluge sorts tool-call arguments for other
providers so a conversation rebuilt from a log replays byte-identically; this
checks that Gemini accepts that too: turn 1 runs (lm-deluge resends each call
sorted within the turn), then turn 2 replays it unchanged and again with every
call's argument keys reversed. Reordered calls must not be rejected, and the
reversed replay must read as much from Gemini's implicit cache as the
unchanged one (implicit caching isn't guaranteed; no read at all is reported
as inconclusive). Result on 2026-12-14: no errors, equal cache reads on
gemini-3-flash-preview and gemini-4-neon.

Needs GEMINI_API_KEY. Run with:
python tests/one_off/test_gemini_tool_call_order_live.py [model ...]
"""

import asyncio
import sys

from lm_deluge import Conversation, LLMClient, Message
from lm_deluge.prompt import ToolCall
from lm_deluge.tool import Tool

FILLER = "\n".join(
    f"Rule {i}: For topic {i}, check statute {i * 7} and its exceptions."
    for i in range(700)
)


def lookup(section: str, zone: str = "ca", depth: int = 1) -> str:
    """Look up a statute section."""
    return f"Section {section}: A trustee shall act in good faith. " * 30


def reversed_keys(conversation: Conversation) -> Conversation:
    rebuilt = Conversation.from_log(conversation.to_log())
    for message in rebuilt.messages:
        for part in message.parts:
            if isinstance(part, ToolCall):
                part.arguments = {
                    k: part.arguments[k] for k in sorted(part.arguments, reverse=True)
                }
    return rebuilt


async def check(model: str) -> None:
    client = LLMClient(
        model, max_new_tokens=4000, reasoning_effort="high", progress="manual"
    )
    tool = Tool.from_function(lookup)
    start = (
        Conversation()
        .system("You are a careful legal research assistant.\n" + FILLER)
        .with_message(
            Message.user(
                "Use the lookup tool for section 16000 with zone='ca' and depth=2, "
                "then section 16002 the same way, one call at a time. Then relate "
                "them in two sentences."
            )
        )
    )
    turn1, response = await client.run_agent_loop(start, tools=[tool], max_rounds=6)
    assert not response.is_error, response.error_message
    calls = [p for m in turn1.messages for p in m.parts if isinstance(p, ToolCall)]
    signed = [c for c in calls if c.thought_signature is not None]
    print(
        f"{model}: {len(calls)} calls, {len(signed)} with thought signatures, "
        f"orders {[list(c.arguments) for c in calls]}"
    )
    assert calls, "no function calls; nothing to check"

    question = Message.user("Which is broader? One sentence.")
    reads = {}
    for label, history in (
        ("same order", Conversation.from_log(turn1.to_log())),
        ("reversed keys", reversed_keys(turn1)),
        ("same order again", Conversation.from_log(turn1.to_log())),
    ):
        replayed = await client.start(history.with_message(question))
        assert not replayed.is_error, f"{label}: {replayed.error_message}"
        reads[label] = replayed.usage.cache_read_tokens if replayed.usage else 0
    print(f"  cache reads: {reads}")
    if not reads["same order again"]:
        print("  inconclusive: the implicit cache was not used")
        return
    assert reads["reversed keys"] == reads["same order again"], reads
    print(f"{model}: ok")


async def main() -> None:
    for model in sys.argv[1:] or ["gemini-3-flash-preview", "gemini-4-neon"]:
        await check(model)


if __name__ == "__main__":
    asyncio.run(main())
