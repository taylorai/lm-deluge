"""System messages: all of them are sent, and each can carry its own cache breakpoint."""

import asyncio
import os

from lm_deluge import Conversation
from lm_deluge.api_requests.anthropic import _build_anthropic_request
from lm_deluge.api_requests.bedrock import _build_anthropic_bedrock_request
from lm_deluge.api_requests.context import RequestContext
from lm_deluge.config import SamplingParams
from lm_deluge.models import APIModel
from lm_deluge.prompt import Message

os.environ.setdefault("AWS_BEDROCK_API_KEY", "test-key-not-real")
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-not-real")

BASE = "You are a careful assistant."
VARIABLE = "The user practices in Ohio. Current date: December 15, 2026."


def split_prompt() -> Conversation:
    return (
        Conversation()
        .system(BASE, cache="1h")
        .system(VARIABLE)
        .user("first question")
        .ai("first answer")
        .user("second question")
    )


def context(model_name, prompt, cache=None, cache_ttl=None):
    return RequestContext(
        task_id=0,
        model_name=model_name,
        prompt=prompt,
        sampling_params=SamplingParams(max_new_tokens=64),
        cache=cache,
        cache_ttl=cache_ttl,
    )


def test_one_plain_system_prompt_is_still_a_string():
    # Unchanged bytes for existing callers, so their caches keep matching.
    system, _ = Conversation().system(BASE).user("hi").to_anthropic()
    assert system == BASE


def test_a_second_system_message_is_sent_not_dropped():
    # Without breakpoints, system messages go as one string (some compatible
    # providers read separate system blocks unreliably).
    system, _ = Conversation().system(BASE).system(VARIABLE).user("hi").to_anthropic()
    assert system == f"{BASE}\n\n{VARIABLE}"


def test_compatible_providers_get_one_string_and_no_system_breakpoint():
    system, _ = split_prompt().to_anthropic(system_breakpoints=False)
    assert system == f"{BASE}\n\n{VARIABLE}"
    model = APIModel.from_registry("glm-4.7-flash")
    os.environ.setdefault(model.api_key_env_var, "test-key-not-real")
    body, _ = _build_anthropic_request(model, context("glm-4.7-flash", split_prompt()))
    assert body["system"] == f"{BASE}\n\n{VARIABLE}"


def test_a_cached_system_message_gets_its_own_breakpoint_and_lifetime():
    system, messages = split_prompt().to_anthropic(cache_pattern="last_2_user_messages")
    assert system == [
        {
            "type": "text",
            "text": BASE,
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        },
        {"type": "text", "text": VARIABLE},
    ]
    # The conversation's breakpoints stay 5-minute ones (no ttl), after the
    # 1-hour one, as Claude requires.
    marked = [
        block["cache_control"]
        for message in messages
        for block in message["content"]
        if "cache_control" in block
    ]
    assert marked == [{"type": "ephemeral"}, {"type": "ephemeral"}]


def test_system_and_tools_marks_the_end_of_the_system_prompt():
    joined, _ = (
        Conversation()
        .system(BASE)
        .system(VARIABLE)
        .user("hi")
        .to_anthropic(cache_pattern="system_and_tools")
    )
    assert joined == [
        {
            "type": "text",
            "text": f"{BASE}\n\n{VARIABLE}",
            "cache_control": {"type": "ephemeral"},
        }
    ]
    split, _ = split_prompt().to_anthropic(cache_pattern="system_and_tools")
    assert isinstance(split, list)
    assert split[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert split[1]["cache_control"] == {"type": "ephemeral"}


async def test_request_bodies_keep_the_system_lifetime_over_the_client_ttl():
    # A client-wide TTL fills breakpoints that don't set one; it doesn't
    # override the system message's own.
    model = APIModel.from_registry("claude-opus-5.5")
    body, _ = _build_anthropic_request(
        model, context("claude-opus-5.5", split_prompt(), "last_2_user_messages", "5m")
    )
    assert body["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert "cache_control" not in body["system"][1]
    bedrock = APIModel.from_registry("claude-5.5-opus-bedrock-global")
    bedrock_body, *_ = await _build_anthropic_bedrock_request(
        bedrock,
        context(
            "claude-5.5-opus-bedrock-global", split_prompt(), "last_2_user_messages"
        ),
    )
    assert bedrock_body["system"] == body["system"]


def test_single_system_field_providers_get_every_system_message():
    prompt = Conversation().system(BASE, cache="1h").system(VARIABLE).user("hi")
    gemini_system, _ = prompt.to_gemini()
    assert gemini_system == f"{BASE}\n\n{VARIABLE}"
    nova_system, _ = prompt.to_nova()
    assert nova_system == [{"text": BASE}, {"text": VARIABLE}]


def test_the_cache_marker_survives_a_log_round_trip():
    restored = Message.from_log(Message.system(BASE, cache="1h").to_log())
    system, _ = Conversation([restored]).user("hi").to_anthropic()
    assert system == [
        {
            "type": "text",
            "text": BASE,
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        }
    ]


async def main():
    test_one_plain_system_prompt_is_still_a_string()
    test_a_second_system_message_is_sent_not_dropped()
    test_a_cached_system_message_gets_its_own_breakpoint_and_lifetime()
    test_compatible_providers_get_one_string_and_no_system_breakpoint()
    test_system_and_tools_marks_the_end_of_the_system_prompt()
    await test_request_bodies_keep_the_system_lifetime_over_the_client_ttl()
    test_single_system_field_providers_get_every_system_message()
    test_the_cache_marker_survives_a_log_round_trip()
    print("System message cache tests passed")


if __name__ == "__main__":
    asyncio.run(main())
