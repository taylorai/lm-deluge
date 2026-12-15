"""System messages: all of them are sent, and each can carry its own cache breakpoint."""

import asyncio
import json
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


def _body(model_name, prompt, cache=None, cache_ttl=None):
    model = APIModel.from_registry(model_name)
    body, _ = _build_anthropic_request(
        model, context(model_name, prompt, cache, cache_ttl)
    )
    return body


async def _rejects(prompt, cache=None, cache_ttl=None, says=""):
    async def bedrock():
        await _build_anthropic_bedrock_request(
            APIModel.from_registry("claude-5.5-opus-bedrock-global"),
            context("claude-5.5-opus-bedrock-global", prompt, cache, cache_ttl),
        )

    async def anthropic():
        _body("claude-opus-5.5", prompt, cache, cache_ttl)

    for build in (anthropic, bedrock):
        try:
            await build()
        except ValueError as exc:
            assert says in str(exc), exc
        else:
            raise AssertionError(f"{build.__name__} should have refused the request")


def long_conversation(**system_cache):
    # Two marked system messages and four user turns.
    conversation = (
        Conversation().system(BASE, **system_cache).system(VARIABLE, **system_cache)
    )
    for turn in range(4):
        conversation.user(f"question {turn}")
        conversation.ai(f"answer {turn}")
    return conversation.user("last question")


async def test_four_breakpoints_pass_and_a_fifth_is_refused():
    # Claude allows four: two system markers plus the last two user messages.
    body = _body(
        "claude-opus-5.5", long_conversation(cache="1h"), "last_2_user_messages"
    )
    assert len(json.dumps(body).split('"cache_control"')) - 1 == 4
    await _rejects(
        long_conversation(cache="1h"), "last_3_user_messages", says="5 prompt-cache"
    )


async def test_a_1h_breakpoint_after_a_5m_one_is_refused():
    # A 5-minute system marker, then message breakpoints made 1-hour by the
    # client TTL: Claude requires the longer lifetime first.
    prompt = Conversation().system(BASE, cache="5m").system(VARIABLE).user("hi")
    await _rejects(prompt, "last_user_message", "1h", says="1-hour")
    # The intended setup passes: 1-hour system, 5-minute conversation.
    _body("claude-opus-5.5", split_prompt(), "last_2_user_messages")


def test_an_unknown_marker_value_is_ignored():
    # extra can come from a stored log; only Claude's lifetimes count.
    message = Message.system(BASE)
    message.extra = {"cache": "forever"}
    system, _ = Conversation([message]).user("hi").to_anthropic()
    assert system == BASE


async def main():
    test_one_plain_system_prompt_is_still_a_string()
    test_a_second_system_message_is_sent_not_dropped()
    test_a_cached_system_message_gets_its_own_breakpoint_and_lifetime()
    test_compatible_providers_get_one_string_and_no_system_breakpoint()
    test_system_and_tools_marks_the_end_of_the_system_prompt()
    await test_request_bodies_keep_the_system_lifetime_over_the_client_ttl()
    test_single_system_field_providers_get_every_system_message()
    test_the_cache_marker_survives_a_log_round_trip()
    await test_four_breakpoints_pass_and_a_fifth_is_refused()
    await test_a_1h_breakpoint_after_a_5m_one_is_refused()
    test_an_unknown_marker_value_is_ignored()
    print("System message cache tests passed")


if __name__ == "__main__":
    asyncio.run(main())
