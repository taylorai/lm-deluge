"""Live check: every system message reaches the model, on every request path.

bop run lm-deluge -- .venv/bin/python tests/one_off/test_multiple_system_messages_live.py [model ...]

Two system messages in a row, each holding one code word (the first with a
1-hour cache marker, which non-Claude providers must ignore). The model must
repeat both.
"""

import asyncio
import sys

from lm_deluge import Conversation, LLMClient

# (model, use_responses_api)
MODELS = [
    ("claude-opus-5.5", False),
    ("claude-5.5-opus-bedrock-global", False),
    ("gpt-6-luna", True),
    ("gpt-6-luna", False),
    ("gpt-6-luna-bedrock", True),
    ("gpt-6-luna-bedrock", False),
    ("gemini-3.8-flash", False),
    ("gemini-3.8-flash-vertex", False),
    ("nova-micro", False),
    ("mistral-medium", False),
    ("deepseek-chat", False),
    ("glm-4.7-flash", False),
    ("llama-3.3-70b-groq", False),
    ("kimi-k2.6", False),
    ("minimax-m2.1", False),
]


async def check(model: str, responses: bool) -> str:
    client = LLMClient(
        model,
        max_new_tokens=400,
        use_responses_api=responses,
        progress="manual",
        max_attempts=2,
    )
    conversation = (
        Conversation()
        .system("The first code word is PINEAPPLE.", cache="1h")
        .system("The second code word is SAPPHIRE.")
        .user("What are the two code words? Reply with just the two words.")
    )
    _, response = await client.run_agent_loop(conversation, max_rounds=1)
    assert not response.is_error, response.error_message
    reply = (response.completion or "").upper()
    assert "PINEAPPLE" in reply and "SAPPHIRE" in reply, reply
    return reply.strip()[:60]


async def main():
    wanted = sys.argv[1:]
    failures = []
    for model, responses in MODELS:
        if wanted and model not in wanted:
            continue
        label = f"{model}{' (responses)' if responses else ''}"
        try:
            print(f"PASS {label}: {await check(model, responses)}", flush=True)
        except Exception as exc:
            failures.append(label)
            print(f"FAIL {label}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
    if failures:
        raise SystemExit(f"failed: {failures}")


if __name__ == "__main__":
    asyncio.run(main())
