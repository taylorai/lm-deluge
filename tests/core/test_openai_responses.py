#!/usr/bin/env python3

import asyncio
import os

from lm_deluge import LLMClient
from lm_deluge.tool.builtin.openai import computer_use_openai


async def test_openai_responses_basic():
    """Test basic text generation with OpenAI Responses API"""
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY not set, skipping test")
        return

    # Test with a regular GPT model using responses API
    try:
        # Use a model with responses API enabled
        client = LLMClient("gpt-4.1-mini", use_responses_api=True)
        results = await client.process_prompts_async(
            ["Hello, please say 'Hi there!' back"],
        )
        print("got results")

        if results and len(results) > 0:
            result = results[0]
            assert result
            if result.is_error:
                print(f"Error: {result.error_message}")
                return False

            completion = result.completion
            print(f"Completion: {completion}")

            if completion and "hi there" in completion.lower():
                print("✓ Basic OpenAI Responses API test passed")
                return True
            else:
                print(f"✗ Unexpected completion: {completion}")
                return False
        else:
            print("✗ No results returned")
            return False

    except Exception as e:
        print(f"✗ Exception during test: {e}")
        return False


async def test_openai_computer_use_validation():
    """Test computer use validation logic"""
    try:
        # Test that computer use with wrong model raises error
        client = LLMClient("gpt-4.1-mini", use_responses_api=True)

        results = await client.process_prompts_async(
            prompts=["Take a screenshot"],
            tools=[computer_use_openai()],
        )

        if results and len(results) > 0:
            result = results[0]
            if result and result.is_error:
                if "does not support computer use" in str(result.error_message):
                    print(
                        "✓ Computer use validation test passed (above failure is expected!)"
                    )
                    return True
                else:
                    print(f"✗ Unexpected error: {result.error_message}")
                    return False
            else:
                print("✗ Expected error for computer use with non-computer model")
                return False
        else:
            print("✗ No results returned")
            return False

    except ValueError as e:
        # The validation now raises ValueError before making the API call
        if "does not support computer use" in str(e):
            print(
                "✓ Computer use validation test passed (ValueError raised as expected)"
            )
            return True
        else:
            print(f"✗ Unexpected ValueError: {e}")
            return False
    except Exception as e:
        print(f"✗ Computer use validation test failed: {e}")
        return False


async def main():
    print("Testing OpenAI Responses API implementation...")

    # Test basic functionality
    success2 = await test_openai_responses_basic()

    # Test computer use validation
    success3 = await test_openai_computer_use_validation()

    if success2 and success3:
        print("\n✓ All tests passed!")
    else:
        print("\n✗ Some tests failed")


if __name__ == "__main__":
    asyncio.run(main())
