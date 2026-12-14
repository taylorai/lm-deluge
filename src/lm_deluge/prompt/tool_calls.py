import json
import re
from dataclasses import dataclass, field
from typing import TypedDict

import xxhash

from .image import Image
from .signatures import (
    ThoughtSignatureLike,
    normalize_signature,
    signature_for_provider,
)
from .text import Text


class ContainerFile(TypedDict):
    """
    Metadata for a file created by Anthropic code execution or skills.

    These files are stored in Anthropic's Files API and can be downloaded
    using the file_id.
    """

    file_id: str | None
    filename: str
    media_type: str | None


def canonical_arguments(value):
    """``value`` with every object's keys sorted, recursively.

    A request is the same prompt only if its bytes are the same, and provider
    prompt caches match on bytes. Tool-call arguments come back from the model
    in whatever key order it chose, and stores such as Postgres ``jsonb``
    reorder keys, so a conversation rebuilt from a log would otherwise differ
    from the one first sent and miss the cache. Emitting arguments in sorted
    order makes their bytes depend only on their content.
    """
    if isinstance(value, dict):
        # By string form: JSON keys are strings, and a dict built in Python
        # may mix key types, which can't be compared directly.
        return {key: canonical_arguments(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [canonical_arguments(item) for item in value]
    return value


@dataclass(slots=True)
class ToolCall:
    id: str  # unique identifier
    name: str  # function name
    arguments: dict  # parsed arguments
    type: str = field(init=False, default="tool_call")
    # built-in tool handling
    built_in: bool = False
    built_in_type: str | None = None
    extra_body: dict | None = None
    # for gemini 3 - thought signatures to maintain reasoning context
    thought_signature: ThoughtSignatureLike | None = None

    def __post_init__(self) -> None:
        self.thought_signature = normalize_signature(self.thought_signature)

    @property
    def fingerprint(self) -> str:
        return xxhash.xxh64(
            f"{self.id}:{self.name}:{json.dumps(self.arguments, sort_keys=True)}".encode()
        ).hexdigest()

    # ── provider-specific emission ────────────────────────────────────────────
    # Arguments are emitted in canonical (sorted-key) order; see
    # canonical_arguments. OpenAI Responses replays the original argument
    # string when it has one.
    def oa_chat(self) -> dict:  # OpenAI Chat Completions
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(canonical_arguments(self.arguments)),
            },
        }

    def oa_resp(self) -> dict:  # OpenAI Responses
        arguments_json = None
        item_id = None
        if isinstance(self.extra_body, dict):
            arguments_json = self.extra_body.get("arguments_json")
            item_id = self.extra_body.get("item_id")

        result: dict = {
            "type": "function_call",
            "call_id": self.id,
            "name": self.name,
            "arguments": arguments_json
            or json.dumps(canonical_arguments(self.arguments)),
        }
        if item_id:
            result["id"] = item_id
        return result

    def anthropic(self) -> dict:  # Anthropic Messages
        return {
            "type": "tool_use",
            "id": self.id,
            "name": self.name,
            "input": canonical_arguments(self.arguments),
        }

    def gemini(self) -> dict:
        result = {
            "functionCall": {
                "name": self.name,
                "args": canonical_arguments(self.arguments),
            }
        }
        signature = signature_for_provider(self.thought_signature, "gemini")
        if signature is not None:
            result["thoughtSignature"] = signature  # type: ignore
        return result

    def mistral(self) -> dict:
        return {
            "type": "tool_call",
            "id": self.id,
            "function": {
                "name": self.name,
                "arguments": json.dumps(canonical_arguments(self.arguments)),
            },
        }

    def nova(self) -> dict:
        return {
            "toolUse": {
                "toolUseId": self.id,
                "name": self.name,
                "input": canonical_arguments(self.arguments),
            }
        }


ToolResultPart = Text | Image


class ToolExecutionError(str):
    """String-compatible execution failure carried by execute_tool_calls tuples."""

    is_error = True


@dataclass(slots=True)
class ToolResult:
    tool_call_id: str  # references the ToolCall.id
    # tool execution result - can be string or list for images
    result: str | dict | list[ToolResultPart]
    type: str = field(init=False, default="tool_result")
    # NEW! instead of specific carve-out for computer use,
    # need to handle all built-ins for OpenAI
    built_in: bool = False
    built_in_type: str | None = None
    # Files created by code execution / skills (Anthropic only)
    files: list[ContainerFile] | None = None
    is_error: bool = False

    def __post_init__(self) -> None:
        # Preserve error metadata through the existing (call_id, result) helpers.
        self.is_error = self.is_error or bool(getattr(self.result, "is_error", False))

    def _error_text(self, text: str) -> str:
        # OpenAI and Mistral have no tool-result error flag.
        if self.is_error and not re.match(
            r"\s*(?:error|exception|failed|failure)\b", text, re.IGNORECASE
        ):
            return f"Error: {text}"
        return text

    @property
    def fingerprint(self) -> str:
        if isinstance(self.result, str):
            result_str = self.result
        elif isinstance(self.result, dict):
            result_str = json.dumps(self.result, sort_keys=True)
        elif isinstance(self.result, list):
            result_str = json.dumps([part.fingerprint for part in self.result])
        else:
            raise ValueError("unsupported self.result type")
        error_suffix = ":is_error" if self.is_error else ""
        return xxhash.xxh64(
            f"{self.tool_call_id}:{result_str}{error_suffix}".encode()
        ).hexdigest()

    # ── provider-specific emission ────────────────────────────────────────────
    def get_images(self) -> list[Image]:
        # for openai, we can't include images in tool result, so we have to
        # include them in the next user message
        if isinstance(self.result, (str, dict)):
            return []
        elif isinstance(self.result, list):
            images = []
            for block in self.result:
                if isinstance(block, Image):
                    images.append(block)
            return images
        else:
            raise ValueError("unexpected tool result type")

    def oa_chat(
        self,
    ) -> dict:  # OpenAI Chat Completions - tool results are separate messages
        # print("serializing toolresult with oa_chat...")
        # print("typeof self.result:", type(self.result))
        if isinstance(self.result, (str, dict)):
            return {
                "role": "tool",
                "tool_call_id": self.tool_call_id,
                "content": self._error_text(
                    self.result
                    if isinstance(self.result, str)
                    else json.dumps(self.result)
                ),
            }
        elif isinstance(self.result, list):
            # OpenAI only accepts strings! this is a painful limitation
            image_idx = 0
            text_result = ""
            for block in self.result:
                if isinstance(block, Text):
                    text_result += block.text
                    text_result += "\n\n---\n\n"
                else:
                    image_idx += 1
                    text_result += f"[Image {image_idx} in following user message]"
                    text_result += "\n\n---\n\n"

            return {
                "role": "tool",
                "tool_call_id": self.tool_call_id,
                "content": self._error_text(text_result),
            }
        else:
            raise ValueError("result type not supported")

    def oa_resp(self) -> dict:  # OpenAI Responses
        # if normal (not built-in) just return the regular output
        if not self.built_in:
            if isinstance(self.result, str):
                output: str | list[dict] = self.result
            elif isinstance(self.result, list):
                # OpenAI Responses API now supports array of content blocks
                # Each block can be text or image - use same format as regular inputs
                output = [block.oa_resp() for block in self.result]
            else:
                # dict case
                output = json.dumps(self.result)
            if isinstance(output, str):
                output = self._error_text(output)
            elif self.is_error:
                output = [block.copy() for block in output]
                if output and output[0].get("type") == "input_text":
                    output[0]["text"] = self._error_text(output[0]["text"])
                else:
                    output.insert(0, {"type": "input_text", "text": "Error: "})
            return {
                "type": "function_call_output",
                "call_id": self.tool_call_id,
                "output": output,
            }

        # if it's a built-in, OpenAI expects special type for each
        else:
            assert isinstance(self.result, dict)
            output_data = self.result.copy()
            result = {
                "type": self.built_in_type,
                "call_id": self.tool_call_id,
            }
            if self.built_in_type == "computer_call":
                # OpenAI expects "computer_call_output" for the result type
                result["type"] = "computer_call_output"
                result["output"] = output_data.get("output", {})
                if "acknowledged_safety_checks" in output_data:
                    result["acknowledged_safety_checks"] = output_data[
                        "acknowledged_safety_checks"
                    ]
            elif self.built_in_type == "image_generation_call":
                raise NotImplementedError(
                    "implement image generation call handling in tool result"
                )
            elif self.built_in_type == "web_search_call":
                pass

            return result

    def anthropic(self) -> dict:  # Anthropic Messages
        # Anthropic provides a native error flag, preserving content verbatim.
        content = (
            [part.anthropic() for part in self.result]
            if isinstance(self.result, list)
            else json.dumps(self.result)
            if isinstance(self.result, dict)
            else self.result
        )
        result = {
            "type": "tool_result",
            "tool_use_id": self.tool_call_id,
            "content": content,
        }
        if self.is_error:
            result["is_error"] = True
        return result

    def gemini(self) -> dict:
        # Build the function response
        func_response: dict = {
            # Conversation.to_gemini resolves the call ID to its function name.
            "name": self.tool_call_id,
        }

        # Handle different result types
        if isinstance(self.result, str):
            func_response["response"] = {"result": self.result}
        elif isinstance(self.result, dict):
            # Check for Gemini computer use format with inline screenshot
            if self.built_in_type == "gemini_computer_use":
                # Gemini CU expects response dict with optional inline_data parts
                func_response["response"] = self.result.get("response", {})
                # Include inline data (screenshot) if present
                if "inline_data" in self.result:
                    func_response["parts"] = [
                        {
                            "inlineData": {
                                "mimeType": self.result["inline_data"].get(
                                    "mime_type", "image/png"
                                ),
                                "data": self.result["inline_data"]["data"],
                            }
                        }
                    ]
            else:
                func_response["response"] = self.result
        elif isinstance(self.result, list):
            text_blocks = []
            media_parts = []
            for block in self.result:
                if isinstance(block, Text):
                    text_blocks.append(block.text)
                elif isinstance(block, Image):
                    media_parts.append(block.gemini())
                elif isinstance(block, dict):
                    # Also accept raw MCP blocks from custom tool runners.
                    if block.get("type") == "text":
                        text_blocks.append(str(block.get("text", "")))
                    elif block.get("type") == "image" and "data" in block:
                        media_parts.append(
                            {
                                "inlineData": {
                                    "mimeType": block.get("mimeType", "image/png"),
                                    "data": block["data"],
                                }
                            }
                        )
                    elif "inlineData" in block or "fileData" in block:
                        media_parts.append(block)
                    else:
                        text_blocks.append(json.dumps(block, default=str))
                else:
                    text_blocks.append(json.dumps(block, default=str))
            func_response["response"] = {"result": "\n\n---\n\n".join(text_blocks)}
            if media_parts:
                func_response["parts"] = media_parts
        else:
            func_response["response"] = {"result": str(self.result)}

        if self.is_error:
            # Gemini documents an error key within the function response object.
            func_response["response"] = {"error": func_response["response"]}
        return {"functionResponse": func_response}

    def mistral(self) -> dict:
        return {
            "type": "tool_result",
            "tool_call_id": self.tool_call_id,
            "content": self.oa_chat()["content"],
        }

    def nova(self) -> dict:
        # Build content based on result type
        if isinstance(self.result, str):
            content = [{"text": self.result}]
        elif isinstance(self.result, list):
            content = []
            for part in self.result:
                if isinstance(part, Text):
                    content.append({"text": part.text})
                elif isinstance(part, Image):
                    content.append(part.nova())
                else:
                    content.append({"text": str(part)})
        else:
            content = [{"json": self.result}]

        return {
            "toolResult": {
                "toolUseId": self.tool_call_id,
                "content": content,
                "status": "error"
                if self.is_error
                else "success",  # Bedrock native flag
            }
        }
