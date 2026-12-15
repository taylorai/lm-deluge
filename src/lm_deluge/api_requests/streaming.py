"""Provider stream assembly and dependency-free SSE/AWS event-stream decoding."""

import base64
import copy
import json
import struct
import zlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

from aiohttp import ClientResponse

from ..warnings import maybe_warn

if TYPE_CHECKING:
    from .context import RequestContext


@dataclass(frozen=True)
class TextDeltaEvent:
    """One piece of a streamed round.

    - ``text``: visible response text.
    - ``reset``: discard everything this round streamed so far (a retry or
      fallback is starting over).
    - ``thinking``: reasoning text the provider returns while the model thinks.
      This is a provider-written summary (Claude, OpenAI Responses, Gemini) or
      the raw reasoning of models that expose it (Chat Completions
      ``reasoning_content``/``reasoning``). When a new reasoning block or
      summary part starts after earlier thinking in the round, its first event
      begins with a blank line.
    - ``tool_call``: the model has started a tool call; ``tool_name`` and
      ``tool_call_id`` are set and ``text`` is empty. The arguments arrive with
      the round's message.

    ``on_stream_event`` receives every kind; ``on_text_delta`` receives only
    ``text`` and ``reset``. Both can be passed.
    Round numbers are zero-based, matching on_round_complete. Model is the
    lm-deluge registry name of the attempt producing the event. ``task_id`` is
    the agent loop's task id, the same for every round and retry of one loop.
    """

    kind: Literal["text", "reset", "thinking", "tool_call"]
    round: int
    model: str
    text: str = ""
    tool_name: str = ""
    tool_call_id: str = ""
    # The request's task id: tells apart the loops of one batch
    # (process_agent_loops_async), which share a callback.
    task_id: int | None = None


StreamEvent = TextDeltaEvent
TextDeltaCallback = Callable[[TextDeltaEvent], Awaitable[None]]
StreamEventCallback = TextDeltaCallback

# What an assembler's feed() reports: ("text" | "thinking", text) or
# ("tool_call", (name, id)).
StreamDelta = tuple[str, "str | tuple[str, str]"]


def text_only(callback: TextDeltaCallback) -> TextDeltaCallback:
    """Wrap an on_text_delta callback so it sees only text and reset events."""

    async def forward(event: TextDeltaEvent) -> None:
        if event.kind in ("text", "reset"):
            await callback(event)

    return forward


def resolve_stream_callback(
    on_text_delta: TextDeltaCallback | None,
    on_stream_event: StreamEventCallback | None,
) -> TextDeltaCallback | None:
    """The one callback requests stream to: every event kind."""
    if on_text_delta is None:
        return on_stream_event
    text_callback = text_only(on_text_delta)
    if on_stream_event is None:
        return text_callback
    maybe_warn("WARN_BOTH_STREAM_CALLBACKS")
    stream_callback = on_stream_event

    async def both(event: TextDeltaEvent) -> None:
        await text_callback(event)
        await stream_callback(event)

    return both


class TextDeltaCallbackError(Exception):
    """Wraps an exception raised by on_text_delta so it isn't retried."""

    def __init__(self, original: BaseException):
        super().__init__(str(original))
        self.original = original


async def emit_text_delta(context: "RequestContext", event: TextDeltaEvent) -> None:
    assert context.on_text_delta is not None
    try:
        await context.on_text_delta(event)
    except Exception as exc:
        raise TextDeltaCallbackError(exc) from exc


async def emit_deltas(context: "RequestContext", deltas: list[StreamDelta]) -> None:
    """Send what one stream event produced to the context's callback."""
    if context.on_text_delta is None:
        return
    for kind, value in deltas:
        if kind == "tool_call":
            assert isinstance(value, tuple)
            name, call_id = value
            event = TextDeltaEvent(
                "tool_call",
                context.stream_round,
                context.model_name,
                tool_name=name,
                tool_call_id=call_id,
                task_id=context.task_id,
            )
        else:
            assert isinstance(value, str)
            if not value:
                continue
            event = TextDeltaEvent(
                cast(Literal["text", "thinking"], kind),
                context.stream_round,
                context.model_name,
                value,
                task_id=context.task_id,
            )
        await emit_text_delta(context, event)


class _ThinkingJoiner:
    """Start a new reasoning block's text with a blank line after earlier thinking."""

    def __init__(self):
        self.seen = False
        self.block: object = None

    def text(self, block: object, text: str) -> StreamDelta | None:
        if not text:
            return None
        if self.seen and block != self.block:
            text = "\n\n" + text
        self.seen = True
        self.block = block
        return ("thinking", text)


def apply_cache_ttl(body: dict, ttl: str | None) -> None:
    """Apply the client TTL to Anthropic cache breakpoints that don't set one
    (a system message's own ``cache`` lifetime wins)."""
    if ttl is None:
        return

    def update(block):
        control = block.get("cache_control") if isinstance(block, dict) else None
        if isinstance(control, dict) and "ttl" not in control:
            block["cache_control"] = {**control, "ttl": ttl}

    update(body)
    for tool in body.get("tools", []):
        update(tool)
    system = body.get("system", [])
    if isinstance(system, list):
        for block in system:
            update(block)
    for message in body.get("messages", []):
        content = message.get("content", [])
        if isinstance(content, list):
            for block in content:
                update(block)


MAX_CACHE_BREAKPOINTS = 4


def check_cache_breakpoints(body: dict) -> None:
    """Reject a Claude request whose cache breakpoints Claude would refuse.

    Claude allows four breakpoints and needs every 1-hour one before any
    5-minute one, in prompt order: tools, system, messages, then the automatic
    breakpoint (top-level ``cache_control``), which goes on the last block.
    Combining a ``cache`` pattern, system ``cache`` markers and ``cache_ttl``
    can break either rule; the provider's 400 would only send the request on
    to fallback models, so this fails first and says why.
    """
    lifetimes: list[str] = []

    def collect(block):
        control = block.get("cache_control") if isinstance(block, dict) else None
        if isinstance(control, dict):
            lifetimes.append(control.get("ttl", "5m"))

    for tool in body.get("tools") or []:
        collect(tool)
    system = body.get("system")
    if isinstance(system, list):
        for block in system:
            collect(block)
    for message in body.get("messages") or []:
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                collect(block)
    collect(body)
    if len(lifetimes) > MAX_CACHE_BREAKPOINTS:
        raise ValueError(
            f"This request has {len(lifetimes)} prompt-cache breakpoints; Claude "
            f"allows {MAX_CACHE_BREAKPOINTS}. Use fewer system cache markers or a "
            "cache pattern that marks fewer messages."
        )
    first_short = lifetimes.index("5m") if "5m" in lifetimes else len(lifetimes)
    if "1h" in lifetimes[first_short:]:
        raise ValueError(
            "A 1-hour prompt-cache breakpoint comes after a 5-minute one, which "
            f"Claude rejects (breakpoints in prompt order: {', '.join(lifetimes)}). "
            "Give earlier breakpoints the longer lifetime: e.g. mark the fixed "
            "system message cache='1h' and leave cache_ttl unset."
        )


class EventStreamDecoder:
    """Decode AWS frames across arbitrary network chunk boundaries, checking CRCs."""

    def __init__(self):
        self.buffer = bytearray()

    def feed(self, chunk: bytes) -> list[tuple[dict, bytes]]:
        self.buffer.extend(chunk)
        frames = []
        while len(self.buffer) >= 12:
            total, headers_length, prelude_crc = struct.unpack("!III", self.buffer[:12])
            if zlib.crc32(self.buffer[:8]) != prelude_crc:
                raise ValueError("AWS event-stream prelude CRC mismatch")
            if total < 16 or total > 16 * 1024 * 1024 or headers_length > total - 16:
                raise ValueError("Invalid AWS event-stream frame length")
            if len(self.buffer) < total:
                break
            frame = bytes(self.buffer[:total])
            del self.buffer[:total]
            if zlib.crc32(frame[:-4]) != struct.unpack("!I", frame[-4:])[0]:
                raise ValueError("AWS event-stream message CRC mismatch")
            headers = {}
            offset = 12
            end = offset + headers_length
            while offset < end:
                name_length = frame[offset]
                offset += 1
                name = frame[offset : offset + name_length].decode()
                offset += name_length
                if offset >= end:
                    raise ValueError("Truncated AWS event-stream header")
                kind = frame[offset]
                offset += 1
                if kind in (0, 1):
                    value = kind == 0
                elif kind in (6, 7):
                    length = struct.unpack("!H", frame[offset : offset + 2])[0]
                    offset += 2
                    value = frame[offset : offset + length]
                    offset += length
                    if kind == 7:
                        value = value.decode()
                elif kind in (2, 3, 4, 5, 8, 9):
                    length = {2: 1, 3: 2, 4: 4, 5: 8, 8: 8, 9: 16}[kind]
                    value = frame[offset : offset + length]
                    offset += length
                else:
                    raise ValueError("Invalid AWS event-stream header type")
                if offset > end:
                    raise ValueError("Truncated AWS event-stream header value")
                headers[name] = value
            frames.append((headers, frame[end:-4]))
        return frames

    def finish(self):
        if self.buffer:
            raise ValueError("Truncated AWS event-stream frame")


class AnthropicStreamAssembler:
    """Reconstruct the ordinary Messages response, retaining signed thinking."""

    def __init__(self):
        self.message: dict = {}
        self.blocks: dict[int, dict] = {}
        self.inputs: dict[int, str] = {}
        self.stopped = False
        self.thinking = _ThinkingJoiner()

    def feed(self, event: dict) -> list[StreamDelta]:
        kind = event.get("type")
        if kind == "message_start":
            self.message = copy.deepcopy(event["message"])
        elif kind == "content_block_start":
            block = copy.deepcopy(event["content_block"])
            self.blocks[event["index"]] = block
            if block.get("type") in {"tool_use", "server_tool_use", "mcp_tool_use"}:
                return [
                    (
                        "tool_call",
                        (str(block.get("name", "")), str(block.get("id", ""))),
                    )
                ]
        elif kind == "content_block_delta":
            index = event["index"]
            delta = event["delta"]
            block = self.blocks[index]
            delta_type = delta["type"]
            field = {
                "text_delta": "text",
                "thinking_delta": "thinking",
                "signature_delta": "signature",
            }.get(delta_type)
            if field:
                block[field] = block.get(field, "") + delta[field]
            elif delta_type == "input_json_delta":
                self.inputs[index] = self.inputs.get(index, "") + delta["partial_json"]
            elif delta_type == "citations_delta":
                block.setdefault("citations", []).append(delta["citation"])
            if delta_type == "text_delta":
                return [("text", delta["text"])]
            if delta_type == "thinking_delta":
                thinking = self.thinking.text(index, delta["thinking"])
                return [thinking] if thinking else []
        elif kind == "content_block_stop":
            index = event["index"]
            if index in self.inputs:
                # No-argument tools stream only empty partial_json fragments.
                raw_input = self.inputs.pop(index)
                if raw_input.strip():
                    self.blocks[index]["input"] = json.loads(raw_input)
                else:
                    self.blocks[index].setdefault("input", {})
        elif kind == "message_delta":
            self.message.update(event.get("delta", {}))
            self.message.setdefault("usage", {}).update(event.get("usage", {}))
        elif kind == "message_stop":
            self.stopped = True
        return []

    def finish(self) -> dict:
        if not self.stopped or not self.message or self.inputs:
            raise ValueError("Incomplete Anthropic stream")
        self.message["content"] = [self.blocks[i] for i in sorted(self.blocks)]
        return self.message


class _JSONResponse:
    """Present assembled JSON to the existing provider response/error parser."""

    def __init__(self, response: ClientResponse, data: dict, status: int | None = None):
        self.status = response.status if status is None else status
        self.headers = response.headers.copy()
        self.headers["Content-Type"] = "application/json"
        self.data = data

    async def json(self):
        return self.data

    async def text(self):
        return json.dumps(self.data)


async def read_anthropic_stream(
    response: ClientResponse, context: "RequestContext", *, bedrock: bool = False
) -> ClientResponse:
    assembler = AnthropicStreamAssembler()

    async def consume(event):
        if event.get("type") == "error":
            error = event.get("error", {})
            status = {
                "overloaded_error": 529,
                "rate_limit_error": 429,
                "authentication_error": 401,
                "invalid_request_error": 400,
            }.get(error.get("type"), 500)
            return cast(ClientResponse, _JSONResponse(response, event, status))
        await emit_deltas(context, assembler.feed(event))
        return None

    if bedrock:
        decoder = EventStreamDecoder()
        async for chunk in response.content.iter_any():
            for headers, payload in decoder.feed(chunk):
                data = json.loads(payload)
                event_type = headers.get(":event-type", "")
                if headers.get(":message-type") in {
                    "exception",
                    "error",
                } or event_type.endswith("Exception"):
                    status = {
                        "throttlingException": 429,
                        "serviceUnavailableException": 503,
                        "validationException": 400,
                        "modelTimeoutException": 408,
                    }.get(event_type, data.get("originalStatusCode", 500))
                    return cast(ClientResponse, _JSONResponse(response, data, status))
                event = json.loads(base64.b64decode(data["bytes"]))
                error = await consume(event)
                if error is not None:
                    return error
        decoder.finish()
    else:
        async for payload in iter_sse(response):
            error = await consume(json.loads(payload))
            if error is not None:
                return error
    return cast(ClientResponse, _JSONResponse(response, assembler.finish()))


async def iter_sse(response: ClientResponse):
    """Yield SSE data across arbitrary byte, UTF-8, and CRLF boundaries."""
    buffer = bytearray()
    lines: list[str] = []
    async for chunk in response.content.iter_any():
        buffer.extend(chunk)
        while b"\n" in buffer:
            raw, _, remaining = buffer.partition(b"\n")
            buffer = bytearray(remaining)
            line = raw.rstrip(b"\r").decode("utf-8")
            if line.startswith("data:"):
                lines.append(line[5:].removeprefix(" "))
            elif not line and lines:
                yield "\n".join(lines)
                lines = []
    if buffer:
        line = buffer.rstrip(b"\r").decode("utf-8")
        if line.startswith("data:"):
            lines.append(line[5:].removeprefix(" "))
    if lines:
        yield "\n".join(lines)


class OpenAIChatStreamAssembler:
    """Reconstruct Chat Completions choices and position-indexed tool calls."""

    def __init__(self):
        self.data: dict = {}
        self.choices: dict[int, dict] = {}
        self.tools: dict[int, dict[int, dict]] = {}
        self.stopped = False
        self.thinking = _ThinkingJoiner()
        self.announced: set[int] = set()

    def _announce(self, upto: int | None = None) -> list[StreamDelta]:
        """Announce choice 0's tool calls through position ``upto`` (all if None).

        A name can arrive in fragments, so a call is announced once its
        arguments start (its name is complete then), or when the choice ends.
        """
        deltas: list[StreamDelta] = []
        for position in sorted(self.tools.get(0, {})):
            if upto is not None and position > upto:
                break
            call = self.tools[0][position]
            name = call.get("function", {}).get("name")
            if position in self.announced or not name:
                continue
            self.announced.add(position)
            deltas.append(("tool_call", (str(name), str(call.get("id") or ""))))
        return deltas

    def feed(self, event: dict) -> list[StreamDelta]:
        self.data.update(
            {
                key: value
                for key, value in event.items()
                if key not in {"choices", "object"}
            }
        )
        self.data["object"] = "chat.completion"
        deltas: list[StreamDelta] = []
        for delta_choice in event.get("choices", []):
            index = delta_choice.get("index", 0)
            choice = self.choices.setdefault(
                index, {"index": index, "message": {}, "finish_reason": None}
            )
            message = choice["message"]
            for key, value in delta_choice.get("delta", {}).items():
                if key == "tool_calls":
                    calls = self.tools.setdefault(index, {})
                    for delta_call in value or []:
                        call = calls.setdefault(delta_call["index"], {})
                        for field, fragment in delta_call.items():
                            if field == "function":
                                function = call.setdefault("function", {})
                                for name, text in fragment.items():
                                    function[name] = function.get(name, "") + text
                            elif field != "index" and fragment is not None:
                                call[field] = fragment
                        if index == 0 and call.get("function", {}).get("arguments"):
                            deltas.extend(self._announce(delta_call["index"]))
                elif isinstance(value, str) and key != "role":
                    message[key] = (message.get(key) or "") + value
                elif value is not None or key not in message:
                    message[key] = value
                if key == "content" and index == 0 and value:
                    deltas.append(("text", value))
                if (
                    key in ("reasoning_content", "reasoning")
                    and index == 0
                    and isinstance(value, str)
                ):
                    thinking = self.thinking.text(key, value)
                    if thinking:
                        deltas.append(thinking)
            if delta_choice.get("finish_reason") is not None:
                choice["finish_reason"] = delta_choice["finish_reason"]
                if index == 0:
                    deltas.extend(self._announce())
            if delta_choice.get("logprobs"):
                logprobs = choice.setdefault("logprobs", {})
                for key, value in delta_choice["logprobs"].items():
                    if isinstance(value, list):
                        logprobs.setdefault(key, []).extend(value)
                    else:
                        logprobs[key] = value
        return deltas

    def finish(self) -> dict:
        if (
            not self.stopped
            or not self.choices
            or any(choice["finish_reason"] is None for choice in self.choices.values())
        ):
            raise ValueError("Incomplete OpenAI Chat Completions stream")
        for index, calls in self.tools.items():
            self.choices[index]["message"]["tool_calls"] = [
                calls[i] for i in sorted(calls)
            ]
        self.data["choices"] = [self.choices[i] for i in sorted(self.choices)]
        return self.data


def _responses_tool_call(item: dict) -> tuple[str, str] | None:
    """The (name, id) the Responses parser gives a tool-call output item."""
    kind = item.get("type")
    if kind == "function_call":
        return str(item.get("name", "")), str(item.get("call_id", ""))
    if kind == "mcp_call":
        return str(item.get("name", "")), str(item.get("id", ""))
    if kind == "computer_call":
        return "computer_call", str(item.get("call_id", ""))
    if kind in {"web_search_call", "file_search_call", "image_generation_call"}:
        return str(kind), str(item.get("id", ""))
    return None


class OpenAIResponsesStreamAssembler:
    """Use the authoritative terminal response, retaining all reasoning payloads."""

    def __init__(self):
        self.data: dict | None = None
        self.thinking = _ThinkingJoiner()

    def feed(self, event: dict) -> list[StreamDelta]:
        kind = event.get("type")
        if kind in {"response.completed", "response.incomplete"}:
            self.data = copy.deepcopy(event["response"])
        elif kind in {"response.output_text.delta", "response.refusal.delta"}:
            return [("text", event["delta"])]
        elif kind == "response.reasoning_summary_text.delta":
            part = (event.get("item_id"), event.get("summary_index"))
            thinking = self.thinking.text(part, event.get("delta", ""))
            return [thinking] if thinking else []
        elif kind == "response.output_item.added":
            call = _responses_tool_call(event.get("item") or {})
            return [("tool_call", call)] if call else []
        return []

    def finish(self) -> dict:
        if self.data is None:
            raise ValueError("Incomplete OpenAI Responses stream")
        return self.data


class GeminiStreamAssembler:
    """Merge candidate chunks, keeping thought and signed part boundaries."""

    def __init__(self):
        self.data: dict = {}
        self.candidates: dict[int, dict] = {}
        self.thinking = _ThinkingJoiner()

    def feed(self, event: dict) -> list[StreamDelta]:
        for key, value in event.items():
            if key == "usageMetadata":
                self.data.setdefault(key, {}).update(copy.deepcopy(value))
            elif key != "candidates":
                self.data[key] = copy.deepcopy(value)
        deltas: list[StreamDelta] = []
        for chunk in event.get("candidates", []):
            index = chunk.get("index", 0)
            candidate = self.candidates.setdefault(index, {})
            candidate.update(
                {
                    key: copy.deepcopy(value)
                    for key, value in chunk.items()
                    if key != "content"
                }
            )
            if "content" not in chunk:
                continue
            content = candidate.setdefault("content", {"parts": []})
            content.update(
                {
                    key: value
                    for key, value in chunk["content"].items()
                    if key != "parts"
                }
            )
            parts = content["parts"]
            for part in chunk["content"].get("parts", []):
                if index == 0 and "text" in part and not part.get("thought"):
                    deltas.append(("text", part["text"]))
                if index == 0 and isinstance(part.get("functionCall"), dict):
                    call = part["functionCall"]
                    deltas.append(
                        (
                            "tool_call",
                            (str(call.get("name", "")), str(call.get("id") or "")),
                        )
                    )
                if (
                    parts
                    and "text" in part
                    and "text" in parts[-1]
                    and part.get("thought", False) == parts[-1].get("thought", False)
                    and "thoughtSignature" not in parts[-1]
                    and set(part) <= {"text", "thought", "thoughtSignature"}
                ):
                    parts[-1]["text"] += part["text"]
                    parts[-1].update(
                        {key: value for key, value in part.items() if key != "text"}
                    )
                elif (
                    set(part) == {"thoughtSignature"}
                    and parts
                    and "thoughtSignature" not in parts[-1]
                ):
                    parts[-1].update(part)
                else:
                    parts.append(copy.deepcopy(part))
                if index == 0 and part.get("thought") and part.get("text"):
                    # Merged or appended, the text is now in parts[-1]: a
                    # continuation shares its block, a new thought part doesn't.
                    thinking = self.thinking.text(len(parts) - 1, part["text"])
                    if thinking:
                        deltas.append(thinking)
        return deltas

    def finish(self) -> dict:
        if not self.data and not self.candidates:
            raise ValueError("Empty Gemini stream")
        if any("finishReason" not in c for c in self.candidates.values()):
            raise ValueError("Incomplete Gemini stream")
        self.data["candidates"] = [self.candidates[i] for i in sorted(self.candidates)]
        return self.data


def _stream_error(response: ClientResponse, event: dict) -> ClientResponse | None:
    """Convert provider stream failures into the ordinary HTTP error parser input."""
    if event.get("type") == "response.failed":
        error = event.get("response", {}).get("error") or {}
    elif event.get("error") is not None:
        error = event["error"]
    elif event.get("type") == "error":
        error = event
    else:
        return None
    if not isinstance(error, dict):
        error = {"message": str(error)}
    status = error.get("status_code") or error.get("code")
    if not isinstance(status, int) or not 400 <= status <= 599:
        statuses = {
            "rate_limit_exceeded": 429,
            "rate_limit_error": 429,
            "RESOURCE_EXHAUSTED": 429,
            "invalid_api_key": 401,
            "authentication_error": 401,
            "UNAUTHENTICATED": 401,
            "PERMISSION_DENIED": 403,
            "model_not_found": 404,
            "NOT_FOUND": 404,
            "invalid_request_error": 400,
            "validation_error": 400,
            "invalid_prompt": 400,
            "context_length_exceeded": 400,
            "INVALID_ARGUMENT": 400,
            "UNAVAILABLE": 503,
        }
        status = next(
            (
                statuses[str(error[key])]
                for key in ("code", "status", "type")
                if str(error.get(key)) in statuses
            ),
            500,
        )
    return cast(ClientResponse, _JSONResponse(response, {"error": error}, status))


async def read_provider_stream(
    response: ClientResponse,
    context: "RequestContext",
    api: Literal["openai-chat", "openai-responses", "gemini"],
) -> ClientResponse:
    assembler = {
        "openai-chat": OpenAIChatStreamAssembler,
        "openai-responses": OpenAIResponsesStreamAssembler,
        "gemini": GeminiStreamAssembler,
    }[api]()
    async for payload in iter_sse(response):
        if payload == "[DONE]":
            if isinstance(assembler, OpenAIChatStreamAssembler):
                assembler.stopped = True
            break
        event = json.loads(payload)
        error = _stream_error(response, event)
        if error is not None:
            return error
        await emit_deltas(context, assembler.feed(event))
    return cast(ClientResponse, _JSONResponse(response, assembler.finish()))
