import asyncio
import json
import os
import time
import traceback
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from email.utils import parsedate_to_datetime
from typing import cast

import aiohttp
from aiohttp import ClientResponse

from ..api_requests.context import RequestContext
from ..errors import raise_if_modal_exception
from ..models import APIModel
from ..models.openai import OPENAI_MODELS
from ..tracker import MAX_COOLDOWN_SECONDS
from .response import APIResponse
from .streaming import (
    OpenAIResponsesStreamAssembler,
    TextDeltaCallbackError,
    TextDeltaEvent,
    _JSONResponse,
    _stream_error,
    emit_text_delta,
    iter_sse,
)


@asynccontextmanager
async def _get_session(
    context: RequestContext,
    timeout: aiohttp.ClientTimeout | None = None,
):
    """Yield a session to use for a request.

    If the context carries a shared session, yield it directly (caller does NOT
    own it, so we never close it).  Otherwise create a temporary session with
    the given timeout and close it on exit.
    """
    if context.http_session is not None:
        yield context.http_session
    else:
        session = aiohttp.ClientSession(timeout=timeout)
        try:
            yield session
        finally:
            await session.close()


def parse_retry_after(http_response: ClientResponse) -> float | None:
    """Extract retry-after seconds from HTTP response headers.

    Checks retry-after-ms first (used by OpenAI/Anthropic for higher precision),
    then falls back to the standard retry-after header (seconds or HTTP date).
    Returns None if neither header is present. Caps at MAX_COOLDOWN_SECONDS.
    """
    # Check retry-after-ms first (milliseconds, used by OpenAI and Anthropic)
    retry_after_ms = http_response.headers.get("retry-after-ms")
    if retry_after_ms is not None:
        try:
            seconds = float(retry_after_ms) / 1000.0
            return min(max(seconds, 0), MAX_COOLDOWN_SECONDS)
        except (ValueError, TypeError):
            pass

    # Check standard retry-after header (seconds or HTTP date)
    retry_after = http_response.headers.get("retry-after")
    if retry_after is not None:
        # Try parsing as numeric seconds first
        try:
            seconds = float(retry_after)
            return min(max(seconds, 0), MAX_COOLDOWN_SECONDS)
        except (ValueError, TypeError):
            pass
        # Try parsing as HTTP date (e.g. "Fri, 31 Dec 1999 23:59:59 GMT")
        try:
            dt = parsedate_to_datetime(retry_after)
            seconds = (dt - dt.now(dt.tzinfo)).total_seconds()
            return min(max(seconds, 0), MAX_COOLDOWN_SECONDS)
        except Exception:
            pass

    return None


class APIRequestBase(ABC):
    """
    Class for handling API requests. All model/endpoint-specific logic should be
    handled by overriding __init__ and implementing the handle_response method.
    For call_api to work, the __init__ must handle setting:
        - url
        - request_header
        - request_json
    """

    def __init__(
        self,
        context: RequestContext,
    ):
        self.context = context

        # Everything is now accessed through self.context - no copying!
        self.system_prompt = None
        self.result = []  # list of APIResponse objects from each attempt

        # these should be set in build_request of the subclass
        self.url = None
        self.request_header = None
        self.request_json = None
        self.region = None

    async def build_request(self):
        raise NotImplementedError("must be implemented in subclass")

    def increment_pbar(self):
        if self.context.status_tracker:
            self.context.status_tracker.increment_pbar()

    def call_callback(self):
        if self.context.callback is not None:
            # the APIResponse in self.result includes all the information
            self.context.callback(self.result[-1], self.context.status_tracker)

    def merge_headers(
        self, base_headers: dict[str, str], exclude_patterns: list[str] | None = None
    ) -> dict[str, str]:
        """Merge extra_headers with base headers, giving priority to extra_headers."""
        # Filter out None values from base headers (e.g., missing API keys)
        base_headers = {k: v for k, v in base_headers.items() if v is not None}

        if not self.context.extra_headers:
            return base_headers

        # Filter out headers that match exclude patterns
        filtered_extra = {}
        if exclude_patterns:
            for key, value in self.context.extra_headers.items():
                if not any(
                    pattern.lower() in key.lower() for pattern in exclude_patterns
                ):
                    filtered_extra[key] = value
        else:
            filtered_extra = dict(self.context.extra_headers)

        # Start with base headers, then overlay filtered extra headers (extra takes precedence)
        merged = dict(base_headers)
        if "anthropic-beta" in merged and "anthropic-beta" in filtered_extra:
            combined = []
            seen = set()
            for (
                raw
            ) in f"{merged['anthropic-beta']},{filtered_extra['anthropic-beta']}".split(
                ","
            ):
                token = raw.strip()
                if token and token not in seen:
                    seen.add(token)
                    combined.append(token)
            merged["anthropic-beta"] = ",".join(combined)
            filtered_extra = {
                key: value
                for key, value in filtered_extra.items()
                if key != "anthropic-beta"
            }
        merged.update(filtered_extra)

        # Filter out None values from final merged headers
        merged = {k: v for k, v in merged.items() if v is not None}
        return merged

    def handle_success(self, data):
        self.call_callback()
        if self.context.status_tracker:
            self.context.status_tracker.task_succeeded(self.context.task_id)

    def _idempotent_retry_wait(
        self, http_response: ClientResponse, deadline: float
    ) -> float | None:
        """Seconds to wait before resending a 409'd idempotent request, or None.

        Sail answers a repeated Idempotency-Key with 409 + Retry-After while the
        original request is still running. Waiting and resending the same key
        picks up that result instead of starting new work.
        """
        if http_response.status != 409 or not (self.request_header or {}).get(
            "Idempotency-Key"
        ):
            return None
        wait = parse_retry_after(http_response) or 5.0
        if time.monotonic() + wait >= deadline:
            return None
        return wait

    async def _execute_once_background_mode(self) -> APIResponse:
        """
        ONLY for OpenAI responses API. Implement the
        start -> poll -> result or resumable streaming style of request.
        """
        assert self.context.status_tracker, "no status tracker"
        poll_interval = 5.0
        attempt_start = time.monotonic()
        deadline = attempt_start + self.context.request_timeout
        # With an idempotency key (Sail), a timed-out attempt leaves the
        # response running and the next attempt resumes polling its ID. Sail
        # does not implement cancel, so cancelling is skipped too.
        idempotency_key = (self.request_header or {}).get("Idempotency-Key")
        response_id: str | None = (
            self.context.background_response_ids.get(idempotency_key)
            if idempotency_key
            else None
        )
        last_status: str | None = "queued" if response_id else None

        async with _get_session(self.context) as session:

            async def cancel_response(reason: str) -> None:
                nonlocal response_id
                if not response_id or idempotency_key:
                    return
                cancel_url = f"{self.url}/{response_id}/cancel"
                try:
                    async with session.post(
                        url=cancel_url,
                        headers=self.request_header,
                        allow_redirects=False,
                    ) as cancel_response:
                        if 300 <= cancel_response.status < 400:
                            raise RuntimeError("unexpected redirect from provider")
                        cancel_response.raise_for_status()
                    print(f"Background req {response_id} cancelled: {reason}")
                except (
                    Exception
                ) as cancel_err:  # pragma: no cover - best effort logging
                    print(
                        f"Failed to cancel background req {response_id}: {cancel_err}"
                    )

            try:
                self.context.status_tracker.total_requests += 1
                assert self.url is not None, "URL is not set"
                if (self.request_json or {}).get("stream"):
                    assembler = OpenAIResponsesStreamAssembler()
                    cursor = -1

                    async def consume_stream(http_response):
                        nonlocal response_id, cursor
                        if 300 <= http_response.status < 400:
                            raise RuntimeError("unexpected redirect from provider")
                        if http_response.status >= 400:
                            error_text = await http_response.text()
                            print(
                                f"\n{'=' * 60}\nHTTP {http_response.status} ERROR\n{'=' * 60}"
                            )
                            print(f"Response body:\n{error_text}\n{'=' * 60}\n")
                        http_response.raise_for_status()
                        try:
                            async for payload in iter_sse(http_response):
                                if payload == "[DONE]":
                                    break
                                event = json.loads(payload)
                                if response_id is None:
                                    response_id = event.get("response", {}).get("id")
                                sequence = event.get("sequence_number")
                                if sequence is not None:
                                    # A resumed stream may replay previously seen events.
                                    if sequence <= cursor:
                                        continue
                                    cursor = sequence
                                error = _stream_error(http_response, event)
                                if error is not None:
                                    return await self.handle_response(error)
                                text = assembler.feed(event)
                                if text and self.context.on_text_delta is not None:
                                    await emit_text_delta(
                                        self.context,
                                        TextDeltaEvent(
                                            "text",
                                            self.context.stream_round,
                                            self.context.model_name,
                                            text,
                                        ),
                                    )
                                if event.get("type") in {
                                    "response.completed",
                                    "response.incomplete",
                                }:
                                    return await self.handle_response(
                                        cast(
                                            ClientResponse,
                                            _JSONResponse(
                                                http_response, assembler.finish()
                                            ),
                                        )
                                    )
                        except (
                            aiohttp.ClientPayloadError,
                            aiohttp.ClientConnectionError,
                            asyncio.TimeoutError,
                        ):
                            if response_id is None:
                                raise
                        if response_id is None:
                            raise ValueError(
                                "Background stream ended without a response id"
                            )
                        return None

                    url = self.url

                    async def run_stream():
                        async with session.post(
                            url=url,
                            headers=self.request_header,
                            json=self.request_json,
                            allow_redirects=False,
                        ) as http_response:
                            result = await consume_stream(http_response)
                        no_progress = 0
                        while result is None:
                            previous_cursor = cursor
                            try:
                                async with session.get(
                                    url=f"{url}/{response_id}",
                                    params={"stream": "true", "starting_after": cursor},
                                    headers=self.request_header,
                                    allow_redirects=False,
                                ) as http_response:
                                    result = await consume_stream(http_response)
                            except (
                                aiohttp.ClientPayloadError,
                                aiohttp.ClientConnectionError,
                                asyncio.TimeoutError,
                            ):
                                pass
                            no_progress = (
                                no_progress + 1 if cursor == previous_cursor else 0
                            )
                            if result is None and no_progress >= 3:
                                raise ValueError(
                                    "Background stream failed to make progress after 3 resume attempts"
                                )
                        return result

                    try:
                        # One deadline covers the POST, all reads, and all resumes.
                        # (asyncio.timeout needs 3.11; we support 3.10.)
                        return await asyncio.wait_for(
                            run_stream(), max(deadline - time.monotonic(), 0)
                        )
                    except asyncio.TimeoutError:
                        await cancel_response(
                            f"timed out after {time.monotonic() - attempt_start:.1f}s"
                        )
                        return APIResponse(
                            id=self.context.task_id,
                            model_internal=self.context.model_name,
                            prompt=self.context.prompt,
                            sampling_params=self.context.sampling_params,
                            status_code=None,
                            is_error=True,
                            error_message="Request timed out (terminated by client).",
                            error_kind="timeout",
                            content=None,
                            usage=None,
                        )
                while response_id is None:
                    async with session.post(
                        url=self.url,
                        headers=self.request_header,
                        json=self.request_json,
                        allow_redirects=False,
                    ) as http_response:
                        if 300 <= http_response.status < 400:
                            raise RuntimeError("unexpected redirect from provider")
                        wait = self._idempotent_retry_wait(http_response, deadline)
                        if wait is None:
                            # Log error response body for debugging 400 errors
                            if http_response.status >= 400:
                                error_text = await http_response.text()
                                print(
                                    f"\n{'=' * 60}\nHTTP {http_response.status} ERROR\n{'=' * 60}"
                                )
                                print(f"Response body:\n{error_text}\n{'=' * 60}\n")
                            # make sure we created the Response object
                            http_response.raise_for_status()
                            data = await http_response.json()
                            new_response_id: str = data["id"]
                            response_id = new_response_id
                            last_status = data["status"]
                            if idempotency_key:
                                self.context.background_response_ids[
                                    idempotency_key
                                ] = new_response_id
                    if wait is not None:
                        await asyncio.sleep(wait)

                while True:
                    now = time.monotonic()
                    remaining = deadline - now
                    if remaining <= 0:
                        elapsed = now - attempt_start
                        await cancel_response(f"timed out after {elapsed:.1f}s")
                        return APIResponse(
                            id=self.context.task_id,
                            model_internal=self.context.model_name,
                            prompt=self.context.prompt,
                            sampling_params=self.context.sampling_params,
                            status_code=None,
                            is_error=True,
                            error_message=(
                                f"Background response {response_id} still "
                                f"{last_status} after {elapsed:.0f}s; a retry "
                                "resumes polling it"
                                if idempotency_key
                                else "Request timed out (terminated by client)."
                            ),
                            error_kind="timeout",
                            content=None,
                            usage=None,
                        )

                    # poll for the response
                    await asyncio.sleep(min(poll_interval, max(remaining, 0)))
                    async with session.get(
                        url=f"{self.url}/{response_id}",
                        headers=self.request_header,
                        allow_redirects=False,
                    ) as http_response:
                        if 300 <= http_response.status < 400:
                            raise RuntimeError("unexpected redirect from provider")
                        http_response.raise_for_status()
                        data = await http_response.json()

                        if data["status"] != last_status:
                            # print(
                            #     f"Background req {response_id} status updated to: {data['status']}"
                            # )
                            last_status = data["status"]
                        if last_status not in ["queued", "in_progress"]:
                            return await self.handle_response(http_response)

            except TextDeltaCallbackError as e:
                await cancel_response("text callback failed")
                raise e.original from None

            except (aiohttp.ClientConnectorDNSError, aiohttp.ClientConnectorError) as e:
                if response_id:
                    await cancel_response(f"errored: {type(e).__name__}")
                return APIResponse(
                    id=self.context.task_id,
                    model_internal=self.context.model_name,
                    prompt=self.context.prompt,
                    sampling_params=self.context.sampling_params,
                    status_code=None,
                    is_error=True,
                    error_message=f"Connection error: {e}",
                    error_kind="network",
                    content=None,
                    usage=None,
                )

            except Exception as e:
                if response_id:
                    await cancel_response(f"errored: {type(e).__name__}")
                if idempotency_key:
                    # e.g. a 404 for an expired result. Re-creating with the
                    # same key returns the existing response, never new work.
                    self.context.background_response_ids.pop(idempotency_key, None)
                raise_if_modal_exception(e)
                tb = traceback.format_exc()
                print(tb)
                return APIResponse(
                    id=self.context.task_id,
                    model_internal=self.context.model_name,
                    prompt=self.context.prompt,
                    sampling_params=self.context.sampling_params,
                    status_code=None,
                    is_error=True,
                    error_message=f"Unexpected {type(e).__name__}: {str(e) or 'No message.'}",
                    error_kind="other",
                    content=None,
                    usage=None,
                )

    async def execute_once(self) -> APIResponse:
        """Send the HTTP request once and return the parsed APIResponse."""
        await self.build_request()
        assert self.context.status_tracker

        if os.getenv("DELUGE_PROXY_LOG_PROVIDER_REQUESTS", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            print("DELUGE_PROXY_PROVIDER_REQUEST")
            print(f"URL: {self.url}")
            print("Headers:")
            print(self.request_header)
            if self.request_json is not None:
                print("JSON:")
                try:
                    print(json.dumps(self.request_json, indent=2))
                except Exception:
                    print(self.request_json)

        if (
            self.context.background
            and self.context.use_responses_api
            and (
                self.context.model_name in OPENAI_MODELS
                or APIModel.from_registry(self.context.model_name).provider == "sail"
            )
        ):
            return await self._execute_once_background_mode()

        try:
            self.context.status_tracker.total_requests += 1
            timeout = (
                aiohttp.ClientTimeout(
                    total=None,
                    sock_connect=self.context.request_timeout,
                    sock_read=self.context.request_timeout,
                )
                if self.context.on_text_delta is not None
                and (
                    (self.request_json or {}).get("stream")
                    or "streamGenerateContent" in (self.url or "")
                )
                else aiohttp.ClientTimeout(total=self.context.request_timeout)
            )
            deadline = time.monotonic() + self.context.request_timeout
            async with _get_session(self.context, timeout=timeout) as session:
                assert self.url is not None, "URL is not set"
                while True:
                    async with session.post(
                        url=self.url,
                        headers=self.request_header,
                        json=self.request_json,
                        timeout=timeout,
                        allow_redirects=False,
                    ) as http_response:
                        if 300 <= http_response.status < 400:
                            raise RuntimeError("unexpected redirect from provider")
                        wait = self._idempotent_retry_wait(http_response, deadline)
                        if wait is None:
                            response: APIResponse = await self.handle_response(
                                http_response
                            )
                            break
                    await asyncio.sleep(wait)
            return response

        except asyncio.TimeoutError:
            return APIResponse(
                id=self.context.task_id,
                model_internal=self.context.model_name,
                prompt=self.context.prompt,
                sampling_params=self.context.sampling_params,
                status_code=None,
                is_error=True,
                error_message="Request timed out (terminated by client).",
                error_kind="timeout",
                content=None,
                usage=None,
            )

        except aiohttp.ServerDisconnectedError:
            return APIResponse(
                id=self.context.task_id,
                model_internal=self.context.model_name,
                prompt=self.context.prompt,
                sampling_params=self.context.sampling_params,
                status_code=None,
                is_error=True,
                error_message="Server disconnected.",
                error_kind="network",
                content=None,
                usage=None,
            )

        except (aiohttp.ClientConnectorDNSError, aiohttp.ClientConnectorError) as e:
            return APIResponse(
                id=self.context.task_id,
                model_internal=self.context.model_name,
                prompt=self.context.prompt,
                sampling_params=self.context.sampling_params,
                status_code=None,
                is_error=True,
                error_message=f"Connection error: {e}",
                error_kind="network",
                content=None,
                usage=None,
            )

        except aiohttp.ClientOSError as e:
            return APIResponse(
                id=self.context.task_id,
                model_internal=self.context.model_name,
                prompt=self.context.prompt,
                sampling_params=self.context.sampling_params,
                status_code=None,
                is_error=True,
                error_message=f"Connection error: {e}",
                error_kind="network",
                content=None,
                usage=None,
            )

        except TextDeltaCallbackError as e:
            # The caller's callback failed (e.g. the turn was cancelled); that
            # is not a provider error, so surface it instead of retrying.
            raise e.original from None
        except Exception as e:
            raise_if_modal_exception(e)
            tb = traceback.format_exc()
            print(tb)
            return APIResponse(
                id=self.context.task_id,
                model_internal=self.context.model_name,
                prompt=self.context.prompt,
                sampling_params=self.context.sampling_params,
                status_code=None,
                is_error=True,
                error_message=f"Unexpected {type(e).__name__}: {str(e) or 'No message.'}",
                error_kind="other",
                content=None,
                usage=None,
            )

    @abstractmethod
    async def handle_response(self, http_response: ClientResponse) -> APIResponse:
        raise NotImplementedError


def deduplicate_responses(results: list[APIRequestBase]) -> list[APIResponse]:
    deduplicated = {}
    for request in results:
        if request.context.task_id not in deduplicated:
            deduplicated[request.context.task_id] = request.result[-1]
        else:
            current_response: APIResponse = deduplicated[request.context.task_id]
            # only replace if the current request has no completion and the new one does
            if (
                request.result[-1].completion is not None
                and current_response.completion is None
            ):
                deduplicated[request.context.task_id] = request.result[-1]

    output = [deduplicated[request.context.task_id] for request in results]

    return output
