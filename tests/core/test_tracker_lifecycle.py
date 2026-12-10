"""Offline regression coverage for automatic tracker and progress cleanup."""

import asyncio
import gc
import weakref
from unittest.mock import patch

from lm_deluge import LLMClient
from lm_deluge.api_requests.response import APIResponse
from lm_deluge.client import _LLMClient
from lm_deluge.prompt import Message, Text
from lm_deluge.tracker import StatusTracker


async def fake_request(self, context, retry_queue):
    tracker = context.status_tracker
    assert tracker is not None
    await asyncio.sleep(0)
    response = APIResponse(
        id=context.task_id,
        model_internal=context.model_name,
        prompt=context.prompt,
        sampling_params=context.sampling_params,
        status_code=200,
        is_error=False,
        error_message=None,
        content=Message("assistant", [Text("done")]),
    )
    tracker.task_succeeded(context.task_id)
    return response


def client():
    return LLMClient("gpt-4.1-mini", progress="manual")


def printers():
    return [
        task
        for task in asyncio.all_tasks()
        if "_manual_display_updater" in task.get_coro().__qualname__
    ]


async def assert_closed(llm):
    await asyncio.sleep(0)
    assert llm._tracker is None
    await asyncio.sleep(0)  # Allow cancelled display tasks to finish.
    assert not printers()


async def test_start():
    llm = client()
    response = await llm.start("hello")
    assert response.completion == "done"
    assert llm._tracker is None
    await assert_closed(llm)


async def test_concurrent_work():
    llm = client()
    gates = [asyncio.Event() for _ in range(3)]
    trackers = []

    async def blocked(self, context, retry_queue):
        trackers.append(context.status_tracker)
        await gates[context.task_id].wait()
        assert self._tracker is context.status_tracker
        return await fake_request(self, context, retry_queue)

    with patch.object(_LLMClient, "process_single_request", blocked):
        tasks = [asyncio.create_task(llm.start("hello")) for _ in gates]
        while len(trackers) < 3:
            await asyncio.sleep(0)
        tracker = llm._tracker
        assert tracker is not None and tracker.progress_bar_total == 3
        gates[0].set()
        assert (await tasks[0]).completion == "done"
        assert llm._tracker is tracker
        assert tracker.num_tasks_succeeded == 1
        gates[1].set()
        gates[2].set()
        assert all(
            response.completion == "done" for response in await asyncio.gather(*tasks)
        )
        assert tracker.num_tasks_succeeded == 3
    await assert_closed(llm)


async def test_preopened_and_context_managers():
    llm = client().open()
    tracker = llm._tracker
    await llm.start("hello")
    assert llm._tracker is tracker
    async with llm as entered:
        assert entered is llm
        await llm.run_agent_loop("hello")
        assert llm._tracker is tracker
    await assert_closed(llm)

    with client().open() as llm:
        await llm.start("hello")
        assert llm._tracker is not None
    await assert_closed(llm)

    llm = client().open()
    try:
        async with llm:
            raise RuntimeError("context failed")
    except RuntimeError:
        pass
    await assert_closed(llm)


async def test_nowait_and_agent_loops():
    for agent in (False, True):
        llm = client()
        if agent:
            first = llm.start_agent_loop_nowait("hello")
            second = llm.start_agent_loop_nowait("hello")
            await llm.wait_for_agent_loop(first)
            _, response = await llm.wait_for_agent_loop(second)
        else:
            first = llm.start_nowait("hello")
            second = llm.start_nowait("hello")
            await llm.wait_for(first)
            response = await llm.wait_for(second)
        assert response.completion == "done"
        await assert_closed(llm)

        # No waiter is required for cleanup.
        llm = client()
        if agent:
            task_id = llm.start_agent_loop_nowait("hello")
        else:
            task_id = llm.start_nowait("hello")
        while not llm._tasks[task_id].done():
            await asyncio.sleep(0)
        await asyncio.sleep(0)
        await assert_closed(llm)

    llm = client()
    _, response = await llm.run_agent_loop("hello")
    assert response.completion == "done"
    await assert_closed(llm)


async def test_exceptions_and_cancellation():
    async def fail(self, context, retry_queue):
        raise RuntimeError("request failed")

    with patch.object(_LLMClient, "process_single_request", fail):
        for agent in (False, True):
            llm = client()
            try:
                if agent:
                    await llm.run_agent_loop("hello")
                else:
                    await llm.start("hello")
            except RuntimeError as exc:
                assert str(exc) == "request failed"
            else:
                raise AssertionError("Exception did not propagate")
            await assert_closed(llm)

    for agent in (False, True):
        llm = client()
        task_id = (
            llm.start_agent_loop_nowait("hello") if agent else llm.start_nowait("hello")
        )
        llm._tasks[task_id].cancel()  # Cancel before the coroutine even starts.
        await asyncio.gather(llm._tasks[task_id], return_exceptions=True)
        await assert_closed(llm)


async def test_batches():
    for agent in (False, True):
        llm = client()
        process = llm.process_agent_loops_async if agent else llm.process_prompts_async
        results = await process(["first", "second"])
        assert len(results) == 2
        await assert_closed(llm)

        # Failure while entering the session must also release the tracker.
        with patch.object(
            _LLMClient,
            "_scoped_http_session",
            side_effect=RuntimeError("session failed"),
        ):
            try:
                await process(["hello"])
            except RuntimeError as exc:
                assert str(exc) == "session failed"
            else:
                raise AssertionError("Session error did not propagate")
        await assert_closed(llm)


async def test_batch_cancellation_and_shared_work():
    for agent in (False, True):
        llm = client()
        entered = asyncio.Event()
        finish = asyncio.Event()

        async def blocked(self, context, retry_queue, entered=entered, finish=finish):
            entered.set()
            await finish.wait()
            assert self._tracker is context.status_tracker
            return await fake_request(self, context, retry_queue)

        with patch.object(_LLMClient, "process_single_request", blocked):
            process = (
                llm.process_agent_loops_async if agent else llm.process_prompts_async
            )
            batch = asyncio.create_task(process(["first", "second"]))
            await entered.wait()
            # An unrelated request must keep the auto-opened batch tracker alive.
            task_id = llm.start_nowait("third")
            tracker = llm._tracker
            batch.cancel()
            try:
                await batch
            except asyncio.CancelledError:
                pass
            assert llm._tracker is tracker
            finish.set()
            assert (await llm.wait_for(task_id)).completion == "done"
        await assert_closed(llm)


async def test_manual_printer_safety():
    tracker = StatusTracker(100, 10000, 10, progress_style="manual")
    tracker.init_progress_bar(1)
    assert tracker._manual_display_task is None
    tracker.progress_print_interval = 0.001
    tracker.add_to_total(1)
    task = tracker._manual_display_task
    assert task is not None
    await asyncio.sleep(0)
    tracker.num_tasks_succeeded = 1
    tracker.num_tasks_failed = 1
    await asyncio.wait_for(task, timeout=1)

    # A later batch can restart the printer after the previous batch finished.
    tracker.add_to_total(1)
    task = tracker._manual_display_task
    assert task is not None and not task.done()
    await asyncio.sleep(0)
    ref = weakref.ref(tracker)
    del tracker
    gc.collect()
    assert ref() is None
    await asyncio.wait_for(task, timeout=1)
    assert not printers()


async def main():
    with patch.object(_LLMClient, "process_single_request", fake_request):
        await test_start()
        await test_concurrent_work()
        await test_preopened_and_context_managers()
        await test_nowait_and_agent_loops()
        await test_exceptions_and_cancellation()
        await test_batches()
        await test_batch_cancellation_and_shared_work()
        await test_manual_printer_safety()
    print("Tracker lifecycle tests passed")


if __name__ == "__main__":
    asyncio.run(main())
