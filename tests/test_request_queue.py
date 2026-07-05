"""Tests for the async request queue."""
import asyncio
import pytest
from cmelt.request_queue import RequestQueue, QueueFullError


@pytest.mark.asyncio
async def test_queue_basic():
    results = []

    async def process(params, result_queue):
        results.append(params["x"])
        await result_queue.put({"type": "done"})

    q = RequestQueue(process, max_concurrent=2)
    await q.start()

    rq1 = await q.submit({"x": 1})
    rq2 = await q.submit({"x": 2})

    out1 = await rq1.get()
    out2 = await rq2.get()

    assert out1 == {"type": "done"}
    assert out2 == {"type": "done"}
    assert sorted(results) == [1, 2]

    await q.stop()


@pytest.mark.asyncio
async def test_queue_max_concurrent():
    running = 0
    max_running = 0

    async def process(params, result_queue):
        nonlocal running, max_running
        running += 1
        max_running = max(max_running, running)
        await asyncio.sleep(0.05)
        running -= 1
        await result_queue.put({"type": "done"})

    q = RequestQueue(process, max_concurrent=2)
    await q.start()

    tasks = [q.submit({"i": i}) for i in range(6)]
    rqs = await asyncio.gather(*tasks)

    for rq in rqs:
        await rq.get()

    assert max_running <= 2
    await q.stop()


@pytest.mark.asyncio
async def test_queue_full():
    async def process(params, result_queue):
        await asyncio.sleep(0.2)
        await result_queue.put({"type": "done"})

    q = RequestQueue(process, max_concurrent=1, queue_size=1)
    await q.start()

    await q.submit({"i": 1})
    await asyncio.sleep(0.01)
    await q.submit({"i": 2})

    with pytest.raises(QueueFullError):
        await q.submit({"i": 3})

    await q.stop()


@pytest.mark.asyncio
async def test_queue_timeout():
    async def process(params, result_queue):
        await asyncio.sleep(10.0)
        await result_queue.put({"type": "done"})

    q = RequestQueue(process, max_concurrent=1, request_timeout=0.05)
    await q.start()

    rq = await q.submit({"i": 1})
    result = await rq.get()
    assert result["type"] == "error"
    assert "timed out" in result["error"]

    await q.stop()


@pytest.mark.asyncio
async def test_queue_not_running():
    async def process(params, result_queue):
        pass

    q = RequestQueue(process)
    with pytest.raises(RuntimeError, match="not running"):
        await q.submit({"i": 1})


@pytest.mark.asyncio
async def test_queue_stats():
    async def process(params, result_queue):
        await result_queue.put({"type": "done"})

    q = RequestQueue(process, max_concurrent=2, queue_size=5)
    await q.start()

    stats = q.get_stats()
    assert stats["max_concurrent"] == 2
    assert stats["queue_max"] == 5
    assert stats["queue_size"] == 0
    assert stats["total_submitted"] == 0

    await q.submit({"i": 1})
    stats = q.get_stats()
    assert stats["total_submitted"] == 1

    await q.stop()


@pytest.mark.asyncio
async def test_queue_error_handling():
    async def process(params, result_queue):
        raise ValueError("test error")

    q = RequestQueue(process, max_concurrent=1)
    await q.start()

    rq = await q.submit({"i": 1})
    result = await rq.get()
    assert result["type"] == "error"
    assert "test error" in result["error"]

    await q.stop()
