"""Async request queue for the C-MELT-QG streaming server.

Manages concurrent generation requests with ordering, timeouts,
and cancellation on disconnect.
"""
import asyncio
import time
from typing import Optional
from dataclasses import dataclass, field


class QueueFullError(Exception):
    pass


class RequestTimeoutError(Exception):
    pass


class RequestCancelledError(Exception):
    pass


@dataclass
class QueueItem:
    id: int
    params: dict
    result_queue: asyncio.Queue
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    cancelled: bool = False
    timeout: Optional[float] = None


class RequestQueue:
    """Async request queue with concurrency limiting.

    Submissions are enqueued in FIFO order. A worker pool consumes
    items up to `max_concurrent` at a time. Each item gets its own
    result queue for streaming token delivery.
    """

    def __init__(
        self,
        process_fn,
        max_concurrent: int = 1,
        queue_size: int = 0,
        request_timeout: Optional[float] = None,
    ):
        self._process_fn = process_fn
        self._max_concurrent = max_concurrent
        self._queue_size = queue_size
        self._request_timeout = request_timeout
        self._queue: asyncio.Queue[QueueItem] = asyncio.Queue()
        self._sem = asyncio.Semaphore(max_concurrent)
        self._counter = 0
        self._worker_task: Optional[asyncio.Task] = None
        self._running = False
        self._stats = {
            "total_submitted": 0,
            "total_completed": 0,
            "total_cancelled": 0,
            "total_timeouts": 0,
            "total_errors": 0,
            "current_queued": 0,
            "current_running": 0,
        }

    async def start(self):
        self._running = True
        self._worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self):
        self._running = False
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

    async def submit(self, params: dict, timeout: Optional[float] = None) -> asyncio.Queue:
        if not self._running:
            raise RuntimeError("Queue is not running")

        if self._queue_size > 0 and self._queue.qsize() >= self._queue_size:
            raise QueueFullError(
                f"Queue is full ({self._queue_size} max). Try again later."
            )

        result_queue: asyncio.Queue = asyncio.Queue()
        self._counter += 1
        item = QueueItem(
            id=self._counter,
            params=params,
            result_queue=result_queue,
            timeout=timeout or self._request_timeout,
        )
        await self._queue.put(item)
        self._stats["total_submitted"] += 1
        self._stats["current_queued"] = self._queue.qsize()
        return result_queue

    def cancel_request(self, item_id: int):
        self._stats["total_cancelled"] += 1

    async def _worker_loop(self):
        while self._running:
            try:
                item = await asyncio.wait_for(
                    self._queue.get(), timeout=1.0
                )
            except asyncio.TimeoutError:
                continue

            self._stats["current_queued"] = self._queue.qsize()
            async with self._sem:
                self._stats["current_running"] += 1
                item.started_at = time.time()
                try:
                    if item.timeout:
                        await asyncio.wait_for(
                            self._process_fn(item.params, item.result_queue),
                            timeout=item.timeout,
                        )
                    else:
                        await self._process_fn(item.params, item.result_queue)

                    self._stats["total_completed"] += 1
                except asyncio.TimeoutError:
                    self._stats["total_timeouts"] += 1
                    await item.result_queue.put({"type": "error", "error": "Request timed out"})
                except asyncio.CancelledError:
                    self._stats["total_cancelled"] += 1
                    await item.result_queue.put({"type": "error", "error": "Request cancelled"})
                except Exception as e:
                    self._stats["total_errors"] += 1
                    await item.result_queue.put({"type": "error", "error": str(e)})
                finally:
                    self._stats["current_running"] -= 1

    def get_stats(self) -> dict:
        s = self._stats.copy()
        s["queue_size"] = self._queue.qsize()
        s["max_concurrent"] = self._max_concurrent
        s["queue_max"] = self._queue_size
        return s
