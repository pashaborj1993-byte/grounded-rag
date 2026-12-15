"""Backpressure for CPU-bound model inference.

Embedding and reranking are CPU work. If every incoming request starts that work at
once, they all slow each other down and every request gets slow together. Instead:

- at most ``concurrency`` requests run inference at the same time;
- up to ``max_queue`` more wait their turn, for at most ``queue_timeout_s``;
- beyond that the API answers ``503 Service Unavailable`` with ``Retry-After``
  immediately, so a load balancer or client can retry elsewhere, instead of piling
  up requests until everything times out.

This keeps latency for accepted requests bounded under overload, and lets an
autoscaler use the 503 rate (or queue depth, exported at /metrics) as its signal.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TypeVar

from starlette.concurrency import run_in_threadpool

T = TypeVar("T")


class Overloaded(Exception):
    def __init__(self, reason: str, retry_after_s: int = 1) -> None:
        super().__init__(reason)
        self.retry_after_s = retry_after_s


class InferenceGate:
    def __init__(self, concurrency: int, max_queue: int, queue_timeout_s: float) -> None:
        self._sem = asyncio.Semaphore(concurrency)
        self.concurrency = concurrency
        self.max_queue = max_queue
        self.queue_timeout_s = queue_timeout_s
        self.waiting = 0
        self.running = 0
        self.rejected = 0

    async def run(self, fn: Callable[..., T], *args, **kwargs) -> T:
        if self.waiting >= self.max_queue:
            self.rejected += 1
            raise Overloaded("inference queue is full")
        self.waiting += 1
        try:
            await asyncio.wait_for(self._sem.acquire(), self.queue_timeout_s)
        except TimeoutError:
            self.rejected += 1
            raise Overloaded("timed out waiting for an inference slot") from None
        finally:
            self.waiting -= 1
        self.running += 1
        try:
            return await run_in_threadpool(fn, *args, **kwargs)
        finally:
            self.running -= 1
            self._sem.release()
