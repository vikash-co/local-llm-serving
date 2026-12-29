"""Decides whether a request runs now, waits, or is turned away."""

import asyncio
from collections import Counter


class Overloaded(Exception):
    """The queue is full, or the wait was too long."""


class UserLimit(Exception):
    """This user already has too many requests in flight."""


class AdmissionControl:
    def __init__(self, slots: int, max_queue: int, max_per_user: int, timeout_s: float) -> None:
        self._slots = asyncio.Semaphore(slots)  # Wakes waiters in arrival order.
        self._max_queue = max_queue
        self._max_per_user = max_per_user
        self._timeout_s = timeout_s
        self._in_flight: Counter[str] = Counter()
        self.waiting = 0
        self.active = 0

    async def acquire(self, user: str) -> None:
        if self._in_flight[user] >= self._max_per_user:
            raise UserLimit
        if self._slots.locked() and self.waiting >= self._max_queue:
            raise Overloaded
        self._in_flight[user] += 1
        self.waiting += 1
        try:
            async with asyncio.timeout(self._timeout_s):
                await self._slots.acquire()
        except BaseException as error:
            self._forget(user)
            if isinstance(error, TimeoutError):
                raise Overloaded from None
            raise
        finally:
            self.waiting -= 1
        self.active += 1

    def release(self, user: str) -> None:
        self.active -= 1
        self._slots.release()
        self._forget(user)

    def _forget(self, user: str) -> None:
        self._in_flight[user] -= 1
        if not self._in_flight[user]:
            del self._in_flight[user]
