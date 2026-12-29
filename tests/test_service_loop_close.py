"""Closing the service loop ends its open calls instead of leaving them behind."""

import asyncio
import threading

import pytest

from taosmd.http_server import _ServiceLoop


def _caller(loop, coro):
    """Call ``loop.run(coro)`` in a thread of its own, as a request thread does."""
    out = []

    def call():
        try:
            out.append(loop.run(coro))
        except BaseException as exc:  # noqa: BLE001 - the test looks at it
            out.append(exc)

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    return thread, out


def test_an_open_call_gives_back_its_lock_and_its_caller_returns():
    lock, held = asyncio.Lock(), threading.Event()

    async def hold():
        async with lock:
            held.set()
            await asyncio.Event().wait()

    loop = _ServiceLoop()
    thread, out = _caller(loop, hold())
    assert held.wait(5)
    loop.close()
    thread.join(5)
    assert not thread.is_alive()
    assert isinstance(out[0], RuntimeError)
    assert not lock.locked()


def test_a_background_job_is_ended_with_its_cleanup():
    started, cleaned = threading.Event(), threading.Event()

    async def job():
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    loop = _ServiceLoop()
    loop.spawn(job())
    assert started.wait(5)
    loop.close()
    assert cleaned.is_set()


def test_a_closed_loop_refuses_calls_and_closes_twice():
    async def one():
        return 1

    loop = _ServiceLoop()
    assert loop.run(one()) == 1
    loop.close()
    loop.close()
    for call in (loop.run, loop.spawn):
        with pytest.raises(RuntimeError):
            call(one())
