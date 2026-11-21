"""s0ma change 156: a streamed answer gives its gate slot back however the client leaves.

Starlette cancels a streaming response when the client disconnects. Cancelled while it waits in `send`, the
generator stays suspended at a `yield` and was never closed, so its `finally` (the slot's release, the engine cancel)
waited for garbage collection: one slot lost per such disconnect, until ds41d restarted.
"""

import asyncio

from ds41_api.streaming import GuardedStream, Lease


def _scope(spec="2.4"):
    return {"type": "http", "asgi": {"version": "3.0", "spec_version": spec}, "http_version": "1.1",
            "method": "POST", "path": "/v1/chat/completions", "headers": []}


def test_send_fails_mid_stream_closes_the_generator():
    """ASGI 2.4 (uvicorn): Starlette learns of a disconnect when send raises, with the generator at a yield"""
    async def go():
        sem = asyncio.Semaphore(1)
        await sem.acquire()
        lease = Lease(sem)
        state = {"finally": 0, "abandoned": 0, "bodies": 0}

        async def gen():
            try:
                yield "data: one\n\n"
                yield "data: two\n\n"
                yield "data: three\n\n"
            finally:
                state["finally"] += 1
                lease.release()

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                state["bodies"] += 1
                if state["bodies"] == 2:
                    raise OSError("client gone")

        async def receive():
            await asyncio.Event().wait()

        resp = GuardedStream(gen(), lease, on_abandon=lambda: state.__setitem__("abandoned", state["abandoned"] + 1),
                             media_type="text/event-stream")
        try:
            await asyncio.wait_for(resp(_scope(), receive, send), 2)
        except asyncio.TimeoutError:
            raise AssertionError("the response did not end when the client left")
        except Exception:   # starlette turns the OSError into ClientDisconnect
            pass
        assert state["finally"] == 1, "the generator was left suspended: its slot and engine request leak"
        assert lease.released and state["abandoned"] == 0
        await sem.acquire()
        assert sem.locked(), "released twice"
    asyncio.run(go())


def test_lease_releases_once():
    async def go():
        sem = asyncio.Semaphore(1)
        await sem.acquire()
        lease = Lease(sem)
        lease.release()
        lease.release()   # a second release must not admit a second request
        assert lease.released
        await sem.acquire()
        assert sem.locked()
    asyncio.run(go())


def test_disconnect_while_sending_closes_the_generator():
    """ASGI < 2.4: Starlette's disconnect listener cancels the response while it waits in send"""
    async def go():
        sem = asyncio.Semaphore(1)
        await sem.acquire()
        lease = Lease(sem)
        state = {"finally": 0, "abandoned": 0}
        blocked = asyncio.Event()

        async def gen():
            try:
                yield "data: one\n\n"
                yield "data: two\n\n"
                yield "data: three\n\n"
            finally:
                state["finally"] += 1
                lease.release()

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                blocked.set()
                await asyncio.Event().wait()   # the socket stalls; only cancellation gets out

        async def receive():
            await blocked.wait()
            return {"type": "http.disconnect"}

        resp = GuardedStream(gen(), lease, on_abandon=lambda: state.__setitem__("abandoned", state["abandoned"] + 1),
                             media_type="text/event-stream")
        try:
            await asyncio.wait_for(resp(_scope("2.3"), receive, send), 2)
        except asyncio.TimeoutError:
            raise AssertionError("the response did not end when the client left")
        assert state["finally"] == 1, "the generator was left suspended: its slot and engine request leak"
        assert lease.released and state["abandoned"] == 0
        assert not sem.locked()
        await sem.acquire()
        assert sem.locked(), "released twice"
    asyncio.run(go())


def test_disconnect_before_the_stream_starts_frees_the_slot_and_cancels():
    """the client is gone before the first chunk: no finally exists to run, so the response frees and cancels"""
    async def go():
        sem = asyncio.Semaphore(1)
        await sem.acquire()
        lease = Lease(sem)
        state = {"abandoned": 0, "started": False}

        async def gen():
            state["started"] = True
            try:
                await asyncio.Event().wait()   # the engine has not produced anything yet
                yield "never"
            finally:
                lease.release()

        async def send(message):
            raise OSError("client gone")

        async def receive():
            return {"type": "http.disconnect"}

        resp = GuardedStream(gen(), lease, on_abandon=lambda: state.__setitem__("abandoned", state["abandoned"] + 1),
                             media_type="text/event-stream")
        try:
            await asyncio.wait_for(resp(_scope(), receive, send), 5)
        except (asyncio.CancelledError, Exception):   # starlette turns OSError into ClientDisconnect
            pass
        assert lease.released and not sem.locked()
        if not state["started"]:
            assert state["abandoned"] == 1, "a stream that never started must cancel its engine request"
        await sem.acquire()
        assert sem.locked(), "released twice"
    asyncio.run(go())


def test_a_whole_answer_releases_once_and_does_not_cancel():
    async def go():
        sem = asyncio.Semaphore(1)
        await sem.acquire()
        lease = Lease(sem)
        state = {"abandoned": 0}

        async def gen():
            try:
                yield "data: a\n\n"
                yield "data: [DONE]\n\n"
            finally:
                lease.release()

        sent = []

        async def send(message):
            sent.append(message)

        async def receive():
            await asyncio.Event().wait()

        resp = GuardedStream(gen(), lease, on_abandon=lambda: state.__setitem__("abandoned", 1),
                             media_type="text/event-stream")
        await asyncio.wait_for(resp(_scope(), receive, send), 5)
        assert b"".join(m.get("body", b"") for m in sent).endswith(b"[DONE]\n\n")
        assert lease.released and state["abandoned"] == 0 and not sem.locked()
        await sem.acquire()
        assert sem.locked()
    asyncio.run(go())
