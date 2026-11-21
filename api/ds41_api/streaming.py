"""A streamed answer that always gives its gate slot back (s0ma change 156).

Each streaming endpoint's generator frees its slot (and cancels the engine request) in its own `finally`. That
`finally` runs only when the generator is closed. When a client disconnects while the response is in `send`, Starlette
cancels the response task with the generator suspended at a `yield` and never closes it, so the clean-up waits for
garbage collection, which can be never while a reference cycle holds it. Each such disconnect kept one of the gate's
slots until ds41d restarted (measured: 1 in ~80-500 early closes on the fake backend; with --max-concurrent 1 the
next request waited forever).

GuardedStream closes the generator when the response ends, however it ends, which runs its `finally`. A stream that
never started has no `finally` to run, so it also cancels the engine request and frees the slot itself. Lease makes a
slot's release idempotent: the gate's slots are semaphore permits, and a second release would admit one request more
than the gate allows.
"""

from typing import Any, AsyncIterator, Callable, Optional

from fastapi.responses import StreamingResponse


class Lease:
    """a gate slot, released at most once"""

    def __init__(self, sem: Any):
        self._sem = sem
        self.released = False

    def release(self) -> None:
        if not self.released:
            self.released = True
            self._sem.release()


class GuardedStream(StreamingResponse):
    def __init__(self, content: AsyncIterator[str], lease: Lease,
                 on_abandon: Optional[Callable[[], None]] = None, **kwargs: Any):
        super().__init__(content, **kwargs)
        self._generator = content
        self._lease = lease
        self._on_abandon = on_abandon

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                aclose = getattr(self._generator, "aclose", None)
                if aclose is not None:
                    try:
                        await aclose()
                    except RuntimeError:   # still running elsewhere: its own finally will free the slot
                        pass
            finally:
                if not self._lease.released:
                    # it never started (or never reached its finally): nothing else will cancel or free
                    if self._on_abandon is not None:
                        try:
                            self._on_abandon()
                        except Exception:
                            pass
                    self._lease.release()
