"""Pull a slow generator on its own thread, one item at a time and only when asked."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Generator
from typing import Generic, TypeVar

from .adapters.contract import CancelToken

T = TypeVar("T")

CLOSE_SECONDS = 2.0


class BackgroundPull(Generic[T]):
    """An iterator whose next item can be asked for without waiting for it.

    The worker thread is the only one that ever runs ``source``, closing
    included. Everything else belongs to the consuming thread. ``cancel`` must
    end whatever ``source`` is waiting for.
    """

    def __init__(
        self,
        source: Generator[T, None, None],
        cancel: CancelToken,
        on_ready: Callable[[], None],
    ) -> None:
        self._source = source
        self._cancel = cancel
        self._on_ready = on_ready
        self._asks: queue.SimpleQueue[bool] = queue.SimpleQueue()
        self._answers: queue.SimpleQueue[tuple[T | None, BaseException | None]] = queue.SimpleQueue()
        self._asked = False
        self._answer: tuple[T | None, BaseException | None] | None = None
        self._ended = False
        self._thread = threading.Thread(target=self._run, name="fari-prep-pull", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while self._asks.get():
                try:
                    answer: tuple[T | None, BaseException | None] = (next(self._source), None)
                except BaseException as error:  # noqa: BLE001
                    answer = (None, error)
                self._answers.put(answer)
                self._on_ready()
                if answer[1] is not None:
                    return
        finally:
            self._source.close()

    def _receive(self, timeout: float) -> bool:
        if self._ended or self._answer is not None:
            return True
        if not self._asked:
            self._asked = True
            self._asks.put(True)
        try:
            self._answer = self._answers.get(timeout=timeout) if timeout else self._answers.get_nowait()
        except queue.Empty:
            return False
        self._asked = False
        return True

    def ready(self) -> bool:
        """Ask for the next item, and report whether taking it would not wait."""
        return self._receive(0.0)

    @property
    def failed(self) -> bool:
        """Whether the item that is ready is an error rather than the end or a result."""
        error = self._answer[1] if self._answer is not None else None
        return error is not None and not isinstance(error, StopIteration)

    def __iter__(self) -> BackgroundPull[T]:
        return self

    def __next__(self) -> T:
        while not self._receive(0.05):
            if self._cancel.is_cancelled:
                raise InterruptedError("preparation cancelled")
        if self._answer is None:
            raise StopIteration
        item, error = self._answer
        self._answer = None
        if error is not None:
            self._ended = True
            raise error
        return item  # type: ignore[return-value]

    def close(self) -> None:
        """Cancel the pull in progress and wait briefly for the worker to finish."""
        self._ended = True
        self._cancel.cancel()
        self._asks.put(False)
        self._thread.join(CLOSE_SECONDS)
