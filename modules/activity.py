"""Tracks what is using the models (generations, the toolbox, the prompt helpers), so they are only
unloaded while nothing is."""

from __future__ import annotations

import functools
import threading
from contextlib import contextmanager
from typing import Iterator


class BusyError(RuntimeError):
    """The models can't be unloaded right now: something is using them."""

    def __init__(self) -> None:
        super().__init__("The models are in use. Try again when the current jobs are done, or use wait=true.")


class Activity:
    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._running = 0

    @contextmanager
    def running(self) -> Iterator[None]:
        """Marks the models as in use. Calls may nest."""
        with self._changed:
            self._running += 1
        try:
            yield
        finally:
            with self._changed:
                self._running -= 1
                self._changed.notify_all()

    @contextmanager
    def idle(self, wait: bool) -> Iterator[None]:
        """Holds new work back while the body runs. If something is running, ``wait`` until it
        is done, or raise :class:`BusyError`."""
        with self._changed:
            if self._running and not wait:
                raise BusyError()
            self._changed.wait_for(lambda: not self._running)
            yield


gpu_activity = Activity()


def uses_models(function):
    """Decorator for functions that run models: counts the call in ``gpu_activity``."""
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with gpu_activity.running():
            return function(*args, **kwargs)
    return wrapper
