"""Dependency-free job budgets shared by training and cleanup environments."""

from contextlib import contextmanager
from dataclasses import dataclass, field
import signal
import time


@dataclass
class RunBudget:
    """Stop between bounded work units and restore the caller's signal handlers."""

    seconds: float
    started: float = field(default_factory=time.monotonic)
    stop_requested: bool = False

    def expired(self) -> bool:
        elapsed = time.monotonic() - self.started
        out_of_time = elapsed >= self.seconds
        return self.stop_requested or out_of_time

    def request_stop(self, signum, frame) -> None:
        self.stop_requested = True

    @contextmanager
    def handle_signals(self):
        previous_handlers = {}
        for signal_number in (signal.SIGUSR1, signal.SIGTERM):
            previous_handlers[signal_number] = signal.getsignal(signal_number)
            signal.signal(signal_number, self.request_stop)
        try:
            yield self
        finally:
            for signal_number, handler in previous_handlers.items():
                signal.signal(signal_number, handler)
