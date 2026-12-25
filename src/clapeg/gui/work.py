"""Run a long task beside the window, with progress and a way to stop it."""

from __future__ import annotations

import time

from collections.abc import Callable

from PySide6.QtCore import QThread, Signal


class Work(QThread):
    progress = Signal(int, int)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, task: Callable, *arguments, **options) -> None:
        super().__init__()
        self.task, self.arguments, self.options = task, arguments, options
        self.stopping = False
        self.last = 0.0

    def report(self, done: int, total: int) -> None:
        now = time.monotonic()
        if done >= total or now - self.last > 0.05:  # 20 updates per second are enough for the eye
            self.last = now
            self.progress.emit(done, total)

    def run(self) -> None:
        try:
            self.done.emit(self.task(*self.arguments, progress=self.report, stop=lambda: self.stopping, **self.options))
        except Exception as error:
            self.failed.emit(str(error) or type(error).__name__)

    def end(self) -> None:
        self.stopping = True
