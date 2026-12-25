"""Run a function on many files in several processes."""

from __future__ import annotations

import multiprocessing
import os

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

from scantidy.save.files import nothing


def in_workers(
    function: Callable, jobs: list, stop: Callable[[], bool], start: Callable = nothing, arguments: tuple = (0, 0), fewest: int = 200
):  # fmt: skip
    """Results of function(job) in order, computed in several processes when that is worth it."""
    workers = min(os.cpu_count() or 2, 8)
    if len(jobs) < fewest or workers < 2:
        start(*arguments)
        for job in jobs:
            if stop():
                return
            yield function(job)
        return
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context, initializer=start, initargs=arguments) as pool:
        for first in range(0, len(jobs), 512):  # in portions, so that Stop works quickly
            if stop():
                return
            yield from pool.map(function, jobs[first : first + 512], chunksize=8 if fewest > 10 else 1)
