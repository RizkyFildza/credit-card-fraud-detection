"""Shared helpers for console output, timing, and error handling."""

import time
from contextlib import contextmanager


class PipelineError(Exception):
    """Signals a problem the pipeline cannot recover from.

    The message is shown directly to the person running the tool, so it
    should explain what went wrong and what to do about it.
    """


def print_section(title: str) -> None:
    """Print a visible section header on the console."""
    line = "=" * 72
    print(f"\n{line}\n{title}\n{line}")


@contextmanager
def timed(label: str):
    """Print how long the wrapped block of work took."""
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    print(f"{label} took {elapsed:.1f} seconds")
