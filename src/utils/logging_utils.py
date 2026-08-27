"""Minimal logging helper so every CLI script prints consistently-formatted,
timestamped progress lines without pulling in a heavier logging config."""
from __future__ import annotations

import sys
import time


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", file=sys.stdout, flush=True)


class StepTimer:
    """Context manager: log('doing X...') on enter, log('done in Ns') on exit."""

    def __init__(self, description: str):
        self.description = description

    def __enter__(self):
        log(f"{self.description} ...")
        self._t0 = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        dt = time.time() - self._t0
        if exc_type is None:
            log(f"{self.description} done ({dt:.1f}s)")
        else:
            log(f"{self.description} FAILED after {dt:.1f}s: {exc_val}")
        return False
