"""Capture logical collective calls, after analytical algorithm selection.

The context is local to one simulated operator stage. Candidate algorithms and
their expanded physical-link traffic are deliberately not recorded.
"""

from contextlib import contextmanager
from contextvars import ContextVar


_active_collectives = ContextVar("deepstack_collectives", default=None)


@contextmanager
def capture_collectives():
    events = []
    token = _active_collectives.set(events)
    try:
        yield events
    finally:
        _active_collectives.reset(token)


def record_collective(kind, parallel, dimension, size, algorithm, duration_s):
    events = _active_collectives.get()
    if events is None:
        return
    if dimension.lower() != "tp" or parallel.world_size() != parallel.tp:
        raise ValueError("decode co-simulation supports only the full TP group")
    if parallel.tp == 1:
        return
    size_int = int(size)
    if size_int != size or size_int < 0:
        raise ValueError("collective size must be a non-negative integer byte count")
    events.append({
        "kind": kind,
        "bytes": size_int,
        "baseline_s": float(duration_s),
        "baseline_algorithm": algorithm,
    })
