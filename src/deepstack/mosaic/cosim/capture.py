"""Capture logical collective calls, after analytical algorithm selection.

The context is local to one simulated operator stage. Candidate algorithms and
their expanded physical-link traffic are deliberately not recorded.
"""

from contextlib import contextmanager
from contextvars import ContextVar


_active_collectives = ContextVar("deepstack_collectives", default=None)
_active_stage = ContextVar("deepstack_stage", default=None)


@contextmanager
def capture_collectives():
    events = []
    token = _active_collectives.set(events)
    try:
        yield events
    finally:
        _active_collectives.reset(token)


@contextmanager
def capture_stage():
    """Read the producer's actual wave estimate and supported output layout."""
    stage = {"boundaries": [], "layouts": []}
    token = _active_stage.set(stage)
    try:
        yield stage
    finally:
        _active_stage.reset(token)


def record_overlap_boundary(compute_s, hop_s, link_s, waves, enabled):
    stage = _active_stage.get()
    if stage is not None:
        stage["boundaries"].append({
            "compute_s": float(compute_s), "hop_s": float(hop_s),
            "link_s": float(link_s), "waves": int(waves), "enabled": bool(enabled),
        })


def record_projection_layout(rows, columns, tile_rows, tile_columns,
                             element_bytes, sm_count, ranks):
    stage = _active_stage.get()
    if stage is not None:
        stage["layouts"].append({
            "kind": "projection",
            "rows": int(rows), "columns": int(columns),
            "tile_rows": int(tile_rows), "tile_columns": int(tile_columns),
            "element_bytes": int(element_bytes), "sm_count": int(sm_count),
            "ranks": int(ranks),
        })


def record_reduction_layout(rows, row_tile, element_bytes, sm_count):
    """One independently completed reduction scalar per decode token row."""
    stage = _active_stage.get()
    if stage is not None:
        stage["layouts"].append({
            "kind": "independent_reduction_rows", "rows": int(rows),
            "row_tile": int(row_tile), "element_bytes": int(element_bytes),
            "sm_count": int(sm_count),
        })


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
