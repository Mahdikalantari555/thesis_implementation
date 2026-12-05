"""CPU-bounded parallel I/O utilities for raster & scene reads.

Keeps disk/raster reads concurrent across dates and scenes while preserving
deterministic input ordering and capping worker counts so multi-core laptops
stay responsive (no unbounded thread fan-out).
"""

from __future__ import annotations

import inspect
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, TypeVar

T = TypeVar("T")
R = TypeVar("R")

MIN_IO_WORKERS = 1
MAX_IO_WORKERS = 12
AUTO_MAX_IO_WORKERS = 6


def resolve_io_workers(configured: Optional[int] = None, *, item_count: Optional[int] = None) -> int:
    """Resolve bounded I/O worker count.

    ``configured <= 0`` or ``None`` auto-selects ``min(6, max(2, cpu // 2))``.
    Explicit positive values are clamped to ``[1, 12]``. When ``item_count`` is
    provided, workers never exceed ``max(1, item_count)``.
    """
    if configured is None or configured <= 0:
        cpu = os.cpu_count() or 4
        workers = min(AUTO_MAX_IO_WORKERS, max(2, cpu // 2))
    else:
        workers = max(MIN_IO_WORKERS, min(MAX_IO_WORKERS, int(configured)))
    if item_count is not None:
        return max(1, min(workers, int(item_count)))
    return workers


def parallel_map_ordered(
    fn: Callable[[T], R],
    items: Sequence[T] | Iterable[T],
    *,
    max_workers: Optional[int] = None,
) -> List[R]:
    """Apply ``fn`` to ``items`` concurrently and return results in exact input order.

    Falls back to inline execution when ``max_workers <= 1`` or ``len(items) <= 1``
    to avoid thread-pool creation overhead on small queries.
    """
    seq = list(items)
    n = len(seq)
    if n == 0:
        return []
    workers = resolve_io_workers(max_workers, item_count=n)
    if workers <= 1 or n <= 1:
        return [fn(item) for item in seq]

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="cropstress-io") as pool:
        futures = [pool.submit(fn, item) for item in seq]
        return [fut.result() for fut in futures]


def call_read_bands(
    provider: Any,
    date: str,
    bands: Sequence[str],
    *,
    window: Optional[Any] = None,
    records: Optional[Dict[str, dict]] = None,
    max_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Call ``provider.read_bands`` with ``max_workers`` when supported."""
    read_fn = provider.read_bands
    if max_workers is not None:
        try:
            sig = inspect.signature(read_fn)
            if "max_workers" in sig.parameters:
                return read_fn(
                    date,
                    bands,
                    window=window,
                    records=records,
                    max_workers=max_workers,
                )
        except (TypeError, ValueError):
            pass
    return read_fn(date, bands, window=window, records=records)
