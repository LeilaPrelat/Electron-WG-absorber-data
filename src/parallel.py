"""
Process pool for the velocity scans (steps 3 and 4), added in Dec 2026.

The velocities are independent, so they run in separate single-threaded processes.  The
default number of workers keeps the load below 60 % of the cores: ceil(0.6 n) - 1, i.e. 4 of 8.
The scripts set OMP/MKL/OPENBLAS_NUM_THREADS = 1 before importing numpy, so that each worker
uses one core.
"""
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

MAX_CPU_FRACTION = 0.6


def default_workers(max_fraction=MAX_CPU_FRACTION):
    """Largest number of single-threaded workers that stays below max_fraction of the cores."""
    n = os.cpu_count() or 1
    return max(1, math.ceil(max_fraction * n) - 1)


def pmap(func, items, workers):
    """Ordered map over items with `workers` forked processes (serial if workers <= 1)."""
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        return [func(item) for item in items]
    with ProcessPoolExecutor(max_workers=min(workers, len(items)),
                             mp_context=multiprocessing.get_context("fork")) as ex:
        return list(ex.map(func, items))
