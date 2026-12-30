"""Optional numba compilation.

The rules are written once, as plain Python over numpy records. With numba installed they
compile to machine code, which self-play training needs. Without it they run as ordinary
Python, which is fast enough to serve games.
"""

from __future__ import annotations

import os

try:
    if os.environ.get("BATTLELINE_NO_JIT"):
        raise ImportError
    from numba import njit, prange

    JIT = True
except ImportError:
    JIT = False
    prange = range

    def njit(*args, **_kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda fn: fn


__all__ = ["JIT", "njit", "prange"]
