"""Fused serial and parallel directional envelope CPU kernels."""
import numpy as np
from numba import njit, prange


@njit(inline="always")
def _point(a, b, d, i):
    x = a[i, 0]*d[i, 0] + a[i, 1]*d[i, 1] + a[i, 2]*d[i, 2]
    y = b[i, 0]*d[i, 0] + b[i, 1]*d[i, 1] + b[i, 2]*d[i, 2]
    return 2 * min(abs(x), abs(y))


@njit(cache=True)
def serial(a, b, d):
    out = np.empty(a.shape[0], dtype=a.dtype)
    for i in range(a.shape[0]):
        out[i] = _point(a, b, d, i)
    return out


@njit(cache=True, parallel=True)
def parallel(a, b, d):
    out = np.empty(a.shape[0], dtype=a.dtype)
    for i in prange(a.shape[0]):
        out[i] = _point(a, b, d, i)
    return out
