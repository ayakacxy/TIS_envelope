"""CUDA maximum-envelope backends, using CuPy RawKernel.

The existing server formula is extracted from
/home/cxy/MRI2TIS/GNN_TIS/GNN_TIS/losses/cupy_loss.py
(source SHA-256 8adc240a442e2e2da1279e94a8bf97d9b2d1486977c1b803b3c5a18b98de39e1).
The stable kernel follows the same algorithm as env_mlx_metal.py.
"""

import cupy as cp
import numpy as np

from .._kernels import load_kernel

_SERVER_SOURCE = load_kernel(__package__, "envelope_existing.cuh")
_STABLE_SOURCE = load_kernel(__package__, "envelope_stable.cuh")

_server_kernel = cp.RawKernel(_SERVER_SOURCE, "envelope_existing")
_stable_kernel = cp.RawKernel(_STABLE_SOURCE, "envelope_stable")


def _prepare_inputs(e1, e2):
    e1, e2 = cp.asarray(e1), cp.asarray(e2)
    if e1.ndim != 2 or e1.shape[1] != 3 or e1.shape != e2.shape:
        raise ValueError("e1 and e2 must have identical shape (N, 3)")
    if cp.issubdtype(e1.dtype, cp.complexfloating) or cp.issubdtype(e2.dtype, cp.complexfloating):
        raise TypeError("e1 and e2 must be real")
    # RawKernel reads row-major inputs; copies, if needed, occur here.
    return cp.ascontiguousarray(e1, dtype=cp.float32), cp.ascontiguousarray(e2, dtype=cp.float32)


def _run(e1, e2, kernel):
    # A caller may use a non-default CUDA device. Keep both inputs and the
    # output on that device rather than silently launching on the current one.
    arrays = [value for value in (e1, e2) if isinstance(value, cp.ndarray)]
    devices = {value.device.id for value in arrays}
    if len(devices) > 1:
        raise ValueError("e1 and e2 must be on the same CUDA device")
    device = next(iter(devices)) if devices else cp.cuda.Device().id
    with cp.cuda.Device(device):
        e1, e2 = _prepare_inputs(e1, e2)
        n = e1.shape[0]
        if n > np.iinfo(np.int32).max:
            raise ValueError("too many rows for the CUDA kernel")
        out = cp.empty((n,), dtype=cp.float32)
        if n:
            kernel(((n + 255) // 256,), (256,), (e1, e2, out, np.int32(n)))
        return out


def envelop_cupy(e1, e2):
    """Stable float32 CUDA envelope for finite real fields of shape (N, 3).

    Inputs may be NumPy or CuPy arrays; output is a CuPy array on the current
    CUDA device. A noncontiguous input is copied before the kernel launch.
    """
    return _run(e1, e2, _stable_kernel)


def envelop_cupy_server(e1, e2):
    """Original server CuPy formula, for ordinary finite field magnitudes.

    This formula uses fixed epsilon guards and unscaled squared components;
    for very small/large or nearly equal fields use envelop_cupy instead.
    """
    return _run(e1, e2, _server_kernel)
