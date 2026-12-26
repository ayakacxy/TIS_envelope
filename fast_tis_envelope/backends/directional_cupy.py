"""Fused CUDA directional envelope kernel."""
import cupy as cp
import numpy as np
from .._kernels import load_kernel
from ..directional import _validate_shapes

_kernel = cp.RawKernel(load_kernel(__package__, "directional.cuh"), "directional")


def directional_cupy(a, b, d):
    arrays = [x for x in (a, b, d) if isinstance(x, cp.ndarray)]
    devices = {x.device.id for x in arrays}
    if len(devices) > 1:
        raise ValueError("inputs must be on the same CUDA device")
    device = next(iter(devices)) if devices else cp.cuda.Device().id
    with cp.cuda.Device(device):
        arrays = [cp.asarray(x) for x in (a, b, d)]
        _validate_shapes(*arrays)
        if any(cp.issubdtype(x.dtype, cp.complexfloating) for x in arrays):
            raise TypeError("inputs must be real")
        a, b, d = (cp.ascontiguousarray(x, dtype=cp.float32) for x in arrays)
        n = a.shape[0]
        if n > np.iinfo(np.int32).max:
            raise ValueError("too many rows for the CUDA kernel")
        out = cp.empty(n, dtype=cp.float32)
        if n:
            _kernel(((n + 255)//256,), (256,), (a, b, d, out, np.int32(n)))
        return out
