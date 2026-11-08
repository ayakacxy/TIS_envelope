"""Fused CUDA directional envelope kernel."""
import cupy as cp
import numpy as np
from ..directional import _validate_shapes

_kernel = cp.RawKernel(r'''
extern "C" __global__ void directional(const float* a, const float* b, const float* d, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    size_t j = (size_t)i * 3;
    float x = a[j]*d[j]+a[j+1]*d[j+1]+a[j+2]*d[j+2];
    float y = b[j]*d[j]+b[j+1]*d[j+1]+b[j+2]*d[j+2];
    out[i] = 2.0f * fminf(fabsf(x), fabsf(y));
}
''', 'directional')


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
