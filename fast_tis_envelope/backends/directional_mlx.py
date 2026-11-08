"""Compiled MLX and fused strided Metal directional kernels."""
import mlx.core as mx
import numpy as np
from ..directional import _validate_shapes


def _prepare(a, b, d):
    arrays = [x if isinstance(x, mx.array) else mx.array(
        x.copy() if isinstance(x, np.ndarray) and any(s < 0 for s in x.strides) else x)
        for x in (a, b, d)]
    _validate_shapes(*arrays)
    if any(mx.issubdtype(x.dtype, mx.complexfloating) for x in arrays):
        raise TypeError("inputs must be real")
    return tuple(x.astype(mx.float32) for x in arrays)


@mx.compile
def _ops(a, b, d):
    return 2 * mx.minimum(mx.abs(mx.sum(a * d, axis=1)), mx.abs(mx.sum(b * d, axis=1)))


def directional_mlx(a, b, d):
    return _ops(*_prepare(a, b, d))


_kernel = mx.fast.metal_kernel(name="tis_directional_strided_float32", input_names=["a", "b", "d"],
    output_names=["out"], ensure_row_contiguous=False, source=r"""
    uint i = thread_position_in_grid.x;
    long ai = (long)i * a_strides[0], bi = (long)i * b_strides[0], di = (long)i * d_strides[0];
    long ak = a_strides[1], bk = b_strides[1], dk = d_strides[1];
    float3 x = float3(a[ai], a[ai+ak], a[ai+2*ak]);
    float3 y = float3(b[bi], b[bi+bk], b[bi+2*bk]);
    float3 n = float3(d[di], d[di+dk], d[di+2*dk]);
    out[i] = 2.0f * metal::min(metal::abs(metal::dot(x,n)), metal::abs(metal::dot(y,n)));
""")


def directional_metal(a, b, d):
    a, b, d = _prepare(a, b, d)
    n = a.shape[0]
    if not n:
        return mx.zeros((0,), dtype=mx.float32)
    return _kernel(inputs=[a, b, d], output_shapes=[(n,)], output_dtypes=[mx.float32],
                   grid=(n, 1, 1), threadgroup=(min(n, 256), 1, 1))[0]
