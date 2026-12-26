"""Fused, forward-only Metal kernel for the maximum TIS envelope."""

import mlx.core as mx

from .._kernels import load_kernel
from .mlx_backend import _prepare_inputs


_SOURCE = load_kernel(__package__, "envelope_strided.metal")

_kernel = mx.fast.metal_kernel(
    name="fast_tis_envelope_strided_float32",
    input_names=["e1", "e2"],
    output_names=["out"],
    source=_SOURCE,
    ensure_row_contiguous=False,
)


def _envelope_metal(e1, e2):
    n = e1.shape[0]
    if n == 0:
        return mx.zeros((0,), dtype=mx.float32)
    return _kernel(
        inputs=[e1, e2],
        output_shapes=[(n,)],
        output_dtypes=[mx.float32],
        grid=(n, 1, 1),
        threadgroup=(min(n, 256), 1, 1),
    )[0]


def envelop_mlx_metal(e1, e2):
    """Return float32 MLX amplitudes, using a custom Metal forward kernel.

    The forward pass runs on a Metal GPU; derivatives are not implemented.
    Noncontiguous MLX input views are read directly using their strides.
    Inputs are expected to be finite; float64 inputs are converted to float32.
    """
    e1, e2 = _prepare_inputs(e1, e2)
    return _envelope_metal(e1, e2)
