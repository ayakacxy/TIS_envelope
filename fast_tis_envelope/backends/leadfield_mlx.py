"""Full-float32 MLX and fused Metal electrode projection."""
import mlx.core as mx


from .._kernels import load_kernel


@mx.compile
def project_mlx(a, currents):
    # MLX GPU matmul can use TF32 by default. Reductions retain FP32 input
    # precision and also provide an ordinary differentiable MLX operation.
    x = mx.sum(a * currents[:, 0], axis=1)
    y = mx.sum(a * currents[:, 1], axis=1)
    return mx.stack([x, y], axis=1)


_kernel = mx.fast.metal_kernel(
    name='tis_leadfield_pair_fp32',
    input_names=['a', 'currents'],
    output_names=['out'],
    ensure_row_contiguous=False,
    source=load_kernel(__package__, 'leadfield_pair.metal'),
)


def project_metal(a, currents):
    rows = a.shape[0]
    if not rows:
        return mx.zeros((0, 2), dtype=mx.float32)
    threads = rows * 32
    return _kernel(inputs=[a, currents], output_shapes=[(rows, 2)], output_dtypes=[mx.float32],
                   grid=(((threads + 255)//256)*256, 1, 1), threadgroup=(256, 1, 1))[0]
