# Implementation optimizations

[English](optimizations.md) · [简体中文](../zh-CN/optimizations.md) · [Documentation](index.md)

## Maximum envelope

![Solver and kernel fusion](../../benchmark_results/envelope_optimization.png)

[Editable draw.io](../../benchmark_results/envelope_optimization.drawio) ·
[Vector PDF](../../benchmark_results/envelope_optimization.pdf)

- **Scaled arithmetic:** scale the two fields independently and normalize their difference to reduce
  overflow and underflow. The piecewise expression handles zero, equal and opposite fields.
- **Vectorized cases:** array implementations use masks and selection to evaluate the geometric
  cases over all voxels.
- **CPU parallelism:** Numba compiles serial and `prange` kernels. The caller can select parallel
  execution and control the thread pool.
- **Fused GPU kernels:** the Metal and CuPy CUDA implementations calculate one voxel per GPU thread,
  combining the case selection and envelope calculation in one custom kernel. Standalone `.cuh` and
  `.metal` sources live under `fast_tis_envelope/backends/kernels/` and are loaded via
  `fast_tis_envelope._kernels`.
- **Device execution:** keep framework arrays on their device across calls and synchronize when
  measuring throughput. Metal reads supported strided MLX views directly; CuPy's CUDA kernel copies
  noncontiguous inputs to a contiguous layout.

The figure's performance panel compares selected historical benchmark implementations, including the
original PyTorch eager formula. [Performance](performance.md) gives the measurement conditions.

## Directional envelope

![Directional envelope and kernel fusion](../../benchmark_results/directional_optimization.png)

[Editable draw.io](../../benchmark_results/directional_optimization.drawio) ·
[Vector PDF](../../benchmark_results/directional_optimization.pdf)

- **Projection:** each voxel computes two dot products, takes their absolute values and returns
  twice the smaller one. Directions are supplied per voxel and are not normalized by the solver.
- **CPU:** NumPy provides a vectorized reference; Numba fuses each voxel's operations in serial and
  `prange` kernels.
- **GPU:** Metal reads supported strided MLX views directly; CuPy converts noncontiguous inputs to
  contiguous FP32 arrays before its fused CUDA kernel. Both custom kernels are forward-only.
- **Other backends:** JAX and MLX compile their array operations; PyTorch supports eager execution
  and optional `torch.compile`.

The directional performance panel uses real-head fields and simulated per-voxel unit directions.
[Performance](performance.md) details the inputs, error checks and timing conditions.

## Leadfield projection

`fields_from_leadfield` multiplies a `(3*N, K)` leadfield by two current columns to form both
carrier fields. CPU uses the installed BLAS. CUDA uses CuPy matrix multiplication; Metal uses a
fused FP32 per-row reduction (`leadfield_pair.metal`) for both currents. MLX uses compiled array
reductions rather than GPU matmul, whose default TF32 mode can reduce input precision. PyTorch and
JAX use their array matrix multiplication. See [usage](usage.md) for input layout, units and
reference conventions.
