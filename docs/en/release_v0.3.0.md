# Fast TIS Envelope v0.3.0

[English](release_v0.3.0.md) · [简体中文](../zh-CN/release_v0.3.0.md) ·
[Documentation](index.md)

## What's new

- `envelope(e1, e2, n)` computes the envelope along a unit direction supplied for each voxel;
  `envelope(e1, e2)` continues to compute the maximum envelope.
- Directional calculation supports the existing NumPy, Numba, JAX, PyTorch, MLX, Metal and CuPy
  backend and device options, including Numba parallelism and optional PyTorch compilation.
- New fused Numba CPU, Metal and CuPy CUDA directional kernels evaluate voxels independently.
- Directional benchmark data, CPU and GPU figures, and an editable optimization diagram accompany
  the English and Chinese documentation.

The direction input has shape `(N, 3)`, matching the fields. Each row must be a finite unit vector
in the same coordinate system as its field; the solver does not normalize or validate unit length.
A single `(3,)` vector is not accepted. See [usage](usage.md) and [algorithm](algorithm.md).

## Validation

The test suite was run on Apple M5 and on a dual Xeon Gold 6230 server with an RTX 2080 Ti. Directional
performance was measured on synthetic fields and the same 1,328,756-voxel real-head field pair on
both machines. The per-voxel directions were generated for the benchmark, not taken from anatomy.
See [performance](performance.md) for methods, errors, timings and measurement records.

## Installation

Download the wheel from the [v0.3.0 Release](https://github.com/ayakacxy/TIS_envelope/releases/tag/v0.3.0):

```bash
python -m pip install fast_tis_envelope-0.3.0-py3-none-any.whl
```

Backend dependencies and source installation are described in the [installation guide](installation.md).
