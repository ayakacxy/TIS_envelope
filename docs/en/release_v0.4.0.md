# Fast TIS Envelope v0.4.0

[English](release_v0.4.0.md) · [简体中文](../zh-CN/release_v0.4.0.md) ·
[Documentation](index.md)

## What's new

- Added `fields_from_leadfield(leadfield, currents, *, backend="auto", device="auto")` to compute
  paired carrier electric fields `(e1, e2)` from a `(3*N, K)` or `(N, 3, K)` leadfield and a
  `(K, 2)` current matrix across NumPy, Numba, JAX, PyTorch, MLX, Apple Metal and CuPy CUDA.
- Added a fused FP32 per-row Apple Metal leadfield projection kernel (`leadfield_pair.metal`) and
  compiled FP32 MLX array reductions that avoid default GPU matmul TF32 precision loss.
- Extracted all inline CUDA (`.cuh`) and Metal (`.metal`) GPU kernel sources from Python backend
  modules into `fast_tis_envelope/backends/kernels/`, loaded on demand via
  `fast_tis_envelope._kernels`.
- Added unit tests for leadfield projection and end-to-end envelope integration
  (`tests/test_leadfield.py`), leadfield benchmarks (`benchmarks/benchmark_leadfield.py`), real-head
  measurement records, and synchronized English and Simplified Chinese documentation.

Current rows must follow the leadfield electrode column order, with consistent physical units; the
solver does not convert units, add a reference electrode or enforce net current. See [usage](usage.md)
and [optimizations](optimizations.md).

## Validation

Verified across CPU (NumPy/Numba), JAX, PyTorch, MLX and Apple Metal on Apple M5, including
leadfield-to-envelope consistency, strided views, autograd checks and isolated wheel installation.
Real-head leadfield benchmarks were measured on Apple M5 and a dual Xeon Gold 6230 / RTX 2080 Ti
server; methods, error checks and measurement records are in [performance](performance.md).

## Installation

Download the wheel from the [v0.4.0 Release](https://github.com/ayakacxy/TIS_envelope/releases/tag/v0.4.0):

```bash
python -m pip install fast_tis_envelope-0.4.0-py3-none-any.whl
```

Backend dependencies and source installation are described in the
[installation guide](installation.md).
