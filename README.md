<h1 align="center">Fast TIS Envelope</h1>

<div align="center">

**A fast, portable solver for maximum and directional temporal interference stimulation envelopes.**

[![Version: 0.4.0](https://img.shields.io/badge/Version-0.4.0-5D5FEF)](docs/en/release_v0.4.0.md)
[![License: GPL-3.0-only](https://img.shields.io/badge/License-GPL--3.0--only-blue)](LICENSE)
[![Python: 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![CPU: Numba](https://img.shields.io/badge/CPU-Numba-00A3E0)](docs/en/optimizations.md)
[![GPU: Metal](https://img.shields.io/badge/GPU-Metal-333333?logo=apple&logoColor=white)](docs/en/installation.md)
[![GPU: CUDA](https://img.shields.io/badge/GPU-CUDA-76B900?logo=nvidia&logoColor=white)](docs/en/installation.md)

[English](README.md) · [简体中文](README_zh.md) · [Documentation](docs/en/index.md) ·
[Optimizations](docs/en/optimizations.md) · [Performance](docs/en/performance.md)

🧠 **TIS envelope** · ⚙️ **Multithreaded CPU** · ⚡ **Metal / CUDA** · 🐍 **Unified Python API**

</div>

## ⚡ Performance

### Maximum envelope

![Real-head envelope solver performance](benchmark_results/real_head_all_methods.png)

On 1,328,756 real-head voxels, the Metal kernel reached **1,745 calls/s** on Apple M5 and the scaled
CuPy kernel reached **8,456 calls/s** on an RTX 2080 Ti. Numba reached **475 calls/s** with 10
threads on M5 and **671 calls/s** with 32 threads on the Xeon server.

Measurements use FP32 inputs and synchronized forward calls, with 5 warmups and the median of 31
samples. Input preparation, transfer and initial compilation are excluded. CPU and GPU runs were
measured separately. Timings measure backend calls directly. The figure includes the historical
PyTorch baseline formula; details and measurements are in [Performance](docs/en/performance.md).

### Directional envelope

![Directional envelope performance](benchmark_results/directional_real_head_all_methods.png)

On the same real-head fields with per-voxel random unit directions, Metal reached **1,454 calls/s**
on M5 and CuPy reached **5,959 calls/s** on RTX 2080 Ti. These timings use the public API and
exclude preparation, transfer and compilation. Directions are synthetic, not anatomical; the
measurement conditions and errors are in [Performance](docs/en/performance.md).

## 🧠 Features

- Compute two carrier fields from a leadfield and electrode-current matrix.
- Compute maximum or per-voxel directional TIS envelope amplitudes from paired 3-D fields.
- One Python function for NumPy, Numba, JAX, PyTorch, MLX, Metal and CuPy.
- Select the backend and device explicitly, or use automatic dispatch.
- Scaled maximum-envelope arithmetic for zero, opposite, nearly equal and widely differing fields.
- Numba CPU parallelism and fused, per-voxel Metal and CUDA kernels.
- Optional JIT or graph compilation; optional GPU dependencies are loaded on demand.

## 🔬 Algorithm and optimization

![Envelope solver and kernel fusion](benchmark_results/envelope_optimization.png)

The maximum-envelope solver scales and orients each field pair before evaluating the applicable
geometric case. The directional solver projects both fields onto the supplied unit direction and
computes twice the smaller absolute projection. Both return one amplitude per voxel.

![Directional envelope and kernel fusion](benchmark_results/directional_optimization.png)

[Directional editable draw.io](benchmark_results/directional_optimization.drawio) ·
[Directional vector PDF](benchmark_results/directional_optimization.pdf)

[Algorithm](docs/en/algorithm.md) · [Optimization guide](docs/en/optimizations.md) ·
[Editable draw.io](benchmark_results/envelope_optimization.drawio) ·
[Vector PDF](benchmark_results/envelope_optimization.pdf)

## 📦 Installation

The distribution and Python import are named `fast_tis_envelope`. Python 3.9+ is required. Install
from the project root with `python -m pip install .`, or build a wheel:

```bash
python -m pip wheel . --no-deps -w dist
python -m pip install ./dist/fast_tis_envelope-0.4.0-py3-none-any.whl
```

For CPU acceleration or Apple Metal, install the corresponding extra:

```bash
python -m pip install './dist/fast_tis_envelope-0.4.0-py3-none-any.whl[cpu]'
python -m pip install './dist/fast_tis_envelope-0.4.0-py3-none-any.whl[metal]'
```

NVIDIA CUDA uses CuPy; choose a CuPy build compatible with the CUDA environment. JAX and PyTorch are
optional. See [installation](docs/en/installation.md) for CUDA, optional extras and source
installation.

## 🚀 Quick start

```python
import numpy as np
from fast_tis_envelope import envelope

e1 = np.array([[1., 0., 0.], [1., 0., 0.]], dtype=np.float32)
e2 = np.array([[0., 1., 0.], [1., 0., 0.]], dtype=np.float32)

result = envelope(e1, e2)  # maximum: [1.4142135, 2.0]
n = np.array([[1., 0., 0.], [1., 0., 0.]], dtype=np.float32)
directional = envelope(e1, e2, n)  # directional: [0.0, 2.0]
```

For fields and optional unit directions of shape `(N, 3)`, the result has shape `(N,)`. Directions
must already be unit vectors in the field coordinate system; the function does not normalize or
check them. Host arrays use Numba on CPU when available, otherwise NumPy. Native framework arrays
use their own backend.

### Fields from a leadfield

```python
from fast_tis_envelope import fields_from_leadfield, envelope

# leadfield: (3*N, K) or (N, 3, K); currents: (K, 2)
e1, e2 = fields_from_leadfield(leadfield, currents)
maximum = envelope(e1, e2)
directional = envelope(e1, e2, n)
```

The current rows follow the leadfield electrode columns, and the two columns represent the two
carriers. Use consistent physical units; no unit conversion or reference electrode is added.

## 🐍 Python API

```python
from fast_tis_envelope import envelope, resolve_backend

result = envelope(e1, e2, backend="numba", device="cpu", parallel=True)
result = envelope(e1, e2, backend="metal", device="mps:0")
result = envelope(e1, e2, backend="cupy", device="cuda:0")
result = envelope(e1, e2, backend="torch", device="cuda:0", compile=True)
print(resolve_backend(e1, e2, backend="auto", device="auto"))
```

Device indices start at zero and follow the devices visible to the selected framework. Explicit
placement transfers inputs as needed. See [usage](docs/en/usage.md) for input types, precision,
compilation and device selection.

## 📖 Documentation

- [Installation](docs/en/installation.md): wheel, source and backend dependencies.
- [Usage](docs/en/usage.md): API, device selection and compilation.
- [Algorithm](docs/en/algorithm.md): maximum and directional envelopes.
- [Optimizations](docs/en/optimizations.md): numerical formulation, parallelism and fused kernels.
- [Performance](docs/en/performance.md): hardware, measurements, figures and reproduction.
- [v0.4.0 release notes](docs/en/release_v0.4.0.md): leadfield projection, externalized GPU
  kernels and validation.
- [v0.3.0 release notes](docs/en/release_v0.3.0.md): directional envelope release.
- [Version 0.1.0](https://github.com/ayakacxy/TIS_envelope/releases/tag/v0.1.0): original JAX
  release.

## 📄 Citation and license

If you use this software, please cite **Chen et al., “Multi-Channel Temporal Interference Retinal
Stimulation Based on Reinforcement Learning,” IEEE JBHI, 2026, 30(3): 2101–2112**,
[doi:10.1109/JBHI.2025.3605434](https://doi.org/10.1109/JBHI.2025.3605434).

```bibtex
@article{chen2026multi,
  title   = {{Multi-Channel Temporal Interference Retinal Stimulation Based on Reinforcement Learning}},
  author  = {Chen, Xiayu and Chan, Wennan and Meng, Yingqiang and Liu, Runze and
             Yu, Yueyi and Hu, Sheng and Han, Jijun and Wang, Xiaoxiao and
             Zhou, Jiawei and Qiu, Bensheng and Wang, Yanming},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  year    = {2026},
  volume  = {30},
  number  = {3},
  pages   = {2101--2112},
  month   = mar,
  doi     = {10.1109/JBHI.2025.3605434}
}
```

Fast TIS Envelope is licensed under [GNU GPL v3.0 only](LICENSE). The original v1 snapshot retains
its [MIT license](licenses/LICENSE-v1-MIT.txt).
