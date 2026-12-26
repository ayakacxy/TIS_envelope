<h1 align="center">Fast TIS Envelope</h1>

<div align="center">

**快速、跨平台的时域干涉刺激最大包络与方向包络求解器。**

[![Version: 0.4.0](https://img.shields.io/badge/Version-0.4.0-5D5FEF)](docs/zh-CN/release_v0.4.0.md)
[![License: GPL-3.0-only](https://img.shields.io/badge/License-GPL--3.0--only-blue)](LICENSE)
[![Python: 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![CPU: Numba](https://img.shields.io/badge/CPU-Numba-00A3E0)](docs/zh-CN/optimizations.md)
[![GPU: Metal](https://img.shields.io/badge/GPU-Metal-333333?logo=apple&logoColor=white)](docs/zh-CN/installation.md)
[![GPU: CUDA](https://img.shields.io/badge/GPU-CUDA-76B900?logo=nvidia&logoColor=white)](docs/zh-CN/installation.md)

[English](README.md) · [简体中文](README_zh.md) · [文档](docs/zh-CN/index.md) ·
[优化实现](docs/zh-CN/optimizations.md) · [性能测试](docs/zh-CN/performance.md)

🧠 **TIS 包络** · ⚙️ **多线程 CPU** · ⚡ **Metal / CUDA** · 🐍 **统一 Python 接口**

</div>

## ⚡ 性能

### 最大包络

![真实头模型包络求解性能](benchmark_results/real_head_all_methods.png)

在 1,328,756 个真实头模型体素上，Apple M5 的 Metal 内核达到 **1,745 次/秒**，RTX 2080 Ti 的缩放版 CuPy 内核达到 **8,456
次/秒**。Numba 在 M5 上使用 10 线程达到 **475 次/秒**，在 Xeon 服务器上使用 32 线程达到 **671 次/秒**。

测量使用 FP32 输入和同步的前向计算，预热 5 次后取 31 次测量的中位数；不包含输入准备、传输和首次编译。CPU 与 GPU 分别测量，计时直接调用各后端。图中的 PyTorch
使用历史基准公式；测试数据与条件见[性能文档](docs/zh-CN/performance.md)。

### 方向包络

![方向包络性能](benchmark_results/directional_real_head_all_methods.png)

使用同一组真实头模型电场和逐体素随机单位方向时，M5 的 Metal 达到 **1,454 次/秒**，RTX 2080 Ti 的 CuPy 达到 **5,959 次/秒**。
测量调用公开接口，不包含输入准备、传输和编译。方向是合成的，并非解剖方向；测量条件和误差见[性能文档](docs/zh-CN/performance.md)。

## 🧠 功能

- 根据先导场和电极电流矩阵计算两组载波电场。
- 从两组三维电场计算最大或逐点方向 TIS 包络幅值。
- 通过统一 Python 函数调用 NumPy、Numba、JAX、PyTorch、MLX、Metal 和 CuPy。
- 自动选择后端，也可指定后端和设备编号。
- 最大包络使用缩放计算处理零场、反向、近相等和幅值差异较大的电场。
- 支持 Numba CPU 并行，以及逐体素并行的 Metal 和 CUDA 融合内核。
- 支持 JIT 或计算图编译；可选 GPU 依赖按需加载。

## 🔬 算法与优化

![包络求解与算子融合示意图](benchmark_results/envelope_optimization.png)

最大包络求解器对每组电场进行缩放和方向调整，再根据几何条件选择结果。方向包络求解器将两组电场投影到指定单位方向，取绝对投影较小值的两倍。两者均逐体素输出一个幅值。

![方向包络与融合内核](benchmark_results/directional_optimization.png)

[方向包络可编辑 draw.io](benchmark_results/directional_optimization.drawio) ·
[方向包络矢量 PDF](benchmark_results/directional_optimization.pdf)

[算法原理](docs/zh-CN/algorithm.md) · [优化说明](docs/zh-CN/optimizations.md) ·
[可编辑 draw.io](benchmark_results/envelope_optimization.drawio) ·
[矢量 PDF](benchmark_results/envelope_optimization.pdf)

## 📦 安装

Python 发行包和导入名均为 `fast_tis_envelope`，需要 Python 3.9 或更新版本。在项目根目录运行 `python -m pip install .`，也可以构建
wheel：

```bash
python -m pip wheel . --no-deps -w dist
python -m pip install ./dist/fast_tis_envelope-0.4.0-py3-none-any.whl
```

需要 CPU 加速或 Apple Metal 时，选择相应依赖：

```bash
python -m pip install './dist/fast_tis_envelope-0.4.0-py3-none-any.whl[cpu]'
python -m pip install './dist/fast_tis_envelope-0.4.0-py3-none-any.whl[metal]'
```

NVIDIA CUDA 使用 CuPy，请按 CUDA 环境选择对应构建。JAX 和 PyTorch
均为可选依赖。CUDA、其他依赖和源码安装方法见[安装说明](docs/zh-CN/installation.md)。

## 🚀 快速开始

```python
import numpy as np
from fast_tis_envelope import envelope

e1 = np.array([[1., 0., 0.], [1., 0., 0.]], dtype=np.float32)
e2 = np.array([[0., 1., 0.], [1., 0., 0.]], dtype=np.float32)

result = envelope(e1, e2)  # 最大包络：[1.4142135, 2.0]
n = np.array([[1., 0., 0.], [1., 0., 0.]], dtype=np.float32)
directional = envelope(e1, e2, n)  # 方向包络：[0.0, 2.0]
```

输入电场和可选单位方向的形状均为 `(N, 3)`，输出形状为 `(N,)`。方向必须是与电场处于同一坐标系的单位向量；函数不会检查或归一化。主机数组默认使用 Numba CPU，未安装时使用 NumPy；框架数组默认使用其自身后端。

### 由先导场计算电场

```python
from fast_tis_envelope import fields_from_leadfield, envelope

# 先导场：(3*N, K) 或 (N, 3, K)；电流：(K, 2)
e1, e2 = fields_from_leadfield(leadfield, currents)
maximum = envelope(e1, e2)
directional = envelope(e1, e2, n)
```

电流矩阵的行与先导场电极列一一对应，两列分别代表两组载波。输入单位须相互匹配，函数不会自动换算单位或添加参考电极。

## 🐍 Python 接口

```python
from fast_tis_envelope import envelope, resolve_backend

result = envelope(e1, e2, backend="numba", device="cpu", parallel=True)
result = envelope(e1, e2, backend="metal", device="mps:0")
result = envelope(e1, e2, backend="cupy", device="cuda:0")
result = envelope(e1, e2, backend="torch", device="cuda:0", compile=True)
print(resolve_backend(e1, e2, backend="auto", device="auto"))
```

设备编号从 0 开始，按对应框架可见的设备顺序编号。显式选择设备时，输入会按需迁移。输入类型、精度、编译和设备选择见[使用说明](docs/zh-CN/usage.md)。

## 📖 文档

- [安装说明](docs/zh-CN/installation.md)：wheel、源码与后端依赖。
- [使用说明](docs/zh-CN/usage.md)：接口、设备选择与编译。
- [算法原理](docs/zh-CN/algorithm.md)：最大包络与方向包络。
- [优化实现](docs/zh-CN/optimizations.md)：数值计算、并行与融合内核。
- [性能测试](docs/zh-CN/performance.md)：硬件、测量、图表与复现。
- [v0.4.0 更新说明](docs/zh-CN/release_v0.4.0.md)：先导场线性组合、独立 GPU 内核与验证。
- [v0.3.0 更新说明](docs/zh-CN/release_v0.3.0.md)：方向包络版本变化与验证。
- [v0.1.0 版本](https://github.com/ayakacxy/TIS_envelope/releases/tag/v0.1.0)：原始 JAX 版本。

## 📄 引用与许可

使用本项目时，请引用 **Chen 等，Multi-Channel Temporal Interference Retinal Stimulation Based on Reinforcement
Learning，IEEE JBHI，2026，30(3):
2101–2112**，[doi:10.1109/JBHI.2025.3605434](https://doi.org/10.1109/JBHI.2025.3605434)。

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

Fast TIS Envelope 采用 [GNU GPL v3.0 only](LICENSE)。原始 v1 快照保留其 [MIT 许可](licenses/LICENSE-v1-MIT.txt)。
