# Fast TIS Envelope v0.4.0

[English](../en/release_v0.4.0.md) · [简体中文](release_v0.4.0.md) ·
[文档](index.md)

## 更新内容

- 新增 `fields_from_leadfield(leadfield, currents, *, backend="auto", device="auto")`，支持从
  `(3*N, K)` 或 `(N, 3, K)` 先导场与 `(K, 2)` 电极电流矩阵计算两组载波电场 `(e1, e2)`，覆盖
  NumPy、Numba、JAX、PyTorch、MLX、Apple Metal 和 CuPy CUDA 后端。
- 为 Apple Metal 新增融合两组电流的逐行 FP32 投影内核（`leadfield_pair.metal`），并在 MLX 后端
  采用编译的 FP32 数组归约，避免默认 GPU 矩阵乘法的 TF32 精度损失。
- 将所有内嵌于 Python 后端模块中的 CUDA（`.cuh`）与 Metal（`.metal`）GPU 内核源码抽离至
  `fast_tis_envelope/backends/kernels/`，通过 `fast_tis_envelope._kernels` 按需加载。
- 补充先导场线性组合与包络联调单元测试（`tests/test_leadfield.py`）、基准脚本
  （`benchmarks/benchmark_leadfield.py`）、真实先导场测量记录及中英文文档。

电流矩阵的每一行须与先导场电极列顺序对应，并使用一致的物理单位；函数不会转换单位、添加参考电极或强制电流平衡。
详见[使用说明](usage.md)和[优化实现](optimizations.md)。

## 验证

已在 Apple M5 上通过 NumPy、Numba、JAX、PyTorch、MLX 和 Apple Metal 的完整单元测试，覆盖先导场投影、
与最大/方向包络的衔接、非连续视图、自动微分校验及隔离 wheel 安装测试。真实先导场基准已在 Apple M5 与配备
RTX 2080 Ti 的双路 Xeon Gold 6230 服务器上测得，测量条件、误差检查与数据记录见[性能文档](performance.md)。

## 安装

从 [v0.4.0 Release](https://github.com/ayakacxy/TIS_envelope/releases/tag/v0.4.0) 下载 wheel：

```bash
python -m pip install fast_tis_envelope-0.4.0-py3-none-any.whl
```

后端依赖和源码安装方式见[安装说明](installation.md)。
