# Fast TIS Envelope v0.3.0

[English](../en/release_v0.3.0.md) · [简体中文](release_v0.3.0.md) ·
[文档](index.md)

## 更新内容

- `envelope(e1, e2, n)` 按每个体素指定的单位方向计算包络；`envelope(e1, e2)` 继续计算最大包络。
- 方向包络支持现有 NumPy、Numba、JAX、PyTorch、MLX、Metal 和 CuPy 后端与设备选项，包括 Numba 并行和可选的 PyTorch 编译。
- 新增逐体素融合的 Numba CPU、Metal 和 CuPy CUDA 方向包络内核。
- 补充方向包络的基准数据、CPU 和 GPU 图表、可编辑优化示意图，以及中英文文档。

方向输入形状为 `(N, 3)`，与电场相同。每行必须是与电场处于同一坐标系的有限单位向量；求解器不会归一化或检查单位长度。
不接受单个 `(3,)` 方向。详见[使用说明](usage.md)和[算法原理](algorithm.md)。

## 验证

测试套件已在 Apple M5 和配备 RTX 2080 Ti 的双路 Xeon Gold 6230 服务器上运行。方向包络性能测试覆盖合成电场，
以及两台设备上同一对包含 1,328,756 个体素的真实头模型电场。逐体素方向为基准测试生成，并非来自解剖数据。
测试方法、误差、计时和测量记录见[性能文档](performance.md)。

## 安装

从 [v0.3.0 Release](https://github.com/ayakacxy/TIS_envelope/releases/tag/v0.3.0) 下载 wheel：

```bash
python -m pip install fast_tis_envelope-0.3.0-py3-none-any.whl
```

后端依赖和源码安装方式见[安装说明](installation.md)。
