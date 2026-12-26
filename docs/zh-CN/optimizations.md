# 优化实现

[English](../en/optimizations.md) · [简体中文](optimizations.md) · [文档](index.md)

## 最大包络

![包络求解与融合内核](../../benchmark_results/envelope_optimization.png)

[可编辑 draw.io](../../benchmark_results/envelope_optimization.drawio) ·
[矢量 PDF](../../benchmark_results/envelope_optimization.pdf)

- **缩放计算**：分别缩放两组电场，并对差向量归一化，减少上溢与下溢；分段公式处理零场、相等和反向电场。
- **掩码并行**：数组实现通过掩码和选择操作，批量计算各体素的几何条件。
- **CPU 并行**：Numba 编译串行和 `prange` 并行内核，支持选择执行方式和设置线程池。
- **GPU 融合内核**：Metal 和 CuPy CUDA 内核使用一个 GPU 线程处理一个体素，将条件判断与包络计算合并到单个
  自定义内核；独立 `.cuh` 与 `.metal` 源码存放于 `fast_tis_envelope/backends/kernels/`，通过
  `fast_tis_envelope._kernels` 按需加载。
- **设备执行**：框架数组可跨调用保留在设备上，吞吐量测量时再同步。Metal 直接读取支持的非连续 MLX 视图；CuPy CUDA 内核会将非连续输入转换为连续布局。

图中的性能部分对比了部分历史基准实现，包括原始 PyTorch eager 公式。测量条件见[性能文档](performance.md)。

## 方向包络

![方向包络与融合内核](../../benchmark_results/directional_optimization.png)

[可编辑 draw.io](../../benchmark_results/directional_optimization.drawio) ·
[矢量 PDF](../../benchmark_results/directional_optimization.pdf)

- **投影计算**：每个体素计算两次点积，取绝对值后输出较小值的两倍。方向逐体素给定，求解器不进行归一化。
- **CPU**：NumPy 提供向量化参考实现；Numba 将每个体素的运算融合到串行和 `prange` 并行内核。
- **GPU**：Metal 直接读取支持的非连续 MLX 视图；CuPy 在运行融合 CUDA 内核前将非连续输入转换为连续的 FP32 数组。两种自定义内核仅支持前向计算。
- **其他后端**：JAX 和 MLX 编译数组运算；PyTorch 支持 eager 执行和可选的 `torch.compile`。

方向包络图中的性能部分使用真实头模型电场和模拟的逐体素单位方向；输入、误差校验和计时条件见[性能文档](performance.md)。

## 先导场线性组合

`fields_from_leadfield` 将 `(3*N, K)` 先导场与两列电流相乘，得到两组载波电场。CPU 使用安装环境中的 BLAS；
CUDA 使用 CuPy 矩阵乘法；Metal 使用融合两组电流的逐行 FP32 归约内核（`leadfield_pair.metal`）。MLX
使用编译的数组归约，避免 GPU 矩阵乘法默认 TF32 模式造成输入精度降低。PyTorch 和 JAX 使用各自的数组矩阵乘法。
输入布局、单位和参考电极约定见[使用说明](usage.md)。
