# 性能测试

[English](../en/performance.md) · [简体中文](performance.md) · [文档](index.md)

## 先导场线性组合性能（v0.4.0）

以下测量调用公开接口，先导场和两列电流为常驻设备的 FP32 数组；全流程另外计算最大包络。每组预热 3 次，
同步测量 9 次并取中位数，不包含文件加载、设备传输和首次编译。CPU 线性组合使用 BLAS；BLAS 线程上限与
Numba 包络线程数在 M5 上均为 10，服务器上均为 32；服务器 CPU 未绑定核心。

| 数据与后端 | 体素数 × 先导场电极列数 | 线性组合 | 线性组合 + 包络 |
| --- | ---: | ---: | ---: |
| M5 CPU，Numba / BLAS | 1,328,756 × 75 | 24.54 ms | 26.73 ms |
| M5 Metal | 1,328,756 × 75 | 10.16 ms | 10.18 ms |
| Xeon CPU，Numba / BLAS | 135,707 × 75 | 4.49 ms | 6.33 ms |
| RTX 2080 Ti，CuPy | 135,707 × 75 | 0.419 ms | 0.451 ms |

两台设备使用的是**不同的真实先导场**，不能直接用表中数据比较跨设备加速比。M5 测试采用已有电极电流配置，
其中 16 列非零；计时仍计算全部 75 列。Metal 的 E1/E2 与已保存电场的最大绝对差分别为
4.77e-7 和 3.58e-7 V/m。服务器使用固定种子的随机电流进行性能测试，并对 4,096 个采样行与 FP64 比较；
最大绝对误差除以对应绝对乘积和为 2.43e-7。随机电流不代表物理刺激方案。

测量记录：[M5 CPU](../../benchmark_results/leadfield_mac_numba_2026-11-08.json) ·
[M5 Metal](../../benchmark_results/leadfield_mac_metal_2026-11-08.json) ·
[服务器 CPU](../../benchmark_results/leadfield_server_numba_2026-11-08.json) ·
[服务器 CUDA](../../benchmark_results/leadfield_server_cupy_2026-11-08.json)。
`benchmarks/benchmark_leadfield.py --help` 可查看输入与计时选项；脚本需要 `threadpoolctl`，真实先导场文件不包含在仓库中。

## 方向包络性能（v0.3.0）

![真实头模型电场的方向包络性能](../../benchmark_results/directional_real_head_all_methods.png)

两台设备使用同一对真实头模型 FP32 电场，各包含 1,328,756 个体素。每个体素的方向为可复现生成的随机单位向量，
不代表解剖方向。所有方法均与同一 FP32 输入的 float64 计算结果比较；下表涉及的真实头模型测试方法中，
全部方法的最大绝对误差不超过 2.56e-7 V/m。

| 方法 | 耗时中位数 | 次/秒 |
| --- | ---: | ---: |
| Apple M5：Numba CPU，10 线程 | 0.616 ms | 1,623 |
| Apple M5：Metal GPU | 0.688 ms | 1,454 |
| Xeon：Numba CPU，32 线程 | 1.369 ms | 731 |
| RTX 2080 Ti：CuPy CUDA | 0.168 ms | 5,959 |

计时调用公开接口，每组预热 5 次，随机排序并同步测量 31 次；不计输入准备、设备传输和编译。CPU 与 GPU
分别在独立进程中测量；服务器 CPU 未绑定核心。耗时会受机器负载影响。合成输入规模从 1,000 到 2,000,000
个体素；图中真实电场点与合成输入曲线分开显示。

| 平台 | CPU | GPU | CPU / GPU 对比 |
| --- | --- | --- | --- |
| Apple M5 | [PDF](../../benchmark_results/directional_mac_cpu_performance.pdf) · [PNG](../../benchmark_results/directional_mac_cpu_performance.png) | [PDF](../../benchmark_results/directional_mac_gpu_performance.pdf) · [PNG](../../benchmark_results/directional_mac_gpu_performance.png) | [PDF](../../benchmark_results/directional_mac_cpu_gpu_comparison.pdf) · [PNG](../../benchmark_results/directional_mac_cpu_gpu_comparison.png) |
| Xeon / RTX 2080 Ti | [PDF](../../benchmark_results/directional_server_cpu_performance.pdf) · [PNG](../../benchmark_results/directional_server_cpu_performance.png) | [PDF](../../benchmark_results/directional_server_gpu_performance.pdf) · [PNG](../../benchmark_results/directional_server_gpu_performance.png) | [PDF](../../benchmark_results/directional_server_cpu_gpu_comparison.pdf) · [PNG](../../benchmark_results/directional_server_cpu_gpu_comparison.png) |

[跨设备排行榜 PDF](../../benchmark_results/directional_real_head_all_methods.pdf) ·
[优化示意图 PDF](../../benchmark_results/directional_optimization.pdf) ·
[可编辑示意图](../../benchmark_results/directional_optimization.drawio)

测量数据：[M5 CPU](../../benchmark_results/directional_mac_cpu.json)、
[M5 GPU](../../benchmark_results/directional_mac_gpu.json)、
[服务器 CPU](../../benchmark_results/directional_server_cpu.json)和
[服务器 GPU](../../benchmark_results/directional_server_gpu.json)。JSON 记录逐次耗时、输入与源码哈希及数值误差。
`benchmarks/benchmark_directional_suite.py` 负责测量；`benchmarks/plot_directional.py` 检查输入和源码一致性并重绘图表。
真实头模型电场不包含在仓库中。

复现时，在两台设备上准备同一对 FP32 电场数组，分别在独立进程中测量 CPU 和 GPU。例如在 M5 上运行：

```bash
NUMBA_NUM_THREADS=10 python benchmarks/benchmark_directional_suite.py \
  --backends numpy numba_serial numba_parallel jax_cpu mlx_cpu \
  --real-inputs /path/to/e1.npy /path/to/e2.npy --output directional_mac_cpu.json
NUMBA_NUM_THREADS=10 python benchmarks/benchmark_directional_suite.py \
  --backends mlx_gpu metal torch_gpu torch_compiled \
  --real-inputs /path/to/e1.npy /path/to/e2.npy --output directional_mac_gpu.json
```

CUDA 服务器使用 `NUMBA_NUM_THREADS=32`，CPU 后端指定 `--backends numpy numba_serial numba_parallel jax_cpu`，
GPU 后端指定 `--backends cupy torch_gpu torch_compiled`。将四份结果复制到同一台机器后重绘：

```bash
python benchmarks/plot_directional.py \
  --mac-cpu directional_mac_cpu.json --mac-gpu directional_mac_gpu.json \
  --server-cpu directional_server_cpu.json --server-gpu directional_server_gpu.json \
  --output-dir benchmark_outputs
```

运行需要相应后端依赖、Matplotlib 和对应 GPU 设备。绘图脚本会检查输入和源码哈希是否一致。

## 最大包络测试设置

测试使用同一组真实头模型电场：两组 FP32 数组，各含 **1,328,756 个体素**。一次求解计算全部体素的包络，图表中的“次/秒”由单次耗时中位数换算，数值取整数。

- **本机**：Apple M5，Numba 并行测试使用 10 线程；GPU 使用 Apple Metal。
- **服务器**：双路 Intel Xeon Gold 6230 和 NVIDIA RTX 2080 Ti；Numba 并行测试使用 32 线程。
- **计时**：预热 5 次、随机顺序同步测量 31 次；输入准备、设备传输和首次编译不计入；测试直接调用后端实现，CPU 与 GPU 分别运行。
- **校验**：所有方法使用相同输入，对照基于同一 FP32 输入的 NumPy float64 结果。服务器 CPU 进程限定在 32 个不同物理核，JAX 在该范围内由运行时管理线程。

## 真实头模型结果

![真实头模型求解性能](../../benchmark_results/real_head_all_methods.png)

| Apple M5 | 次/秒 | Xeon / RTX 2080 Ti | 次/秒 |
| --- | ---: | --- | ---: |
| Metal GPU | 1,745 | CuPy GPU，非缩放版 | 8,476 |
| MLX GPU，fast | 667 | CuPy GPU，缩放版 | 8,456 |
| Numba CPU，10 线程 | 475 | PyTorch GPU，编译 | 1,799 |
| PyTorch GPU，编译 | 459 | JAX GPU | 873 |
| JAX CPU | 237 | Numba CPU，32 线程 | 671 |
| MLX GPU | 147 | PyTorch GPU，eager | 353 |
| MLX CPU，fast | 145 | Numba CPU，1 线程 | 39 |
| Numba CPU，1 线程 | 99 | JAX CPU | 23 |
| MLX CPU | 45 | NumPy CPU | 2 |
| PyTorch GPU，eager | 42 | — | — |
| NumPy CPU | 7 | — | — |

PyTorch 测量使用原始基准公式；CuPy 非缩放版和 MLX-fast 是面向常见幅值的对照实现。图中其余缩放实现使用稳健求解公式。结果反映所列软硬件、线程数和输入下的性能。

[排行榜 PDF](../../benchmark_results/real_head_all_methods.pdf) ·
[优化示意图 PDF](../../benchmark_results/envelope_optimization.pdf) ·
[可编辑示意图](../../benchmark_results/envelope_optimization.drawio)

## 各平台图表

| 平台 | CPU | GPU | CPU / GPU 对比 |
| --- | --- | --- | --- |
| Apple M5 | [PDF](../../benchmark_results/cpu_performance.pdf) · [PNG](../../benchmark_results/cpu_performance.png) | [PDF](../../benchmark_results/gpu_performance.pdf) · [PNG](../../benchmark_results/gpu_performance.png) | [PDF](../../benchmark_results/cpu_gpu_comparison.pdf) · [PNG](../../benchmark_results/cpu_gpu_comparison.png) |
| Xeon / RTX 2080 Ti | [PDF](../../benchmark_results/server_cpu_performance.pdf) · [PNG](../../benchmark_results/server_cpu_performance.png) | [PDF](../../benchmark_results/server_gpu_performance.pdf) · [PNG](../../benchmark_results/server_gpu_performance.png) | [PDF](../../benchmark_results/server_cpu_gpu_comparison.pdf) · [PNG](../../benchmark_results/server_cpu_gpu_comparison.png) |

平台图包含不同规模合成输入的吞吐量、耗时和数值误差，以及真实头模型的结果。[优化说明](optimizations.md)介绍 Metal 和 CUDA 内核的计算方式。

## 数据与绘图

测量数据保存为 JSON，包含逐次耗时、误差、软硬件信息、输入哈希和源码哈希：

- Apple M5：[CPU](../../benchmark_results/cpu_measurements_jax_2026-11-03.json) ·
  [GPU](../../benchmark_results/gpu_measurements_torch_compiled_2026-11-03.json)
- Xeon / RTX 2080 Ti：[CPU](../../benchmark_results/server_cpu_base_final.json) ·
  [CPU 32 线程](../../benchmark_results/server_cpu32_final.json) ·
  [GPU](../../benchmark_results/server_gpu_final.json)

使用 `python -m pip install matplotlib` 安装 Matplotlib，然后在项目根目录运行以下命令重新绘制排行榜：

```bash
python benchmarks/plot_real_head_all.py \
  --local-cpu benchmark_results/cpu_measurements_jax_2026-11-03.json \
  --local-gpu benchmark_results/gpu_measurements_torch_compiled_2026-11-03.json \
  --server-cpu benchmark_results/server_cpu_base_final.json \
  --server-cpu32 benchmark_results/server_cpu32_final.json \
  --server-gpu benchmark_results/server_gpu_final.json \
  --output-dir benchmark_outputs
```

`benchmarks/plot_cpu_gpu.py` 和 `benchmarks/plot_server_cpu_gpu.py` 分别绘制两台机器的平台图；运行脚本并传入 `--help`
可查看参数。`benchmarks/benchmark_cpu_gpu.py` 可测量合成数据，也可输入一对 `(N, 3)` `.npy`
电场。`benchmarks/benchmark_server_cpu_gpu.py` 需要一对电场，并通过 `--existing-cupy-source` 指定原始 CuPy 基准源码；参数详见
`--help`。真实头模型电场不包含在仓库中。
