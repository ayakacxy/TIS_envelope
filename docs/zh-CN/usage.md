# 使用说明

[English](../en/usage.md) · [简体中文](usage.md) · [文档](index.md)

## 输入与输出

```python
import numpy as np
from fast_tis_envelope import envelope

e1 = np.array([[1., 0., 0.], [1., 0., 0.]], dtype=np.float32)
e2 = np.array([[0., 1., 0.], [1., 0., 0.]], dtype=np.float32)
result = envelope(e1, e2)
print(result)  # [1.4142135 2.       ]
```

`e1` 和 `e2` 是同形状的有限实数数组 `(N, 3)`，每行是一处体素的三维电场。返回 `(N,)` 的最大包络幅值，单位与输入电场相同。函数假定输入有限，不额外扫描 NaN
和无穷值。计算定义见[算法原理](algorithm.md)。

## 逐点方向包络

将 `n` 作为第三个参数或关键字参数传入，就按每个体素指定的方向求解；不传 `n` 时仍计算最大包络。

```python
n = np.array([[1., 0., 0.], [1., 0., 0.]], dtype=np.float32)
result = envelope(e1, e2, n)  # [0., 2.]
```

`n` 必须是与电场同形状 `(N, 3)` 的有限实数数组。每行假定为与对应电场处于同一坐标系的单位向量；
函数不会归一化，也不会扫描单位长度或有限性。不接受单个 `(3,)` 方向。结果形状为 `(N,)`，单位与电场相同。
方向计算与最大包络共用后端、设备和选项。点积按后端精度计算，极端幅值或近乎抵消的投影可能溢出或损失精度。

## 从先导场计算载波电场

当电极电流变化时，可以使用 `fields_from_leadfield` 计算两组载波电场：

```python
from fast_tis_envelope import fields_from_leadfield, envelope

# K 个先导场电极列，两列载波电流
# leadfield：(3*N, K) 或 (N, 3, K)；currents：(K, 2)
e1, e2 = fields_from_leadfield(leadfield, currents, backend="numba")
maximum = envelope(e1, e2, backend="numba")
directional = envelope(e1, e2, n, backend="numba")
```

电流矩阵的两列分别对应两组载波电场。`(3*N, K)` 布局按 `体素0-x`、`体素0-y`、`体素0-z`、
`体素1-x` 的顺序排列行；电流的每一行必须与先导场对应列的电极一致。对于只包含非参考电极列的参考电极先导场，
应按非参考电极列的顺序传入电流，并沿用原先导场的参考约定。函数不会添加参考电极或强制电流平衡。

输入应为有限实数。函数不转换单位：例如先导场为 V/m per A 时，电流应使用 A；先导场为 V/m per mA 时使用 mA。
返回两组 `(N, 3)` 电场。重复使用 GPU 时，建议提前将先导场和电流放到设备上，避免每次调用重新传输。
NumPy/Numba 路径使用安装环境中的 BLAS 计算线性组合；BLAS 线程设置与包络求解的 Numba 线程池是两回事。

Metal 使用自定义 FP32 投影内核；MLX 使用 FP32 数组归约，避免其默认 GPU 矩阵乘法的 TF32 路径。
Metal 投影及 Metal、CuPy 包络自定义内核仅支持前向计算；如果需要贯穿投影和包络的梯度，应选择可微数组后端，
并注意包络在分段边界不可微。

## 选择后端

`envelope(e1, e2, n=None, *, backend="auto", device="auto", parallel=None, compile=False)` 提供以下后端：

| `backend` | 设备 | 返回类型 | 计算精度 |
| --- | --- | --- | --- |
| `numpy` | CPU | NumPy 数组 | float32 / float64 |
| `numba` | CPU | NumPy 数组 | float32 / float64 |
| `jax` | JAX CPU / GPU | JAX 数组 | 遵循 JAX 精度配置 |
| `torch` | CPU / CUDA / MPS | PyTorch 张量 | 至少 float32，取决于设备 |
| `mlx` | MLX CPU / Apple GPU | MLX 数组 | float32 |
| `metal` | Apple GPU | MLX 数组 | float32 |
| `cupy` | NVIDIA CUDA | CuPy 数组 | float32 |

CPU 的 NumPy 和 Numba 保留 float64，将低精度输入至少提升为 float32；MLX、Metal 和 CuPy 将输入转换为 float32。JAX 是否保留 float64
由 `jax_enable_x64` 控制。

默认的 `backend="auto"` 根据输入选择后端：

- NumPy 数组和列表等主机输入在 CPU 上运行，优先使用 Numba，未安装时使用 NumPy。
- JAX、PyTorch 和 CuPy 数组沿用各自的后端；MLX 数组在当前 MLX CPU 或 GPU 环境中分别选择 MLX 或 Metal。
- 主机输入指定 `device="gpu"` 时，优先选择可用的 CuPy/CUDA，否则选择 MLX/Metal。

使用 `resolve_backend` 查看选择结果：

```python
from fast_tis_envelope import resolve_backend

print(resolve_backend(e1, e2))  # numba 或 numpy
```

它返回后端名称；实际计算时还会检查设备是否可用。`resolve_backend` 只检查传给它的两个参数。调用 `envelope` 并提供 `n` 时，`n` 的数组框架也参与自动选择；混用不同框架的原生数组会报错。

## 选择设备

同时指定 `backend` 和 `device`：

```python
cpu = envelope(e1, e2, n, backend="numba", device="cpu", parallel=True)
apple = envelope(e1, e2, n, backend="metal", device="mps:0")
cuda = envelope(e1, e2, n, backend="cupy", device="cuda:0")
torch_cuda = envelope(e1, e2, backend="torch", device="cuda:0")
```

支持 `cpu`、`gpu`、`cuda`、`mps` 和 `metal`，也可添加从 0 开始的编号，如 `cuda:0`。`metal:0` 是 `mps:0` 的别名；MLX 和 MPS
使用编号 0。编号对应所选框架可见的设备顺序。选择不兼容或不可用的设备时会报错。

显式选择设备时，输入按需迁移，返回值位于选定设备；跨设备传输可能产生复制。不同框架的数组应先转换为同一框架。要重复计算，可先把输入放到目标设备，避免每次调用都传输数据。

## 并行与编译

Numba 默认在至少 50,000 行时使用并行内核；`parallel=True` 或 `False` 可覆盖此策略。启动 Python 前通过 `NUMBA_NUM_THREADS` 设置
Numba 的线程数。

```python
result = envelope(e1, e2, backend="torch", device="cuda:0", compile=True)
```

`compile=True` 启用 `torch.compile` 并缓存编译调用。Numba、JAX 和 MLX 使用各自的编译路径，Metal 和 CUDA
内核在首次使用时编译。首次调用和新形状的编译可能需要额外时间。

## GPU 同步

GPU 操作可能异步执行。测量耗时时应先预热，并在每次调用后同步对应设备：

```python
# CuPy：以 cuda:0 为例
import cupy as cp
with cp.cuda.Device(0):
    result = envelope(e1, e2, backend="cupy", device="cuda:0")
    cp.cuda.get_current_stream().synchronize()
```

JAX 可对结果调用 `block_until_ready()`；MLX 可使用 `mx.eval(result)`；PyTorch 使用
`torch.cuda.synchronize(result.device)` 或 `torch.mps.synchronize()`。

Metal 和 CuPy 自定义内核只支持前向计算。张量后端在分段边界和退化点的梯度不作保证。
