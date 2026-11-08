# 算法原理

[English](../en/algorithm.md) · [简体中文](algorithm.md) · [文档](index.md)

## 最大包络

对同一位置的两组三维电场 $\mathbf E_1$ 和 $\mathbf E_2$，求解器返回所有单位方向 $\mathbf n$ 上的最大调制包络幅值：

```math
A(\mathbf E_1,\mathbf E_2)
= 2\max_{\lVert\mathbf n\rVert=1}
\min\!\left(\left|\mathbf E_1\!\cdot\!\mathbf n\right|,
            \left|\mathbf E_2\!\cdot\!\mathbf n\right|\right).
```

每个体素独立求解。输入为两组形状 `(N, 3)` 的电场，输出为 `(N,)` 的包络幅值；如果电场的单位是 V/m，输出单位也是 V/m。

## 方向包络

对于每个体素给定的单位方向 $\mathbf n$，方向包络幅值为

```math
A_{\mathbf n}=2\min\!\left(|\mathbf E_1\!\cdot\!\mathbf n|,
                                |\mathbf E_2\!\cdot\!\mathbf n|\right).
```

令两个投影分别为 $a$ 和 $b$，等价形式为 $\left||a+b|-|a-b|\right|$。当两个投影异号时，
最外层绝对值不可省略。实现直接计算第一个表达式，结果不大于对应的最大包络。

## 最大包络的分段计算

将一组电场反向，使两者夹角不超过 90°，记调整后的电场为 $\mathbf a,\mathbf b$，并令 $\mathbf d=\mathbf a-\mathbf b$。当两者不相等时：

```math
A = \begin{cases}
2\lVert\mathbf b\rVert, & \mathbf b\cdot\mathbf d > 0,\\
2\lVert\mathbf a\rVert, & \mathbf a\cdot\mathbf d < 0,\\
\dfrac{2\lVert\mathbf b\times\mathbf d\rVert}{\lVert\mathbf d\rVert}, & \text{其他情况}.
\end{cases}
```

相等或反向的电场经方向调整后得到
$2\lVert\mathbf a\rVert$；任一电场为零时结果为零。实现中分别缩放两组电场，并对差向量归一化，再计算范数、投影和叉积，以减少中间运算的上溢与下溢。

## 实现方式

NumPy、JAX、PyTorch 和 MLX 使用数组操作表达分段条件；Numba、Metal 和 CuPy
内核按体素计算。方向包络的数组后端计算两次投影及其最小值；Numba、Metal 和 CuPy 也提供逐体素融合内核。各后端遵循相同定义，设备、精度和编译选项见[使用说明](usage.md)。

[优化实现](optimizations.md) · [性能测试](performance.md)
