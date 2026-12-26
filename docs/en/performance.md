# Performance

[English](performance.md) · [简体中文](../zh-CN/performance.md) · [Documentation](index.md)

## Leadfield projection (v0.4.0)

The following measurements include the public projection API, with a resident FP32 leadfield and
two current columns. The pipeline measurement additionally evaluates the maximum envelope. Each
case used 3 warmups and the median of 9 synchronized calls; loading, device transfer and initial
compilation are excluded. CPU projection uses BLAS; its thread limit and the Numba envelope thread
count were both 10 on M5 and 32 on the server. The server CPU affinity was not fixed.

| Dataset and backend | Voxels × electrode columns | Projection | Projection + envelope |
| --- | ---: | ---: | ---: |
| M5 CPU, Numba / BLAS | 1,328,756 × 75 | 24.54 ms | 26.73 ms |
| M5 Metal | 1,328,756 × 75 | 10.16 ms | 10.18 ms |
| Xeon CPU, Numba / BLAS | 135,707 × 75 | 4.49 ms | 6.33 ms |
| RTX 2080 Ti, CuPy | 135,707 × 75 | 0.419 ms | 0.451 ms |

The machines used **different real leadfields**, so these numbers are not a cross-device speedup
comparison. The M5 test used an existing electrode-current configuration with 16 active columns;
all 75 columns were included in the timed multiplication. Its fields agreed with saved E1/E2
(maximum absolute differences 4.77e-7 and 3.58e-7 V/m for Metal). The server test used seeded
random currents for performance testing and checked 4,096 sampled rows against FP64; its maximum
error divided by the sum of absolute products was 2.43e-7. These random currents are not a physical
stimulation configuration.

Records: [M5 CPU](../../benchmark_results/leadfield_mac_numba_2026-11-08.json) ·
[M5 Metal](../../benchmark_results/leadfield_mac_metal_2026-11-08.json) ·
[server CPU](../../benchmark_results/leadfield_server_numba_2026-11-08.json) ·
[server CUDA](../../benchmark_results/leadfield_server_cupy_2026-11-08.json).
`benchmarks/benchmark_leadfield.py --help` describes the inputs and timing options; the script
requires `threadpoolctl`. Real leadfield files are not included.

## Directional-envelope performance (v0.3.0)

![Directional envelope on real-head fields](../../benchmark_results/directional_real_head_all_methods.png)

The same two real-head FP32 field arrays (1,328,756 voxels) were used on both machines. Directions
are reproducibly generated random unit vectors for each voxel; they are not anatomical directions.
Each result was checked against a float64 evaluation of the same FP32 inputs. The largest absolute
error across the listed real-head methods was 2.56e-7 V/m.

| Method | Median time | Calls/s |
| --- | ---: | ---: |
| Apple M5: Numba CPU, 10 threads | 0.616 ms | 1,623 |
| Apple M5: Metal GPU | 0.688 ms | 1,454 |
| Xeon: Numba CPU, 32 threads | 1.369 ms | 731 |
| RTX 2080 Ti: CuPy CUDA | 0.168 ms | 5,959 |

These timings use the public API, 5 warmups and 31 randomized, synchronized calls per case, excluding
input preparation, transfers and compilation. CPU and GPU were measured in separate processes;
server CPU affinity was not fixed. Times depend on machine load. Synthetic sizes range from 1,000
to 2,000,000 voxels. Real-head points are displayed separately from synthetic curves.

| Platform | CPU | GPU | CPU / GPU |
| --- | --- | --- | --- |
| Apple M5 | [PDF](../../benchmark_results/directional_mac_cpu_performance.pdf) · [PNG](../../benchmark_results/directional_mac_cpu_performance.png) | [PDF](../../benchmark_results/directional_mac_gpu_performance.pdf) · [PNG](../../benchmark_results/directional_mac_gpu_performance.png) | [PDF](../../benchmark_results/directional_mac_cpu_gpu_comparison.pdf) · [PNG](../../benchmark_results/directional_mac_cpu_gpu_comparison.png) |
| Xeon / RTX 2080 Ti | [PDF](../../benchmark_results/directional_server_cpu_performance.pdf) · [PNG](../../benchmark_results/directional_server_cpu_performance.png) | [PDF](../../benchmark_results/directional_server_gpu_performance.pdf) · [PNG](../../benchmark_results/directional_server_gpu_performance.png) | [PDF](../../benchmark_results/directional_server_cpu_gpu_comparison.pdf) · [PNG](../../benchmark_results/directional_server_cpu_gpu_comparison.png) |

[Cross-device ranking PDF](../../benchmark_results/directional_real_head_all_methods.pdf) ·
[Optimization figure PDF](../../benchmark_results/directional_optimization.pdf) ·
[Editable figure](../../benchmark_results/directional_optimization.drawio)

Measurement data: [M5 CPU](../../benchmark_results/directional_mac_cpu.json),
[M5 GPU](../../benchmark_results/directional_mac_gpu.json),
[server CPU](../../benchmark_results/directional_server_cpu.json), and
[server GPU](../../benchmark_results/directional_server_gpu.json). The JSON records each timing,
input hashes, source hashes and numerical errors. `benchmarks/benchmark_directional_suite.py`
collects the data; `benchmarks/plot_directional.py` verifies matching inputs and code and redraws
the figures. The real-head fields are not included in the repository.

To reproduce the measurements, place the same two FP32 field arrays on both machines and run CPU
and GPU measurements in separate processes. For example, on M5:

```bash
NUMBA_NUM_THREADS=10 python benchmarks/benchmark_directional_suite.py \
  --backends numpy numba_serial numba_parallel jax_cpu mlx_cpu \
  --real-inputs /path/to/e1.npy /path/to/e2.npy --output directional_mac_cpu.json
NUMBA_NUM_THREADS=10 python benchmarks/benchmark_directional_suite.py \
  --backends mlx_gpu metal torch_gpu torch_compiled \
  --real-inputs /path/to/e1.npy /path/to/e2.npy --output directional_mac_gpu.json
```

On the CUDA server, use `NUMBA_NUM_THREADS=32`, `--backends numpy numba_serial numba_parallel
jax_cpu` for CPU, and `--backends cupy torch_gpu torch_compiled` for GPU. Copy the resulting reports
to one machine and redraw:

```bash
python benchmarks/plot_directional.py \
  --mac-cpu directional_mac_cpu.json --mac-gpu directional_mac_gpu.json \
  --server-cpu directional_server_cpu.json --server-gpu directional_server_gpu.json \
  --output-dir benchmark_outputs
```

Backend dependencies, Matplotlib and the corresponding GPU devices are required. The script verifies
matching inputs and source hashes before plotting.

## Maximum-envelope benchmark setup

The benchmark uses the same real-head electric fields: two FP32 arrays of **1,328,756 voxels** each.
One call solves the complete field. Calls per second are calculated from the median time per call
and rounded to integers.

- **Local:** Apple M5, with 10 threads for parallel Numba and Apple Metal for GPU execution.
- **Server:** dual Intel Xeon Gold 6230 CPUs and an NVIDIA RTX 2080 Ti; parallel Numba uses 32
  threads.
- **Timing:** 5 warmups and 31 randomized, synchronized measurements. Input preparation, device
  transfer and initial compilation are excluded. The benchmark calls backend implementations
  directly; CPU and GPU run separately.
- **Validation:** every method uses the same input and is compared with NumPy float64 computed from
  that FP32 input. Server CPU processes are restricted to 32 distinct physical cores; JAX manages
  its threads within that affinity.

## Real-head results

![Real-head solver performance](../../benchmark_results/real_head_all_methods.png)

| Apple M5 | Calls/s | Xeon / RTX 2080 Ti | Calls/s |
| --- | ---: | --- | ---: |
| Metal GPU | 1,745 | CuPy GPU, unscaled | 8,476 |
| MLX GPU, fast | 667 | CuPy GPU, scaled | 8,456 |
| Numba CPU, 10 threads | 475 | PyTorch GPU, compiled | 1,799 |
| PyTorch GPU, compiled | 459 | JAX GPU | 873 |
| JAX CPU | 237 | Numba CPU, 32 threads | 671 |
| MLX GPU | 147 | PyTorch GPU, eager | 353 |
| MLX CPU, fast | 145 | Numba CPU, 1 thread | 39 |
| Numba CPU, 1 thread | 99 | JAX CPU | 23 |
| MLX CPU | 45 | NumPy CPU | 2 |
| PyTorch GPU, eager | 42 | — | — |
| NumPy CPU | 7 | — | — |

PyTorch timings use the original benchmark formula. The unscaled CuPy and MLX-fast paths are
comparison implementations for ordinary field magnitudes; the other scaled implementations use the
stable solver. Results reflect the listed hardware, software, thread counts and input.

[Ranking PDF](../../benchmark_results/real_head_all_methods.pdf) ·
[Optimization schematic PDF](../../benchmark_results/envelope_optimization.pdf) ·
[Editable schematic](../../benchmark_results/envelope_optimization.drawio)

## Platform figures

| Platform | CPU | GPU | CPU / GPU comparison |
| --- | --- | --- | --- |
| Apple M5 | [PDF](../../benchmark_results/cpu_performance.pdf) · [PNG](../../benchmark_results/cpu_performance.png) | [PDF](../../benchmark_results/gpu_performance.pdf) · [PNG](../../benchmark_results/gpu_performance.png) | [PDF](../../benchmark_results/cpu_gpu_comparison.pdf) · [PNG](../../benchmark_results/cpu_gpu_comparison.png) |
| Xeon / RTX 2080 Ti | [PDF](../../benchmark_results/server_cpu_performance.pdf) · [PNG](../../benchmark_results/server_cpu_performance.png) | [PDF](../../benchmark_results/server_gpu_performance.pdf) · [PNG](../../benchmark_results/server_gpu_performance.png) | [PDF](../../benchmark_results/server_cpu_gpu_comparison.pdf) · [PNG](../../benchmark_results/server_cpu_gpu_comparison.png) |

Platform figures include throughput, time and numerical error over synthetic input sizes, along with
the real-head results. [Optimizations](optimizations.md) describes the Metal and CUDA kernels.

## Data and plotting

The measurement JSON files contain individual timings, errors, hardware and software information,
input hashes and source hashes:

- Apple M5: [CPU](../../benchmark_results/cpu_measurements_jax_2026-11-03.json) ·
  [GPU](../../benchmark_results/gpu_measurements_torch_compiled_2026-11-03.json)
- Xeon / RTX 2080 Ti: [CPU](../../benchmark_results/server_cpu_base_final.json) ·
  [CPU 32 threads](../../benchmark_results/server_cpu32_final.json) ·
  [GPU](../../benchmark_results/server_gpu_final.json)

Install Matplotlib with `python -m pip install matplotlib`, then run this command from the project
root to redraw the ranking:

```bash
python benchmarks/plot_real_head_all.py \
  --local-cpu benchmark_results/cpu_measurements_jax_2026-11-03.json \
  --local-gpu benchmark_results/gpu_measurements_torch_compiled_2026-11-03.json \
  --server-cpu benchmark_results/server_cpu_base_final.json \
  --server-cpu32 benchmark_results/server_cpu32_final.json \
  --server-gpu benchmark_results/server_gpu_final.json \
  --output-dir benchmark_outputs
```

`benchmarks/plot_cpu_gpu.py` and `benchmarks/plot_server_cpu_gpu.py` generate the platform figures;
run either script with `--help` for arguments. `benchmarks/benchmark_cpu_gpu.py` measures synthetic
data and accepts an optional pair of `(N, 3)` `.npy` fields.
`benchmarks/benchmark_server_cpu_gpu.py` additionally requires a field pair and the original CuPy
baseline source via `--existing-cupy-source`; use `--help` for details. The real-head fields are not
included in the repository.
