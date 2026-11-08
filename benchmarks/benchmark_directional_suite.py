"""Measure directional envelope on synthetic sizes and optional real fields.

CPU and GPU should be measured in separate processes. Direction vectors are
seeded random unit vectors, not anatomical orientations.
"""
import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from fast_tis_envelope import envelope


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--backends', nargs='+', required=True)
    p.add_argument('--sizes', nargs='+', type=int, default=[1000, 10000, 100000, 1000000, 2000000])
    p.add_argument('--real-inputs', nargs=2, required=True)
    p.add_argument('--warmups', type=int, default=5)
    p.add_argument('--samples', type=int, default=31)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    sources = ['fast_tis_envelope/__init__.py', 'fast_tis_envelope/directional.py',
               'fast_tis_envelope/backends/directional_numba.py',
               'fast_tis_envelope/backends/directional_mlx.py',
               'fast_tis_envelope/backends/directional_cupy.py']
    report = {'metadata': {'platform': platform.platform(), 'python': sys.version,
              'threads': os.environ.get('NUMBA_NUM_THREADS'), 'dtype': 'float32',
              'warmups': args.warmups, 'samples': args.samples,
              'direction': 'seeded random unit vector per voxel; not anatomical',
              'source_sha256': {s: digest(ROOT/s) for s in sources},
              'real_field_file_sha256': [digest(x) for x in args.real_inputs],
              'timing': 'randomized synchronized public API calls; resident inputs; compilation and transfer excluded'},
              'results': []}
    real = tuple(np.load(x) for x in args.real_inputs)
    if real[0].shape != real[1].shape or real[0].dtype != np.float32 or real[1].dtype != np.float32:
        raise ValueError('real fields must be matching float32 arrays')
    cases = [('synthetic', n) for n in args.sizes] + [('real_head', len(real[0]))]
    order_rng = random.Random(20261108)
    for case, n in cases:
        rng = np.random.default_rng(20261108 + n + (1 if case == 'real_head' else 0))
        if case == 'real_head':
            a, b = real
        else:
            a, b = (rng.normal(size=(n, 3)).astype(np.float32) for _ in range(2))
        d = rng.normal(size=(n, 3)).astype(np.float32)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        input_hash = hashlib.sha256()
        for x in (a, b, d):
            input_hash.update(memoryview(np.ascontiguousarray(x)).cast('B'))
        af, bf, df = (x.astype(np.float64) for x in (a, b, d))
        ref = 2 * np.minimum(abs(np.sum(af*df, axis=1)), abs(np.sum(bf*df, axis=1)))
        del af, bf, df
        calls = {}
        for name in args.backends:
            inp = (a, b, d)
            opts = {}
            sync = lambda x: None
            get = np.asarray
            if name.startswith('numba'):
                opts = {'backend': 'numba', 'parallel': name == 'numba_parallel'}
            elif name == 'numpy':
                opts = {'backend': 'numpy'}
            elif name.startswith('mlx') or name == 'metal':
                import mlx.core as mx
                dev = mx.cpu if name == 'mlx_cpu' else mx.gpu
                with mx.stream(dev):
                    inp = tuple(mx.array(x) for x in inp)
                    mx.eval(*inp)
                opts = {'backend': 'metal' if name == 'metal' else 'mlx',
                        'device': 'cpu' if name == 'mlx_cpu' else 'gpu'}
                sync = mx.eval
            elif name.startswith('torch'):
                import torch
                dev = 'mps' if platform.system() == 'Darwin' else 'cuda'
                inp = tuple(torch.as_tensor(x, device=dev) for x in inp)
                opts = {'backend': 'torch', 'compile': name == 'torch_compiled'}
                sync = (lambda x: torch.mps.synchronize()) if dev == 'mps' else (lambda x: torch.cuda.synchronize())
                sync(None)
                get = lambda x: x.detach().cpu().numpy()
            elif name.startswith('jax'):
                import jax
                dev = jax.devices('cpu' if name == 'jax_cpu' else 'gpu')[0]
                inp = tuple(jax.device_put(x, dev) for x in inp)
                opts = {'backend': 'jax'}
                sync = lambda x: x.block_until_ready()
            elif name == 'cupy':
                import cupy as cp
                inp = tuple(cp.asarray(x) for x in inp)
                cp.cuda.get_current_stream().synchronize()
                opts = {'backend': 'cupy'}
                sync = lambda x: cp.cuda.get_current_stream().synchronize()
                get = cp.asnumpy
            else:
                raise ValueError(f'unknown backend {name}')
            calls[name] = (inp, opts, sync, get)
        for name, (inp, opts, sync, get) in calls.items():
            for _ in range(args.warmups):
                result = envelope(*inp, **opts)
                sync(result)
            actual = get(result).astype(np.float64)
            error = np.abs(actual - ref)
            np.testing.assert_allclose(actual, ref, rtol=3e-5, atol=1e-6)
            calls[name] += (float(error.max()), float(error.mean()))
        samples = {name: [] for name in calls}
        for _ in range(args.samples):
            order = list(calls)
            order_rng.shuffle(order)
            for name in order:
                inp, opts, sync, _, _, _ = calls[name]
                start = time.perf_counter_ns()
                result = envelope(*inp, **opts)
                sync(result)
                samples[name].append((time.perf_counter_ns() - start)/1e6)
        for name, times in samples.items():
            median = statistics.median(times)
            report['results'].append({'dataset': case, 'n': n, 'backend': name,
                'input_sha256': input_hash.hexdigest(), 'median_ms': median,
                'samples_ms': times, 'max_absolute_error': calls[name][4],
                'mean_absolute_error': calls[name][5]})
        print(case, n, ' '.join(f'{name}={statistics.median(t):.4f}ms' for name,t in samples.items()), flush=True)
        Path(args.output).write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
