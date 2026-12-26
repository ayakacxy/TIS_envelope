"""Measure resident leadfield projection and projection-plus-envelope calls.

The caller supplies an existing (3*N, K) float32 leadfield and optionally a
(K, 2) current array and a saved pair of reference fields. No units are
changed. Input loading, device transfer and first compilation are not timed.
"""
import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from fast_tis_envelope import fields_from_leadfield, envelope
from threadpoolctl import threadpool_limits


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--leadfield',required=True)
    p.add_argument('--currents', help='optional (K, 2) NPY; otherwise seeded random')
    p.add_argument('--reference',nargs=2,metavar=('E1','E2'))
    p.add_argument('--backend',choices=['numpy','numba','metal','cupy'],required=True)
    p.add_argument('--threads',type=int,default=10)
    p.add_argument('--warmups',type=int,default=3)
    p.add_argument('--repeats',type=int,default=9)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    a=np.load(args.leadfield,mmap_mode='r')
    if a.ndim != 2 or a.shape[0]%3 or a.dtype != np.float32:
        raise ValueError('expected a float32 (3*N, K) leadfield')
    rng=np.random.default_rng(20261108)
    currents=np.load(args.currents) if args.currents else rng.normal(size=(a.shape[1],2)).astype(np.float32)
    if currents.shape != (a.shape[1],2) or currents.dtype != np.float32:
        raise ValueError('expected float32 currents of shape (K, 2)')
    ids=rng.choice(a.shape[0],min(4096,a.shape[0]),replace=False)
    sample=a[ids].astype(np.float64)
    reference=sample @ currents.astype(np.float64)
    scale=np.abs(sample) @ np.abs(currents.astype(np.float64))
    inputs=(a,currents); sync=lambda value:None; host=np.asarray
    if args.backend=='metal':
        import mlx.core as mx
        inputs=(mx.array(a),mx.array(currents)); mx.eval(*inputs)
        sync=lambda value:mx.eval(value)
    elif args.backend=='cupy':
        import cupy as cp
        inputs=(cp.asarray(a),cp.asarray(currents)); cp.cuda.get_current_stream().synchronize()
        sync=lambda value:cp.cuda.get_current_stream().synchronize()
        host=cp.asnumpy
    with threadpool_limits(limits=args.threads, user_api='blas'):
        pair=fields_from_leadfield(*inputs,backend=args.backend)
        sync(pair)
        actual=np.stack([host(x).reshape(-1)[ids] for x in pair],axis=1).astype(np.float64)
        err=np.abs(actual-reference)
        allowed=2e-6*scale + 1e-7
        if np.any(err > allowed):
            raise AssertionError(f'projection exceeds FP32 accumulation bound: max ratio {np.max(err/allowed)}')
        full_errors=None
        if args.reference:
            full_errors=[]
            for result,path in zip(pair,args.reference):
                ref=np.load(path,mmap_mode='r')
                result=host(result)
                delta=np.abs(result.astype(np.float64)-ref.astype(np.float64))
                np.testing.assert_allclose(result,ref,rtol=1e-4,atol=1e-5)
                full_errors.append({'max_abs':float(delta.max()),'mean_abs':float(delta.mean())})
        def project():
            return fields_from_leadfield(*inputs,backend=args.backend)
        def pipeline():
            x,y=project()
            return envelope(x,y,backend=args.backend)
        timings={}
        for name,fn in [('fields',project),('fields_and_maximum_envelope',pipeline)]:
            for _ in range(args.warmups): sync(fn())
            samples=[]
            for _ in range(args.repeats):
                start=time.perf_counter_ns(); value=fn(); sync(value)
                samples.append((time.perf_counter_ns()-start)/1e6)
            timings[name]={'median_ms':statistics.median(samples),'samples_ms':samples}
    report={'platform':platform.platform(),'backend':args.backend,'shape':list(a.shape),
            'leadfield_file_sha256':digest(args.leadfield),'currents_sha256':hashlib.sha256(currents.tobytes()).hexdigest(),
            'input_dtype':'float32','blas_threads':args.threads,'warmups':args.warmups,'repeats':args.repeats,
            'timing':'synchronized public API; resident inputs; input loading, transfer and compilation excluded',
            'reference':'4096 sampled rows against float64 matrix multiplication',
            'sample_max_absolute_error':float(err.max()),'sample_mean_absolute_error':float(err.mean()),
            'sample_max_error_over_sum_abs_products':float(np.max(err/np.maximum(scale,1e-30))),
            'source_sha256':{str(p):digest(ROOT/p) for p in (
                Path('fast_tis_envelope/leadfield.py'),Path('fast_tis_envelope/backends/leadfield_mlx.py'),
                Path('fast_tis_envelope/selection.py'))},
            'full_field_errors_vs_saved':full_errors,'timings':timings}
    Path(args.output).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
