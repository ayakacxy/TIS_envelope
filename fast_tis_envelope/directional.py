"""Directional TIS envelope dispatch and fused implementations."""
from functools import lru_cache

from .selection import _family, resolve_backend, _parse_device


def directional_envelope(e1, e2, direction, *, backend="auto", device="auto", parallel=None, compile=False):
    """Return 2*min(abs(e1·direction), abs(e2·direction)) per row.

    All three inputs have shape (N, 3) and must contain finite real values.
    Each direction is assumed to be a unit vector; this is not checked or
    normalized. Options, output array family and precision follow envelope().
    """
    families = {_family(x) for x in (e1, e2, direction)} - {"host"}
    if len(families) > 1:
        raise TypeError("inputs from different array frameworks are not supported")
    native = next((x for x in (e1, e2, direction) if _family(x) != "host"), e1)
    chosen = resolve_backend(native, direction, backend=backend, device=device)
    if not isinstance(compile, bool):
        raise TypeError("compile must be a bool")
    if compile and chosen == "numpy":
        raise ValueError("NumPy does not provide compilation; choose numba or another compiled backend")
    if parallel is not None and chosen != "numba":
        raise ValueError("parallel is only supported by the Numba backend")
    try:
        if chosen in ("numpy", "numba"):
            import numpy as np
            from .backends.numpy_backend import _prepare_inputs
            a, b = _prepare_inputs(e1, e2)
            d = np.asarray(direction)
            if d.shape != a.shape:
                raise ValueError("direction must have shape (N, 3), matching e1 and e2")
            if not np.issubdtype(d.dtype, np.number) or np.iscomplexobj(d):
                raise TypeError("direction must be real")
            dtype = np.result_type(a.dtype, d.dtype, np.float32)
            dtype = np.float32 if dtype.itemsize <= 4 else np.float64
            a, b, d = (x.astype(dtype, copy=False) for x in (a, b, d))
            if chosen == "numpy":
                return 2 * np.minimum(np.abs(np.sum(a * d, axis=1)), np.abs(np.sum(b * d, axis=1)))
            if parallel is None:
                parallel = len(a) >= 50_000
            if not isinstance(parallel, bool):
                raise TypeError("parallel must be a bool or None")
            from .backends.directional_numba import serial, parallel as parallel_kernel
            return (parallel_kernel if parallel else serial)(a, b, d)
        if chosen == "torch":
            import torch
            import numpy as np
            from .devices import torch_inputs
            e1, e2, direction = (x.copy() if isinstance(x, np.ndarray) and any(s < 0 for s in x.strides) else x
                                 for x in (e1, e2, direction))
            a, b = torch_inputs(e1, e2, device)
            d, _ = torch_inputs(direction, direction, device)
            tensors = [x for x in (a, b, d) if isinstance(x, torch.Tensor)]
            if len({x.device for x in tensors}) > 1:
                raise ValueError("inputs must be on the same device")
            target = tensors[0].device if tensors else None
            a, b, d = (torch.as_tensor(x, device=target) for x in (a, b, d))
            _validate_shapes(a, b, d)
            if any(x.is_complex() for x in (a, b, d)):
                raise TypeError("inputs must be real")
            dtype = torch.promote_types(torch.promote_types(torch.promote_types(a.dtype, b.dtype), d.dtype), torch.float32)
            a, b, d = (x.to(dtype) for x in (a, b, d))
            return (_compiled_torch() if compile else _torch_ops)(a, b, d)
        if chosen == "jax":
            import jax.numpy as jnp
            from .devices import jax_inputs
            a, b = jax_inputs(e1, e2, device)
            d, _ = jax_inputs(direction, direction, device)
            a, b, d = (jnp.asarray(x) for x in (a, b, d))
            _validate_shapes(a, b, d)
            if any(jnp.issubdtype(x.dtype, jnp.complexfloating) for x in (a, b, d)):
                raise TypeError("inputs must be real")
            dtype = jnp.result_type(a, b, d, jnp.float32)
            return _compiled_jax()(*(x.astype(dtype) for x in (a, b, d)))
        if chosen in ("mlx", "metal"):
            import mlx.core as mx
            from .backends.directional_mlx import directional_mlx, directional_metal
            kind, _ = _parse_device(device)
            fn = directional_metal if chosen == "metal" else directional_mlx
            if chosen == "metal" or kind in ("gpu", "mps"):
                with mx.stream(mx.gpu):
                    return fn(e1, e2, direction)
            if kind == "cpu":
                with mx.stream(mx.cpu):
                    return fn(e1, e2, direction)
            return fn(e1, e2, direction)
        if chosen == "cupy":
            from .backends.directional_cupy import directional_cupy
            from .devices import cupy_inputs
            a, b = cupy_inputs(e1, e2, device)
            d, _ = cupy_inputs(direction, direction, device)
            return directional_cupy(a, b, d)
    except ImportError as exc:
        raise ImportError(f"Backend {chosen!r} needs its optional dependencies; see the installation guide") from exc
    raise AssertionError(f"unhandled backend: {chosen}")


def _validate_shapes(a, b, d):
    if a.ndim != 2 or a.shape[1] != 3 or a.shape != b.shape or a.shape != d.shape:
        raise ValueError("e1, e2 and direction must have identical shape (N, 3)")


def _torch_ops(a, b, d):
    import torch
    return 2 * torch.minimum(torch.abs((a * d).sum(dim=1)), torch.abs((b * d).sum(dim=1)))


@lru_cache(maxsize=1)
def _compiled_torch():
    import torch
    return torch.compile(_torch_ops, fullgraph=True)


@lru_cache(maxsize=1)
def _compiled_jax():
    import jax
    import jax.numpy as jnp
    return jax.jit(lambda a, b, d: 2 * jnp.minimum(jnp.abs(jnp.sum(a * d, axis=1)),
                                                   jnp.abs(jnp.sum(b * d, axis=1))))
