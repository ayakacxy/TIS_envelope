"""Form two carrier fields from an electrode leadfield and currents."""
from __future__ import annotations

from .selection import _parse_device, resolve_backend


def _shape(leadfield, currents):
    """Validate shapes and return a matrix view and the number of voxels."""
    if currents.ndim != 2 or currents.shape[1] != 2:
        raise ValueError("currents must have shape (electrodes, 2)")
    if leadfield.ndim == 2 and leadfield.shape[0] % 3 == 0:
        voxels, electrodes = leadfield.shape[0] // 3, leadfield.shape[1]
    elif leadfield.ndim == 3 and leadfield.shape[1] == 3:
        voxels, electrodes = leadfield.shape[0], leadfield.shape[2]
        leadfield = leadfield.reshape((voxels * 3, electrodes))
    else:
        raise ValueError("leadfield must have shape (3*N, electrodes) or (N, 3, electrodes)")
    if currents.shape[0] != electrodes:
        raise ValueError("leadfield and currents must have the same number of electrodes")
    return leadfield, voxels


def fields_from_leadfield(leadfield, currents, *, backend="auto", device="auto"):
    """Compute two carrier fields by linearly combining electrode fields.

    ``leadfield`` has shape (3*N, K), with x/y/z rows for each voxel, or
    (N, 3, K). ``currents`` has shape (K, 2): columns correspond to the
    two carriers, and rows must follow the leadfield's electrode order.
    Returns two arrays of shape (N, 3). The operation is a matrix product;
    it does not change units, enforce net current, or add a reference electrode.
    Inputs are assumed finite. Use compatible field-per-current and current
    units. GPU inputs should already be resident for repeated evaluations.
    """
    chosen = resolve_backend(leadfield, currents, backend=backend, device=device)
    try:
        if chosen in ("numpy", "numba"):
            import numpy as np
            a, i = np.asarray(leadfield), np.asarray(currents)
            if any(not np.issubdtype(x.dtype, np.number) or np.iscomplexobj(x) for x in (a, i)):
                raise TypeError("leadfield and currents must be real numbers")
            dtype = np.result_type(a.dtype, i.dtype, np.float32)
            dtype = np.float32 if dtype.itemsize <= 4 else np.float64
            a, i = a.astype(dtype, copy=False), i.astype(dtype, copy=False)
            a, n = _shape(a, i)
            result = (a @ i).reshape((n, 3, 2))
        elif chosen == "torch":
            import numpy as np
            import torch
            from .devices import torch_inputs
            a, i = (x.copy() if isinstance(x, np.ndarray) and any(s < 0 for s in x.strides) else x
                    for x in (leadfield, currents))
            a, i = torch_inputs(a, i, device)
            native = [x for x in (a, i) if isinstance(x, torch.Tensor)]
            if len({x.device for x in native}) > 1:
                raise ValueError("leadfield and currents must be on the same device")
            target = native[0].device if native else None
            a, i = (torch.as_tensor(x, device=target) for x in (a, i))
            if a.is_complex() or i.is_complex():
                raise TypeError("leadfield and currents must be real")
            dtype = torch.promote_types(torch.promote_types(a.dtype, i.dtype), torch.float32)
            a, i = a.to(dtype), i.to(dtype)
            a, n = _shape(a, i)
            result = (a @ i).reshape(n, 3, 2)
        elif chosen == "jax":
            import jax
            import jax.numpy as jnp
            from .devices import jax_inputs
            a, i = jax_inputs(leadfield, currents, device)
            if device.lower() == "auto":
                native = next((x for x in (a, i) if isinstance(x, jax.Array)), None)
                if native is not None:
                    if not isinstance(a, jax.Array):
                        a = jax.device_put(a, native.device)
                    if not isinstance(i, jax.Array):
                        i = jax.device_put(i, native.device)
            a, i = jnp.asarray(a), jnp.asarray(i)
            if any(jnp.issubdtype(x.dtype, jnp.complexfloating) for x in (a, i)):
                raise TypeError("leadfield and currents must be real")
            dtype = jnp.result_type(a, i, jnp.float32)
            a, i = a.astype(dtype), i.astype(dtype)
            a, n = _shape(a, i)
            result = (a @ i).reshape((n, 3, 2))
        elif chosen in ("mlx", "metal"):
            import mlx.core as mx
            import numpy as np
            from .backends.leadfield_mlx import project_mlx, project_metal
            kind, _ = _parse_device(device)
            def run():
                a, i = (x if isinstance(x, mx.array) else mx.array(
                    x.copy() if isinstance(x, np.ndarray) and any(s < 0 for s in x.strides) else x)
                    for x in (leadfield, currents))
                if any(mx.issubdtype(x.dtype, mx.complexfloating) for x in (a, i)):
                    raise TypeError("leadfield and currents must be real")
                a, i = a.astype(mx.float32), i.astype(mx.float32)
                a, n = _shape(a, i)
                project = project_metal if chosen == "metal" else project_mlx
                out = project(a, i).reshape((n, 3, 2))
                return out[:, :, 0], out[:, :, 1]
            if chosen == "metal" or kind in ("gpu", "mps"):
                with mx.stream(mx.gpu):
                    return run()
            elif kind == "cpu":
                with mx.stream(mx.cpu):
                    return run()
            else:
                return run()
        elif chosen == "cupy":
            import cupy as cp
            from .devices import cupy_inputs
            a, i = cupy_inputs(leadfield, currents, device)
            native = [x for x in (a, i) if isinstance(x, cp.ndarray)]
            devices = {x.device.id for x in native}
            if len(devices) > 1:
                raise ValueError("leadfield and currents must be on the same CUDA device")
            target = next(iter(devices)) if devices else cp.cuda.Device().id
            with cp.cuda.Device(target):
                a, i = cp.asarray(a), cp.asarray(i)
                if any(cp.issubdtype(x.dtype, cp.complexfloating) for x in (a, i)):
                    raise TypeError("leadfield and currents must be real")
                a, i = a.astype(cp.float32, copy=False), i.astype(cp.float32, copy=False)
                a, n = _shape(a, i)
                result = (a @ i).reshape((n, 3, 2))
        else:
            raise AssertionError(f"unhandled backend: {chosen}")
    except ImportError as exc:
        raise ImportError(f"Backend {chosen!r} needs its optional dependencies; see the installation guide") from exc
    return result[:, :, 0], result[:, :, 1]
