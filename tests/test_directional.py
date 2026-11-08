"""Directional solver: independent reference, input contracts and devices."""
import importlib.util
import numpy as np
import pytest
from fast_tis_envelope import directional_envelope, envelope


def data(n=513):
    rng = np.random.default_rng(412)
    a = rng.normal(size=(n, 3)).astype(np.float32)
    b = rng.normal(size=(n, 3)).astype(np.float32)
    d = rng.normal(size=(n, 3)).astype(np.float32)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    if n >= 4:
        a[:4] = [[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0]]
        b[:4] = [[-2, 0, 0], [0, 1, 0], [0, -3, 0], [1, 0, 0]]
        d[:4] = [[1, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0]]
    return a, b, d


def reference(a, b, d):
    a, b, d = (np.asarray(x, dtype=np.float64) for x in (a, b, d))
    return 2 * np.minimum(np.abs(np.einsum('ij,ij->i', a, d)), np.abs(np.einsum('ij,ij->i', b, d)))


def available(name):
    if name == 'metal':
        if not importlib.util.find_spec('mlx'):
            return False
        import mlx.core as mx
        return mx.metal.is_available()
    if name == 'cupy':
        if not importlib.util.find_spec('cupy'):
            return False
        try:
            import cupy as cp
            return cp.cuda.runtime.getDeviceCount() > 0
        except Exception:
            return False
    return importlib.util.find_spec(name) is not None


@pytest.mark.parametrize('backend', ['numpy', 'numba', 'jax', 'torch', 'mlx', 'metal', 'cupy'])
def test_backends(backend):
    if not available(backend):
        pytest.skip('backend unavailable')
    a, b, d = data()
    for x, y, n in [(a, b, d), (a[::-2], b[::2], d[::-2]),
                    (a[:0], b[:0], d[:0])]:
        result = directional_envelope(x, y, n, backend=backend)
        if backend == 'cupy':
            result = result.get()
        else:
            result = np.asarray(result)
        np.testing.assert_allclose(result, reference(x, y, n), rtol=3e-5, atol=6e-7)
    result = directional_envelope(a, b, d, backend=backend)
    if backend == 'cupy':
        result = result.get()
    assert np.all(np.asarray(result) <= envelope(a, b, backend='numpy') + 2e-6)


@pytest.mark.parametrize('parallel', [True, False])
def test_numba_precision_and_parallel(parallel):
    pytest.importorskip('numba')
    a, b, d = (x.astype(np.float64) for x in data())
    result = directional_envelope(a, b, d, backend='numba', parallel=parallel)
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, reference(a, b, d), rtol=1e-14, atol=1e-14)


def test_unified_api():
    a, b, d = data()
    np.testing.assert_array_equal(envelope(a, b, d, backend="numpy"),
                                  directional_envelope(a, b, d, backend="numpy"))
    np.testing.assert_array_equal(envelope(a, b, n=d, backend="numpy"),
                                  directional_envelope(a, b, d, backend="numpy"))
    np.testing.assert_array_equal(envelope(a, b, None, backend="numpy"),
                                  envelope(a, b, backend="numpy"))


def test_shapes_types_options():
    a, b, d = data(5)
    for backend in ('numpy', 'numba'):
        if not available(backend):
            continue
        for bad in (d[0], d[:1], d[:, :2], d[:4]):
            with pytest.raises(ValueError, match='shape'):
                directional_envelope(a, b, bad, backend=backend)
        with pytest.raises(TypeError, match='real'):
            directional_envelope(a, b, d.astype(complex), backend=backend)
    with pytest.raises(ValueError, match='parallel'):
        directional_envelope(a, b, d, backend='numpy', parallel=True)
    with pytest.raises(TypeError, match='parallel'):
        directional_envelope(a, b, d, backend='numba', parallel='yes')
    with pytest.raises(ValueError, match='NumPy'):
        directional_envelope(a, b, d, backend='numpy', compile=True)
    with pytest.raises(TypeError, match='compile'):
        directional_envelope(a, b, d, compile='yes')


def test_native_torch_and_compilation():
    torch = pytest.importorskip('torch')
    a, b, d = data()
    d = torch.tensor(d, requires_grad=True)
    result = directional_envelope(a, b, d)
    assert isinstance(result, torch.Tensor)
    np.testing.assert_allclose(result.detach().numpy(), reference(a, b, d.detach().numpy()), rtol=3e-5, atol=6e-7)
    torch.testing.assert_close(directional_envelope(a, b, d, compile=True), result)
    result.sum().backward()
    assert d.grad is not None


def test_native_mlx_metal_strides():
    if not available('metal'):
        pytest.skip('Metal unavailable')
    import mlx.core as mx
    a, b, d = data()
    pair = mx.stack([mx.array(a), mx.array(b), mx.array(d)], axis=-1)
    mx.eval(pair)
    out = directional_envelope(pair[::-2, :, 0], pair[::-2, :, 1], pair[::-2, :, 2], backend='metal')
    np.testing.assert_allclose(np.array(out), reference(a[::-2], b[::-2], d[::-2]), rtol=3e-5, atol=6e-7)


def test_mixed_framework_rejected():
    torch = pytest.importorskip('torch')
    jnp = pytest.importorskip('jax.numpy')
    a, b, d = data(3)
    with pytest.raises(TypeError, match='different array frameworks'):
        directional_envelope(torch.tensor(a), b, jnp.asarray(d))


@pytest.mark.parametrize('device', ['mps', 'cuda'])
def test_torch_accelerator(device):
    torch = pytest.importorskip('torch')
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    a, b, d = data()
    result = envelope(a, b, d, backend='torch', device=device)
    assert result.device.type == device
    np.testing.assert_allclose(result.cpu().numpy(), reference(a, b, d), rtol=3e-5, atol=6e-7)


def test_direction_native_jax_auto():
    jnp = pytest.importorskip('jax.numpy')
    a, b, d = data()
    result = envelope(a, b, jnp.asarray(d))
    np.testing.assert_allclose(np.asarray(result), reference(a, b, d), rtol=3e-5, atol=6e-7)
    assert type(result).__module__.startswith(('jax', 'jaxlib'))


def test_inputs_not_mutated():
    a, b, d = data()
    original = [x.copy() for x in (a, b, d)]
    for backend in ('numpy', 'numba', 'jax', 'torch', 'mlx', 'metal', 'cupy'):
        if not available(backend):
            continue
        result = envelope(a, b, d, backend=backend)
        if backend == 'cupy':
            result = result.get()
        else:
            result = np.asarray(result)
        for current, expected in zip((a, b, d), original):
            np.testing.assert_array_equal(current, expected)
