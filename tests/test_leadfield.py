"""Leadfield projection and integration with both envelope modes."""
import numpy as np
import pytest
from fast_tis_envelope import fields_from_leadfield, envelope
from tests.test_directional import available


def data(n=129, k=7):
    rng = np.random.default_rng(784)
    a = rng.normal(size=(n, 3, k)).astype(np.float32)
    i = rng.normal(size=(k, 2)).astype(np.float32)
    d = rng.normal(size=(n, 3)).astype(np.float32)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return a, i, d


def host(value, backend):
    return value.get() if backend == 'cupy' else np.asarray(value)


@pytest.mark.parametrize('backend', ['numpy', 'numba', 'jax', 'torch', 'mlx', 'metal', 'cupy'])
def test_fields_and_envelopes(backend):
    if not available(backend):
        pytest.skip('backend unavailable')
    a, i, d = data()
    before_a, before_i = a.copy(), i.copy()
    expected = np.einsum('nce,ek->nck', a.astype(np.float64), i.astype(np.float64))
    for shape in (a, a.reshape(-1, i.shape[0])):
        e1, e2 = fields_from_leadfield(shape, i, backend=backend)
        x, y = host(e1, backend), host(e2, backend)
        np.testing.assert_allclose(x, expected[:, :, 0], rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(y, expected[:, :, 1], rtol=2e-5, atol=2e-6)
        if backend == 'cupy':
            import cupy as cp
            direction = cp.asarray(d)
        elif backend == 'torch':
            import torch
            direction = torch.as_tensor(d, device=e1.device)
        else:
            direction = d
        for direction_arg in (None, direction):
            actual = envelope(e1, e2, direction_arg, backend=backend)
            reference = envelope(expected[:, :, 0], expected[:, :, 1],
                                 None if direction_arg is None else d, backend='numpy')
            np.testing.assert_allclose(host(actual, backend), reference, rtol=3e-5, atol=3e-6)
    np.testing.assert_array_equal(a, before_a)
    np.testing.assert_array_equal(i, before_i)


@pytest.mark.parametrize('backend', ['numpy', 'numba', 'jax', 'torch', 'mlx', 'metal', 'cupy'])
def test_strided_inputs_and_empty(backend):
    if not available(backend):
        pytest.skip('backend unavailable')
    a, i, _ = data()
    a, i = a[::-2, :, ::-1], i[::-1]
    x, y = fields_from_leadfield(a, i, backend=backend)
    expected = np.einsum('nce,ek->nck', a.astype(np.float64), i.astype(np.float64))
    np.testing.assert_allclose(host(x, backend), expected[:, :, 0], rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(host(y, backend), expected[:, :, 1], rtol=2e-5, atol=2e-6)
    x, y = fields_from_leadfield(np.empty((0, 7), np.float32), np.zeros((7, 2), np.float32), backend=backend)
    assert x.shape == y.shape == (0, 3)


def test_input_validation():
    a, i, _ = data()
    for bad in (np.ones((4, 7)), np.ones((3, 2, 7)), np.ones((3, 3, 4, 7))):
        with pytest.raises(ValueError, match='leadfield'):
            fields_from_leadfield(bad, i, backend='numpy')
    for bad in (np.ones(7), np.ones((7, 3)), np.ones((6, 2))):
        with pytest.raises(ValueError, match='currents|electrodes'):
            fields_from_leadfield(a, bad, backend='numpy')
    with pytest.raises(TypeError, match='real'):
        fields_from_leadfield(a.astype(complex), i, backend='numpy')
    with pytest.raises(TypeError, match='real'):
        fields_from_leadfield(a, i.astype(complex), backend='numpy')


def test_numpy_precision_and_reference_convention():
    a = np.array([[[1.,2.], [3.,4.], [5.,6.]]], dtype=np.float64)
    i = np.array([[2.,-3.], [0.,4.]], dtype=np.float64)
    e1, e2 = fields_from_leadfield(a.reshape(3, 2), i, backend='numpy')
    assert e1.dtype == e2.dtype == np.float64
    np.testing.assert_array_equal(e1, [[2.,6.,10.]])
    np.testing.assert_array_equal(e2, [[5.,7.,9.]])


def test_torch_autograd():
    torch = pytest.importorskip('torch')
    a, i, _ = data(4, 3)
    i = torch.tensor(i, requires_grad=True)
    e1, e2 = fields_from_leadfield(a, i)
    (e1.sum() + 2*e2.sum()).backward()
    expected = a.sum(axis=(0,1))
    np.testing.assert_allclose(i.grad.numpy(), np.stack([expected, 2*expected], axis=1), rtol=1e-6, atol=1e-6)


def test_jax_jit_and_gradient():
    jax = pytest.importorskip('jax')
    jnp = pytest.importorskip('jax.numpy')
    a, i, _ = data(4, 3)
    a = jnp.asarray(a)
    def loss(currents):
        x, y = fields_from_leadfield(a, currents)
        return jnp.sum(x) + 2*jnp.sum(y)
    grad = jax.jit(jax.grad(loss))(jnp.asarray(i))
    expected = np.asarray(a).sum(axis=(0,1))
    np.testing.assert_allclose(np.asarray(grad), np.stack([expected, 2*expected], axis=1), rtol=1e-6, atol=1e-6)


def test_torch_gpu_device():
    torch = pytest.importorskip('torch')
    device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else None
    if device is None:
        pytest.skip('torch GPU unavailable')
    a, i, _ = data()
    x, y = fields_from_leadfield(a, i, backend='torch', device=device)
    assert x.device.type == y.device.type == device
    expected = np.einsum('nce,ek->nck', a.astype(np.float64), i.astype(np.float64))
    np.testing.assert_allclose(x.cpu().numpy(), expected[:, :, 0], rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(y.cpu().numpy(), expected[:, :, 1], rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize('k', [1, 2, 31, 32, 33, 75, 97])
def test_metal_electrode_boundaries_and_native_views(k):
    if not available('metal'):
        pytest.skip('Metal unavailable')
    import mlx.core as mx
    a, i, _ = data(17, k)
    ax = mx.array(a.reshape(-1, k))
    ci = mx.array(i)
    # Reverse voxel rows and electrode axes through native MLX views.
    av = ax[::-1, ::-1]
    iv = ci[::-1, :]
    result = fields_from_leadfield(av, iv, backend='metal')
    expected = np.array(av, dtype=np.float64) @ np.array(iv, dtype=np.float64)
    expected = expected.reshape(-1, 3, 2)
    for c, out in enumerate(result):
        np.testing.assert_allclose(np.array(out), expected[:, :, c], rtol=2e-5, atol=3e-6)


def test_torch_end_to_end_gradient():
    torch = pytest.importorskip('torch')
    a, i, d = data(4, 3)
    currents = torch.tensor(i, dtype=torch.float64, requires_grad=True)
    lf = torch.tensor(a, dtype=torch.float64)
    directions = torch.tensor(d, dtype=torch.float64)
    def loss(c):
        x, y = fields_from_leadfield(lf, c)
        return envelope(x, y, directions, backend='torch').sum()
    assert torch.autograd.gradcheck(loss, (currents,), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_mlx_array_gradient():
    mx = pytest.importorskip('mlx.core')
    a, i, _ = data(4, 3)
    def loss(c):
        x, y = fields_from_leadfield(mx.array(a), c, backend='mlx')
        return mx.sum(x) + 2*mx.sum(y)
    grad = mx.grad(loss)(mx.array(i))
    expected = a.sum(axis=(0,1))
    np.testing.assert_allclose(np.array(grad), np.stack([expected, 2*expected], axis=1), rtol=2e-6, atol=2e-6)
