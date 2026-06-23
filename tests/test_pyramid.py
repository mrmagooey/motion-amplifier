import numpy as np
from evm import pyramid


def test_build_returns_levels_plus_one():
    img = np.random.rand(64, 48, 3).astype(np.float32)
    pyr = pyramid.build_laplacian(img, levels=4)
    assert len(pyr) == 5
    assert pyr[0].shape == (64, 48, 3)  # finest matches input


def test_reconstruct_is_identity():
    img = np.random.rand(64, 48, 3).astype(np.float32)
    pyr = pyramid.build_laplacian(img, levels=4)
    out = pyramid.reconstruct(pyr)
    assert out.shape == img.shape
    assert np.allclose(out, img, atol=1e-4)


def test_reconstruct_identity_odd_dimensions():
    img = np.random.rand(57, 31, 3).astype(np.float32)
    pyr = pyramid.build_laplacian(img, levels=3)
    out = pyramid.reconstruct(pyr)
    assert out.shape == img.shape
    assert np.allclose(out, img, atol=1e-4)


def test_build_reconstruct_accept_explicit_backend():
    import numpy as np
    from evm import pyramid, backend
    img = np.random.rand(40, 28, 3).astype(np.float32)
    pyr = pyramid.build_laplacian(img, 3, backend=backend)
    out = pyramid.reconstruct(pyr, backend=backend)
    assert np.allclose(out, img, atol=1e-4)
