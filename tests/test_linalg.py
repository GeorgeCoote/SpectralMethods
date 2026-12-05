import numpy as np
import pytest
import torch

from spectralmethods.linalg import (
    eigenvalues_to_precision,
    inertia_negative,
    is_pos_def,
    ldl_negative_direction,
    shifted_sigma_min,
)


def _rand(m, n):
    return torch.randn(m, n, dtype=torch.complex128)


@pytest.mark.parametrize("method", ["svd", "gram", "sparse"])
def test_shifted_sigma_min_matches_numpy(method):
    M = _rand(14, 10)
    z = torch.tensor([0.3 + 0.1j, -1.0, 2j], dtype=torch.complex128)
    got = shifted_sigma_min(M, z, method=method)
    eye = np.eye(14, 10)
    ref = np.array([np.linalg.svd(M.numpy() - zz * eye, compute_uv=False)[-1] for zz in z.numpy()])
    if method == "svd":
        assert np.allclose(got.numpy(), ref, rtol=1e-10)
    else:  # residual-based upper bounds
        assert np.all(got.numpy() >= ref * (1 - 1e-12))
        assert np.allclose(got.numpy(), ref, rtol=1e-6)


def test_shifted_sigma_min_cholesky_resolution():
    M = _rand(12, 8)
    z = torch.tensor([0.5j, 1.0], dtype=torch.complex128)
    h = 1e-3
    got = shifted_sigma_min(M, z, method="cholesky", resolution=h).numpy()
    ref = shifted_sigma_min(M, z, method="svd").numpy()
    assert np.all(got >= ref - 1e-12) and np.all(got - ref < h + 1e-12)


def test_col_offset():
    M = _rand(12, 8)
    shifted_eye = torch.eye(12, 11, dtype=torch.complex128)[:, 3:]
    z = torch.tensor([0.7 + 0.2j], dtype=torch.complex128)
    got = shifted_sigma_min(M, z, col_offset=3)
    ref = np.linalg.svd((M - z[0] * shifted_eye).numpy(), compute_uv=False)[-1]
    assert np.isclose(float(got[0]), ref)


def test_is_pos_def_batched():
    S = torch.stack([torch.eye(3), -torch.eye(3)]).to(torch.complex128)
    assert is_pos_def(S).tolist() == [True, False]


@pytest.mark.parametrize("seed", range(5))
def test_inertia_ldl_matches_eigh(seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((9, 9)) + 1j * rng.standard_normal((9, 9))
    H = X + X.conj().T
    H[0, 0] = 0.0  # encourage 2x2 pivots
    assert inertia_negative(H, "ldl") == inertia_negative(H, "eigh")


def test_eigenvalues_bisection():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((6, 6))
    H = X + X.T
    lam = eigenvalues_to_precision(H, 1e-4, method="bisection")
    assert np.allclose(lam, np.linalg.eigvalsh(H), atol=1e-4)


def test_ldl_negative_direction():
    H = np.diag([3.0, 1.0, -0.5, 2.0]) + 0.1
    x = ldl_negative_direction(H)
    assert (x.conj() @ H @ x).real < 0
    with pytest.raises(ValueError):
        ldl_negative_direction(np.eye(3))
