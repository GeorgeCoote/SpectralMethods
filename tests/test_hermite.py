import numpy as np
import torch

from spectralmethods.pde import (
    HermiteOperator,
    hermite_functions,
    hermite_symbols,
    shell_enumeration,
)


def test_harmonic_oscillator_is_diagonal():
    x, D = hermite_symbols(1)
    H = HermiteOperator(-D[0] ** 2 + x[0] ** 2)
    assert H.hermitian
    M = H.matrix(10).numpy()
    assert np.allclose(M, np.diag(2 * np.arange(10) + 1))


def test_commutator_and_adjoint():
    x, D = hermite_symbols(1)
    C = HermiteOperator(D[0] * x[0] - x[0] * D[0], hermitian=False)  # [d/dx, x] = I
    assert np.allclose(C.matrix(8).numpy(), np.eye(8))
    T = HermiteOperator(-D[0] ** 2 + 1j * x[0] ** 3)
    assert not T.hermitian
    assert np.allclose(T.H.matrix(12).numpy(), T.matrix(12).numpy().conj().T)


def test_dispersion_is_exact_1d_and_2d():
    x, D = hermite_symbols(1)
    T = HermiteOperator(-D[0] ** 2 + x[0] ** 4)
    n = 15
    M = T.matrix(T.f(n) + 10, n)
    assert T.f(n) == n + 4
    assert torch.all(M[T.f(n) :] == 0)
    x2, D2 = hermite_symbols(2)
    T2 = HermiteOperator(-(D2[0] ** 2 + D2[1] ** 2) + x2[0] ** 2 * x2[1] ** 2)
    n = 20
    fn = T2.f(n)
    M = T2.matrix(fn + 30, n)
    assert torch.all(M[fn:] == 0)
    assert torch.any(M[:fn] != 0)


def test_2d_harmonic_multiplicities():
    x, D = hermite_symbols(2)
    H = HermiteOperator(-(D[0] ** 2 + D[1] ** 2) + x[0] ** 2 + x[1] ** 2)
    ev = np.sort(H.finite_section_eigenvalues(36).real)
    assert np.allclose(ev[:6], [2, 4, 4, 6, 6, 6])


def test_shell_enumeration():
    idx = shell_enumeration(2, 2)
    assert idx.shape == (9, 2)
    assert np.all(np.diff(idx.max(axis=1)) >= 0)
    assert len({tuple(r) for r in idx}) == 9


def test_hermite_functions_orthonormal():
    x = np.linspace(-12, 12, 4001)
    psi = hermite_functions(6, x)
    G = psi @ psi.T * (x[1] - x[0])
    assert np.allclose(G, np.eye(7), atol=1e-8)


def test_matrix_elements_against_quadrature():
    x, D = hermite_symbols(1)
    T = HermiteOperator(x[0] ** 3 + 2 * D[0] * x[0], hermitian=False)
    grid = np.linspace(-14, 14, 8001)
    h = grid[1] - grid[0]
    psi = hermite_functions(12, grid)
    Tpsi = grid**3 * psi + 2 * np.gradient(grid * psi, h, axis=1)
    Mq = psi @ Tpsi.T * h  # Mq[i, j] = <psi_i, T psi_j>
    M = T.matrix(8).numpy()
    assert np.allclose(M, Mq[:8, :8], atol=1e-4)
