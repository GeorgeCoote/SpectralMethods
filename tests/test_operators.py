import math

import numpy as np
import pytest
import torch

from spectralmethods.operators import (
    BandedOperator,
    BiInfiniteBandedOperator,
    DiagonalOperator,
    FunctionOperator,
    IdentityOperator,
    MatrixOperator,
    n_to_z,
    z_to_n,
)


def _check_dispersion(A, n, big=None):
    """Columns < n of A and A* vanish in rows >= f(n) (c_n = 0)."""
    fn = A.f(n)
    big = big or fn + 10
    M = A.matrix(big, n)
    Ms = A.block(n, big).mH
    assert torch.all(M[fn:] == 0)
    assert torch.all(Ms[fn:] == 0)


def test_banded_block_matches_entries():
    A = BandedOperator({-2: lambda i: i + 1.0, 0: 3.0, 1: lambda i: 1j * i})
    i = torch.arange(7)[:, None]
    j = torch.arange(5)[None, :]
    assert torch.allclose(A.block(7, 5), A.entries(i, j).to(torch.complex128))
    assert torch.allclose(A.block((2, 6), (1, 4)), A.block(6, 4)[2:, 1:])
    sp = A.sparse_block(7, 5).toarray()
    assert np.allclose(sp, A.block(7, 5).numpy())
    assert A.f(10) == 12
    _check_dispersion(A, 10)


def test_adjoint_and_algebra():
    A = BandedOperator({-1: 2.0, 1: 1j})
    assert torch.allclose(A.H.matrix(6), A.matrix(6).mH)
    B = 2 * A - 1.5
    eye = torch.eye(5, dtype=torch.complex128)
    assert torch.allclose(B.matrix(5), 2 * A.matrix(5) - 1.5 * eye)
    assert B.f(5) == 6
    assert (A + IdentityOperator()).f(3) == 4


def test_function_operator_and_missing_dispersion():
    S = FunctionOperator(lambda i, j: (i == j + 1).double(), dispersion=lambda n: n + 1)
    assert S.f(4) == 5
    with pytest.raises(ValueError):
        FunctionOperator(lambda i, j: (i == j).double()).f(3)


def test_diagonal_and_matrix_operator():
    D = DiagonalOperator(lambda i: 1.0 / (i + 1), real=True)
    assert D.hermitian and D.f(5) == 5
    M = np.array([[1, 2, 0], [0, 3, 4], [5, 0, 6]], dtype=complex)
    A = MatrixOperator(M)
    assert np.allclose(A.matrix(5).numpy()[:3, :3], M)
    assert torch.all(A.matrix(5)[3:] == 0)
    _check_dispersion(A, 2)
    assert MatrixOperator(M + M.conj().T).hermitian


def test_integer_enumeration_roundtrip():
    k = torch.arange(-50, 51)
    assert torch.equal(n_to_z(z_to_n(k)), k)
    assert n_to_z(torch.arange(5)).tolist() == [0, 1, -1, 2, -2]


def test_bi_infinite_operator():
    alpha = (math.sqrt(5) - 1) / 2
    H = BiInfiniteBandedOperator(
        {-1: 1.0, 1: 1.0, 0: lambda x: 2 * torch.cos(2 * math.pi * alpha * x)}, hermitian=True
    )
    assert H.f(10) == 12
    M = H.matrix(9)
    assert torch.allclose(M, M.mH)
    i = torch.arange(9)[:, None]
    j = torch.arange(9)[None, :]
    assert torch.allclose(M, H.entries(i, j))
    _check_dispersion(H, 15)
