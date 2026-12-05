import math

import numpy as np
import pytest
import torch

from spectralmethods.operators import (
    BandedOperator,
    BiInfiniteBandedOperator,
    DiagonalOperator,
    FunctionControl,
    FunctionOperator,
    IdentityControl,
    IdentityOperator,
    LinearControl,
    MatrixOperator,
    MissingResolventControl,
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


def test_resolvent_control_is_never_assumed():
    A = BandedOperator({0: 1.0, 1: 2.0})  # non-normal, no control supplied
    assert not A.has_resolvent_control
    with pytest.raises(MissingResolventControl):
        _ = A.resolvent_control
    with pytest.raises(MissingResolventControl):
        _ = A.H.resolvent_control
    with pytest.raises(MissingResolventControl):
        _ = (2 * A).resolvent_control
    A.resolvent_control = LinearControl(3.0)
    assert A.has_resolvent_control and A.H.resolvent_control is A.resolvent_control


def test_resolvent_control_implied_only_where_valid():
    J = BandedOperator({-1: 1.0, 1: 1.0}, hermitian=True)
    assert isinstance(J.resolvent_control, IdentityControl)  # spectral theorem
    assert isinstance(DiagonalOperator(lambda i: 1j * i).resolvent_control, IdentityControl)
    # sums of normal operators need not be normal: control is not inherited
    S = BandedOperator({-1: 1.0}, resolvent_control=IdentityControl())
    assert not (S + S.H * 1j).has_resolvent_control
    assert (J + 2 * J).has_resolvent_control  # sum of self-adjoint operators


def test_scaled_resolvent_control():
    # g_m(x) = x^2 / m for A gives |a| g_{ceil(m/|a|)}(x/|a|) for aA
    A = BandedOperator({0: 1.0, 1: 1.0},
                       resolvent_control=FunctionControl(lambda m, x: x**2 / m,
                                                         lambda m, y: (m * y).sqrt()))
    a = 2.0
    g = (a * A).resolvent_control
    x = torch.tensor([0.5, 1.0, 3.0], dtype=torch.float64)
    m = 5
    expected = a * (x / a) ** 2 / math.ceil(m / a)
    assert torch.allclose(g(m, x), expected)
    assert torch.allclose(g.inverse(m, g(m, x)), x)


def test_detected_symmetry_does_not_imply_resolvent_control():
    from spectralmethods.pde import HermiteOperator, hermite_symbols

    x, D = hermite_symbols(1)
    H = HermiteOperator(-D[0] ** 2 - x[0] ** 4)  # symmetric, not essentially self-adjoint
    assert H.hermitian and not H.has_resolvent_control
    with pytest.raises(MissingResolventControl, match="hermitian=True"):
        _ = H.resolvent_control
    # derived operators inherit "detected", not "declared"
    for B in (H.H, 2 * H, H + 1, H + H):
        assert B.hermitian and not B.has_resolvent_control
    # declaring it (at construction or afterwards) implies the identity
    assert HermiteOperator(-D[0] ** 2 + x[0] ** 2, hermitian=True).has_resolvent_control
    H.hermitian = True
    assert isinstance(H.resolvent_control, IdentityControl)

    # an exactly Hermitian finite matrix (plus 0) is a bounded self-adjoint operator ...
    M = MatrixOperator(np.array([[1.0, 2.0], [2.0, 3.0]]))
    assert M.facts.self_adjoint and M.has_resolvent_control
    # ... but symmetry up to rounding is only detected
    M = MatrixOperator(np.array([[1.0, 2.0], [2.0 + 1e-14, 3.0]]))
    assert M.hermitian and not M.facts.self_adjoint and not M.has_resolvent_control
    assert M.facts.source("symmetric") == "detected"
    assert MatrixOperator(np.eye(2), hermitian=True).has_resolvent_control


def test_shifted_resolvent_control():
    # g_m(x) = x^2 / m for A gives g_{m + ceil|c|} for A + c
    A = BandedOperator({0: 1.0, 1: 1.0},
                       resolvent_control=FunctionControl(lambda m, x: x**2 / m,
                                                         lambda m, y: (m * y).sqrt()))
    x = torch.tensor([0.5, 1.0, 3.0], dtype=torch.float64)
    for B, k in [(A + 2.5, 3), (2.5 + A, 3), (A - 1j, 1), (A + 2 * IdentityOperator(), 2)]:
        g = B.resolvent_control
        assert torch.allclose(g(4, x), x**2 / (4 + k))
        assert torch.allclose(g.inverse(4, g(4, x)), x)
    # c - A = (-A) + c: scaling by -1 then shifting
    g = (3.0 - A).resolvent_control
    assert torch.allclose(g(4, x), x**2 / (4 + 3))
    # identity / linear controls are unchanged; missing stays missing
    S = BandedOperator({-1: 1.0}, resolvent_control=LinearControl(2.0))
    assert (S + 5).resolvent_control is S.resolvent_control
    assert not (BandedOperator({0: 1.0, 1: 2.0}) + 1).has_resolvent_control
    # a genuine sum of two operators is still not inherited
    assert not (S + S).has_resolvent_control


def test_entries_are_double_precision():
    assert torch.get_default_dtype() == torch.float32  # torch default, single precision
    A = BandedOperator({0: 0.1, 1: 0.5j})  # scalars were stored in float32
    assert A.block(2, 2)[0, 0].item() == 0.1 and A.sparse_block(2, 2).toarray()[0, 0] == 0.1
    D = DiagonalOperator(lambda i: 1.0 / (i + 1))  # float32 under the default dtype
    assert D.block(3, 3)[2, 2].item() == 1 / 3 and D.sparse_block(3, 3).toarray()[2, 2] == 1 / 3
    F = FunctionOperator(lambda i, j: 1.0 / (i + j + 1), dispersion=lambda n: n)
    assert F.matrix(3)[1, 1].item() == 1 / 3
    assert torch.get_default_dtype() == torch.float32  # restored afterwards
