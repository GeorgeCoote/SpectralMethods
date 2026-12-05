"""Facts about operators: declaration, implications, provenance and composition rules."""

import numpy as np
import pytest
import torch

from spectralmethods import library
from spectralmethods.operators import (
    BandedOperator,
    BiInfiniteBandedOperator,
    DiagonalOperator,
    Facts,
    IdentityControl,
    MatrixOperator,
)
from spectralmethods.pde import HermiteOperator, hermite_symbols


def _hermite(expr, **kw):
    return HermiteOperator(expr, **kw)


def test_declare_validates_and_withdraws():
    A = BandedOperator({0: lambda i: i + 0.0})
    assert A.facts == Facts()
    assert A.declare(bounded_below=True, lower_bound=0.0) is A
    assert A.facts.lower_bound == 0.0 and A.facts.source("bounded_below") == "declared"
    A.declare(lower_bound=None)
    assert A.facts.lower_bound is None and A.facts.bounded_below
    with pytest.raises(TypeError, match="unknown operator fact"):
        A.declare(compact=True)
    with pytest.raises(TypeError):
        A.declare(normal=1)
    with pytest.raises(ValueError):
        A.declare(norm_bound=-1.0)
    with pytest.raises(TypeError, match="unknown operator fact"):
        BandedOperator({0: 1.0}, hermitain=True)  # typos in constructor facts are caught


def test_implications():
    f = Facts.make(self_adjoint=True, norm_bound=3.0)
    from spectralmethods.operators.facts import closure

    c = closure(f)
    assert c.symmetric and c.normal and c.bounded and c.bounded_below
    assert c.lower_bound == -3.0 and c.source("lower_bound") == "derived"
    # bounded + (certified) symmetric => self-adjoint
    assert closure(Facts.make(symmetric=True, bounded=True)).self_adjoint
    # ... but a detected symmetry certifies nothing
    from spectralmethods.operators.facts import merge

    d = merge(Facts.make("detected", symmetric=True), Facts.make(bounded=True))
    assert d.symmetric and not d.self_adjoint and not d.certified("symmetric")
    with pytest.raises(ValueError):
        Facts.make("detected", normal=True)


def test_structural_facts_of_banded_operators():
    J = BandedOperator({-1: 1.0, 1: 1.0})  # no declaration needed
    assert J.facts.self_adjoint and J.facts.norm_bound == 2.0
    assert J.facts.source("self_adjoint") == "derived" and J.facts.entry_error_at(10) == 0.0
    assert isinstance(J.resolvent_control, IdentityControl)
    N = BandedOperator({0: 1.0, 1: 2.0})
    assert N.facts.norm_bound == 3.0 and not N.facts.symmetric and not N.facts.normal
    C = BandedOperator({0: lambda i: 1.0 / (i + 1)})  # callables: nothing derived
    assert not C.facts.bounded and C.facts.entry_error is None
    arr = BandedOperator({0: np.array([1.0, -4.0, 2.0])})
    assert arr.facts.norm_bound == 4.0 and not arr.facts.symmetric
    B = BiInfiniteBandedOperator({-1: 2.0, 1: 2.0, 0: 1j})
    assert B.facts.norm_bound == 5.0 and not B.facts.symmetric
    D = DiagonalOperator(lambda i: 1j * i)
    assert D.facts.normal and not D.facts.bounded and D.has_resolvent_control
    M = MatrixOperator(np.array([[0.0, 3.0], [4.0, 0.0]]), pad=2.0)
    assert M.facts.norm_bound == pytest.approx(5.0) and not M.facts.symmetric


def test_sum_rule_kato_rellich():
    x, D = hermite_symbols(1)
    lap = _hermite(-D[0] ** 2, hermitian=True)
    quartic = _hermite(-(x[0] ** 4), hermitian=True)
    S = lap + quartic  # -d^2/dx^2 - x^4: symmetric but not essentially self-adjoint
    assert S.hermitian and not S.facts.self_adjoint and not S.has_resolvent_control
    J = library.free_jacobi()
    assert (lap + J).facts.self_adjoint  # a bounded self-adjoint perturbation is fine
    assert (J + J).facts.norm_bound == 4.0 and (J + J).facts.lower_bound == -4.0
    H = library.harmonic_oscillator()  # lower bound 1
    assert (H + H).facts.lower_bound == 2.0
    assert (H + 3).facts.lower_bound == 4.0 and (H + 3).facts.self_adjoint
    # normal + c I is normal, a genuine sum of normal operators is not
    S1 = library.shift(bilateral=True)
    assert (S1 + 2j).facts.normal and not (S1 + S1.H * 1j).facts.normal


def test_scaled_and_adjoint_rules():
    H = library.harmonic_oscillator()
    assert (2 * H).facts.lower_bound == 2.0
    assert not (-H).facts.bounded_below  # unbounded above, so -H is not bounded below
    assert (-H).facts.self_adjoint
    assert not (1j * H).facts.self_adjoint and (1j * H).facts.normal
    J = library.free_jacobi()
    assert (-J).facts.bounded_below and (-J).facts.lower_bound == -2.0  # via boundedness
    assert (0 * H).facts.norm_bound == 0.0
    S = library.shift()
    assert S.H.facts.norm_bound == 1.0
    assert S.H.resolvent_control is S.resolvent_control  # explicit control carried over
    A = BandedOperator({0: 1.0, 1: 2.0}, entry_error=1e-3)
    assert (2 * A).facts.entry_error_at(5) == pytest.approx(2e-3)
    assert (A + A.H).facts.entry_error_at(5) == pytest.approx(2e-3)


def test_facts_are_derived_lazily():
    A = BandedOperator({0: 1.0, 1: 2.0})
    B, C = A + 1, 3 * A.H
    assert not B.has_resolvent_control and not C.has_resolvent_control
    A.declare(normal=True)  # declared after B and C were built
    assert B.facts.normal and B.has_resolvent_control
    assert C.facts.normal and isinstance(C.resolvent_control, IdentityControl)


def test_detected_symmetry_propagates_as_detected():
    x, D = hermite_symbols(1)
    H = _hermite(-D[0] ** 2 - x[0] ** 4)
    assert H.facts.source("symmetric") == "detected"
    for B in (H.H, 2 * H, H + 1, H + H):
        assert B.hermitian and B.facts.source("symmetric") == "detected"
        assert not B.facts.self_adjoint
    H.hermitian = False
    assert not H.hermitian
    H.hermitian = True
    assert H.facts.source("self_adjoint") == "declared"


def test_library_declarations():
    assert library.anharmonic_oscillator("V1").facts.bounded_below
    assert not library.anharmonic_oscillator({2: 1.0, 3: 1.0}).facts.bounded_below
    assert library.harmonic_oscillator(3).facts.lower_bound == 3.0
    V = library.random_site_potential(2.0)
    am = library.almost_mathieu(0.3, 1.5, perturbation=V)
    assert am.facts.norm_bound == pytest.approx(2 + 3 + 2) and am.facts.normal
    assert not library.almost_mathieu(0.3, perturbation=lambda x: x.double()).facts.bounded
    assert library.hatano_nelson().facts.normal
    assert not library.hatano_nelson(disorder=1.0).facts.normal
    assert library.shift(bilateral=True).facts.normal
    assert not library.shift().facts.normal and library.shift().has_resolvent_control
    # a declared norm bound is a real bound on the truncations
    for A in (am, library.anderson(2.0), library.hatano_nelson(disorder=1.0)):
        M = A.matrix(80, device="cpu", dtype=torch.complex128)
        assert torch.linalg.matrix_norm(M, ord=2) <= A.facts.norm_bound + 1e-12


def test_requirement_table_documents_every_routine():
    from pathlib import Path

    from spectralmethods.sci._requirements import REQUIREMENTS

    theory = (Path(__file__).resolve().parent.parent / "docs" / "theory.rst").read_text("utf-8")
    for name in REQUIREMENTS:
        assert f"{name}`" in theory, f"{name} missing from the table in docs/theory.rst"


def _exact_errors(op, exact, N):
    """max |computed - exact| over the N x N block, with the exact entries as Fractions."""
    from fractions import Fraction

    blk = op.sparse_block(N, N).toarray()
    return max(
        abs(Fraction(complex(blk[i, j]).real) - exact(i, j)) for i in range(N) for j in range(N)
    )


def test_composite_entry_errors_cover_rounding():
    from fractions import Fraction

    from spectralmethods.operators.facts import UNIT_ROUNDOFF

    A, B = BandedOperator({0: 0.1}), BandedOperator({0: 0.2})  # entries exactly as given
    S = A + B  # fl(0.1 + 0.2) = 0.30000000000000004 is not the exact sum of the two doubles
    N = 4
    exact_sum = Fraction(0.1) + Fraction(0.2)
    err = _exact_errors(S, lambda i, j: exact_sum if i == j else 0, N)
    assert err > 0  # the rounding really happens ...
    assert err <= S.facts.entry_error_at(N)  # ... and is covered
    assert S.facts.entry_error_at(N) <= 4 * UNIT_ROUNDOFF * 0.31
    T = 3 * A  # fl(3 * 0.1) is not exact either
    exact_t = 3 * Fraction(0.1)
    assert 0 < _exact_errors(T, lambda i, j: exact_t if i == j else 0, N)
    assert _exact_errors(T, lambda i, j: exact_t if i == j else 0, N) <= T.facts.entry_error_at(N)
    # nested composites accumulate one rounding term per level
    U = (A + B) + 0.7
    exact_u = exact_sum + Fraction(0.7)
    assert _exact_errors(U, lambda i, j: exact_u if i == j else 0, N) <= U.facts.entry_error_at(N)
    assert U.facts.entry_error_at(N) > S.facts.entry_error_at(N)
    assert (0 * A).facts.entry_error_at(N) == 0.0  # exact zeros
    assert "u*max|A_ij|" in repr(S.facts)


def test_certify_composite_operator():
    pytest.importorskip("mpmath")
    from spectralmethods.sci import comp_spec_ub
    from spectralmethods.verify import certify_spectrum

    J = library.free_jacobi() + 0.1  # Sp = [-1.9, 2.1]; entries 0.1 on the diagonal (rounded)
    assert J.facts.entry_error_at(J.f(20)) > 0
    res = comp_spec_ub(J, 20, region=(1.8, 2.2), spacing=0.05)
    out = certify_spectrum(J, res, max_points=3)  # no warning: accuracy is derived
    assert np.all(out >= res.errors[:3] - 1e-9)
