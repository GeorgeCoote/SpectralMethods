"""Tests of the algorithms of Colbrook & Hansen on operators with known spectra."""

import numpy as np
import pytest
import torch

from spectralmethods import library
from spectralmethods.operators import (
    AssumptionWarning,
    BandedOperator,
    DiagonalOperator,
    FunctionControl,
    LinearControl,
    MissingResolventControl,
)
from spectralmethods.sci import (
    Box,
    Disc,
    DistSpec,
    approx_eigenvector,
    comp_inv_g,
    comp_spec_ub,
    disc_spec_empty,
    discrete_spec,
    discretise_compact_set,
    dist_spec_reference,
    ess_spec,
    multiplicity,
    pseudo_spec_ub,
    pseudospectrum_intersects,
    spec_class,
    spec_gap,
    spectrum_intersects,
)

# ------------------------------------------------------------------------------- CompInvg


def test_comp_inv_g_search_and_exact():
    y = torch.tensor([0.33, 1.0, 0.0])
    got = comp_inv_g(10, y, lambda x: x**2)
    assert torch.allclose(got, torch.tensor([0.6, 1.1, 0.1], dtype=torch.float64))
    assert torch.allclose(comp_inv_g(10, y, LinearControl(2.0)), 2 * y.double())
    grid = comp_inv_g(10, y, LinearControl(2.0), exact=False)
    assert torch.all(grid > 2 * y.double()) and torch.all(grid - 2 * y.double() <= 0.1 + 1e-12)


def test_comp_inv_g_family_depends_on_m():
    g = FunctionControl(lambda m, x: x / m)
    out = comp_inv_g(100, torch.tensor([0.5, 0.5]), g, m=torch.tensor([1, 3]))
    assert np.allclose(out.numpy(), [0.51, 1.51])


# ------------------------------------------------------------------------------- DistSpec


def test_distspec_diagonal_is_distance():
    D = DiagonalOperator(lambda i: i + 1.0, real=True)
    z = torch.tensor([2.5, 0.2 + 0.1j, 7 + 1j], dtype=torch.complex128)
    exact = np.array([0.5, np.hypot(0.8, 0.1), 1.0])
    for method in ["svd", "gram", "sparse"]:
        assert np.allclose(DistSpec(D, 40, method=method)(z).numpy(), exact, rtol=1e-8)


def test_distspec_reference_matches_cholesky():
    A = BandedOperator({-1: 1.0, 0: lambda i: 0.3 * i, 1: 0.5j})
    for z in [0.4 + 0.2j, 1.3 - 0.1j]:
        ref = dist_spec_reference(A, 12, z)
        fast = float(DistSpec(A, 12, method="cholesky")(torch.tensor([z]))[0])
        assert np.isclose(ref, fast)


def test_distspec_decreases_in_n():
    A = library.free_jacobi()
    z = torch.tensor([2.3 + 0j, 0.5 + 0.5j])
    vals = [DistSpec(A, n)(z).numpy() for n in (10, 40, 160)]
    assert np.all(vals[0] >= vals[1] - 1e-12) and np.all(vals[1] >= vals[2] - 1e-12)


# ------------------------------------------------------------------------------- CompSpecUB


def test_comp_spec_ub_jacobi_error_bounds_hold():
    J = library.free_jacobi()  # Sp = [-2, 2]
    res = comp_spec_ub(J, 100, region=(-3, 3), spacing=0.01)
    dist = np.maximum(np.abs(res.points.real) - 2, 0)
    assert np.all(dist <= res.errors + 1e-12)
    assert res.points.real.min() < -1.95 and res.points.real.max() > 1.95
    assert res.error_bound < 0.05


def test_comp_spec_ub_unilateral_shift_disc():
    S = library.shift()
    res = comp_spec_ub(S, 40, region=(-1.5, 1.5, -1.5, 1.5), spacing=0.05)
    dist = np.maximum(np.abs(res.points) - 1, 0)
    assert np.all(dist <= res.errors + 1e-12)
    assert len(res) > 100  # fills the disc


def test_comp_spec_ub_paper_grid_small():
    D = DiagonalOperator(lambda i: torch.where(i % 2 == 0, 1.0, -1.0), real=True)
    res = comp_spec_ub(D, 6)  # Grid(6) on the real line
    assert set(np.round(res.points.real, 8)) == {-1.0, 1.0}
    assert np.allclose(res.errors, 0)


def test_comp_spec_ub_respects_resolvent_control():
    A = library.harmonic_oscillator()
    A.resolvent_control = LinearControl(3.0)
    res = comp_spec_ub(A, 30, region=(0, 4, -1, 1), spacing=0.1, real=False)
    res_normal = comp_spec_ub(library.harmonic_oscillator(), 30, region=(0, 4, -1, 1),
                              spacing=0.1, real=False)
    assert res.error_bound >= res_normal.error_bound


def test_comp_spec_ub_insists_on_resolvent_control():
    A = library.imaginary_cubic()  # non-normal, no known control
    with pytest.raises(MissingResolventControl):
        comp_spec_ub(A, 20, region=(0, 2, -1, 1), spacing=0.5)
    with pytest.raises(MissingResolventControl):
        DistSpec(A, 20).error_bound(torch.tensor([1.0 + 0j]))
    # pseudospectra need none
    pseudo_spec_ub(A, 20, 0.5, region=(0, 2, -1, 1), spacing=0.5)


def test_comp_spec_ub_shifted_shift_bounds_hold():
    S = library.shift() + (0.5 + 0.5j)  # Sp = closed unit disc centred at 0.5 + 0.5i
    res = comp_spec_ub(S, 40, region=(-1, 2, -1, 2), spacing=0.1)
    dist = np.maximum(np.abs(res.points - (0.5 + 0.5j)) - 1, 0)
    assert len(res) > 100 and np.all(dist <= res.errors + 1e-12)


def test_anharmonic_v1_ground_state():
    A = library.anharmonic_oscillator("V1")
    res = comp_spec_ub(A, 300, region=(-2.05, -1.95), spacing=1e-3)
    k = np.argmin(np.abs(res.points + 2))
    assert abs(res.points[k] + 2) <= res.errors[k] + 1e-12
    assert res.errors[k] < 1e-5


# ------------------------------------------------------------------------------- PseudoSpecUB


def test_pseudospectrum_normal_operator_inclusion():
    D = DiagonalOperator(lambda i: torch.where(i % 2 == 0, 0.0, 1.0), real=True)
    eps = 0.2
    res = pseudo_spec_ub(D, 10, eps, region=(-0.5, 1.5, -0.5, 0.5), spacing=0.05)
    d = np.minimum(np.abs(res.points), np.abs(res.points - 1))
    assert np.all(d < eps + 1e-12)
    assert len(res.level_set(0.1)) < len(res)


def test_pseudospectrum_imaginary_airy_nonempty():
    A = library.imaginary_airy()
    res = pseudo_spec_ub(A, 150, 1e-2, region=(0, 5, -1, 1), spacing=0.25)
    assert len(res) > 0  # spectrum is empty, pseudospectrum is not


# ------------------------------------------------------------------------------- TestSpec


def test_discretise_compact_set_hausdorff():
    for K in [Box(0, 1, -0.5, 0.5), Disc(1j, 0.7)]:
        pts = discretise_compact_set(K, 4)
        fine = discretise_compact_set(K, 8)
        d = np.abs(fine[:, None] - pts[None, :]).min(axis=1).max()
        assert d <= 2.0**-5 + 1e-12


def test_spectrum_intersects():
    D = DiagonalOperator(lambda i: 1.0 / (i + 1), real=True)
    assert spectrum_intersects(D, Box(0.45, 0.55), 50, 6).answer
    assert not spectrum_intersects(D, Box(0.6, 0.9), 50, 6).answer
    assert pseudospectrum_intersects(D, Box(0.6, 0.9), 50, 6, eps=0.2).answer


# ------------------------------------------------------------------------------- SpecGap / Class


def test_spec_gap():
    assert spec_gap(DiagonalOperator(lambda i: i + 1.0, real=True, lower_bound=1.0), 30, 5).answer
    assert not spec_gap(DiagonalOperator(lambda i: 1.0 / (i + 1), real=True, norm_bound=1.0),
                        30, 5).answer
    double = DiagonalOperator(lambda i: torch.where(i < 2, 1.0, 2.0 + 0 * i), real=True,
                              norm_bound=2.0)
    assert not spec_gap(double, 30, 5).answer
    with pytest.raises(ValueError):
        spec_gap(library.shift(), 10, 2)


@pytest.mark.parametrize(
    "diag, expected",
    [
        (lambda i: torch.where(i == 0, -1.0, 1.0 / i.clamp(min=1)), 1),
        (lambda i: torch.where(i < 2, -1.0, 1.0 / i.clamp(min=1)), 2),
        (lambda i: torch.where(i % 2 == 0, 0.0, 1.0), 3),
        (lambda i: 1.0 / (i + 1.0), 4),
    ],
)
def test_spec_class(diag, expected):
    A = DiagonalOperator(diag, real=True, norm_bound=1.0)
    res = spec_class(A, 40, 4, region=(-2, 2), spacing=0.01, k_values=[10, 20, 40])
    assert res.answer == expected


# ------------------------------------------------------------------------------- discrete spectra


def _compact_plus_eigs():
    # Sp = {-1} ∪ {1/i : i >= 1} ∪ {0}; Sp_ess = {0}; -1 and 1 are far from 0
    return DiagonalOperator(lambda i: torch.where(i == 0, -1.0, 1.0 / i.clamp(min=1)), real=True,
                            norm_bound=1.0)


def test_ess_spec_contains_accumulation_point_only():
    A = _compact_plus_eigs()
    E = ess_spec(A, 60, 4, region=(-1.5, 1.5))
    assert np.any(np.abs(E.centres) < 1e-12)
    assert E.distance(np.array([-1.0, 0.0]))[0] > 0.5
    assert E.distance(np.array([0.0]))[0] == 0


def test_discrete_spec_and_multiplicity():
    A = _compact_plus_eigs()
    res = discrete_spec(
        A, 60, 4, max_k=6, multiplicities=True,
        spectrum_kwargs=dict(region=(-1.5, 1.5), spacing=0.01),
        ess_kwargs=dict(region=(-1.5, 1.5)),
    )
    assert np.any(np.isclose(res.points, -1.0))
    assert np.all(res.multiplicities == 1)
    A2 = DiagonalOperator(lambda i: torch.where(i < 2, -1.0, 1.0 / i.clamp(min=1)), real=True,
                          norm_bound=1.0)
    assert multiplicity(A2, 60, 4, -1.0) == 2


def test_disc_spec_empty():
    kw = dict(spectrum_kwargs=dict(region=(-0.5, 1.5), spacing=0.01),
              ess_kwargs=dict(region=(-0.5, 1.5)))
    assert disc_spec_empty(_compact_plus_eigs(), 60, 4, **kw).answer
    infinite_mult = DiagonalOperator(lambda i: torch.where(i % 2 == 0, 0.0, 1.0), real=True,
                                     norm_bound=1.0)
    assert not disc_spec_empty(infinite_mult, 60, 4, **kw).answer


@pytest.mark.parametrize("method", ["eigh", "ldl"])
def test_approx_eigenvector(method):
    H = library.harmonic_oscillator()
    z = 3.0 + 1e-3
    ev = approx_eigenvector(H, 20, z, delta=1e-6, method=method)
    assert ev.residual <= ev.bound
    assert np.isclose(np.linalg.norm(ev.vector), 1)
    assert abs(ev.vector[1]) > 0.99  # psi_1 is the eigenfunction of 3


# ------------------------------------------------------------------------------- assumptions


def test_routines_warn_when_guarantee_hypotheses_are_missing():
    D = DiagonalOperator(lambda i: 1.0 / (i + 1), real=True)  # bounded, but not established
    with pytest.warns(AssumptionWarning, match=r"bounded below.*declare it"):
        res = spec_gap(D, 20, 4)
    assert res.info["assumptions"]["missing"] == ["bounded_below"]
    D.declare(norm_bound=1.0)  # bounded + self-adjoint => bounded below
    res = spec_gap(D, 20, 4)
    assert res.info["assumptions"]["missing"] == []
    assert res.info["assumptions"]["established"] == {"self_adjoint": "declared",
                                                      "bounded_below": "derived"}


def test_detected_symmetry_does_not_satisfy_self_adjointness():
    from spectralmethods.pde import HermiteOperator, hermite_symbols

    x, D = hermite_symbols(1)
    H = HermiteOperator(-D[0] ** 2 - x[0] ** 4)  # symmetric, not essentially self-adjoint
    with pytest.warns(AssumptionWarning, match="self-adjoint"):
        spec_gap(H, 10, 2)
    with pytest.raises(ValueError, match="Hermitian"):
        spec_gap(library.shift(), 10, 2)  # not even a Hermitian matrix: error, no warning


def test_real_search_without_self_adjointness_warns():
    S = library.hatano_nelson()  # normal (identity control), spectrum an ellipse in C
    with pytest.warns(AssumptionWarning, match="real line"):
        res = comp_spec_ub(S, 30, region=(-3, 3), spacing=0.05, real=True)
    # the points found and their error bounds stay valid
    theta = np.linspace(0, 2 * np.pi, 20001)
    ellipse = np.exp(0.5 + 1j * theta) + np.exp(-0.5 - 1j * theta)
    dist = np.abs(res.points[:, None] - ellipse[None, :]).min(axis=1)
    assert len(res) > 0 and np.all(dist <= res.errors + 1e-3)


def test_nested_routines_warn_once():
    A = DiagonalOperator(lambda i: torch.where(i == 0, -1.0, 1.0 / i.clamp(min=1)), real=True)
    with pytest.warns(AssumptionWarning) as record:
        discrete_spec(A, 40, 4, max_k=5, multiplicities=True,
                      spectrum_kwargs=dict(region=(-1.5, 1.5), spacing=0.02),
                      ess_kwargs=dict(region=(-1.5, 1.5)))
    assert len([w for w in record if issubclass(w.category, AssumptionWarning)]) == 1


def test_missing_resolvent_control_still_raises():
    A = library.hatano_nelson(disorder=1.0)  # bounded but non-normal, no control
    with pytest.raises(MissingResolventControl):
        discrete_spec(A, 20, 2)
