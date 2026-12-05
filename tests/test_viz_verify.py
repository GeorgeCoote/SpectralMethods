import matplotlib.pyplot as plt
import numpy as np
import pytest

from spectralmethods import library, viz
from spectralmethods.sci import (
    DistSpec,
    comp_spec_ub,
    discrete_spec,
    ess_spec,
    pseudo_spec_ub,
)


def test_plots_run():
    J = library.free_jacobi()
    res = comp_spec_ub(J, 40, region=(-3, 3), spacing=0.05)
    res.plot()
    res.field.plot()
    viz.compare_with_finite_section(J, 40, res)
    S = library.shift()
    r2 = comp_spec_ub(S, 20, region=(-1.5, 1.5, -1.5, 1.5), spacing=0.1)
    r2.plot(finite_section=S.finite_section_eigenvalues(20))
    r2.field.plot()
    p = pseudo_spec_ub(library.imaginary_cubic(), 60, 1e-1, region=(-2, 8, -4, 4), spacing=0.5)
    p.plot(eigenvalues=[1.1563, 4.1092])
    E = ess_spec(J, 30, 3, region=(-3, 3))
    E.plot()
    viz.plot_convergence([10, 20, 40], {"a": [1e-1, 1e-2, 1e-3]})
    viz.plot_parameter_sweep([0.1, 0.2], [np.array([0.0, 1.0]), np.array([0.5])])
    plt.close("all")


def test_discrete_plot_runs():
    import torch

    from spectralmethods.operators import DiagonalOperator

    A = DiagonalOperator(lambda i: torch.where(i == 0, -1.0, 1.0 / i.clamp(min=1)), real=True,
                         norm_bound=1.0)
    res = discrete_spec(A, 40, 4, max_k=5, multiplicities=True,
                        spectrum_kwargs=dict(region=(-1.5, 1.5), spacing=0.02),
                        ess_kwargs=dict(region=(-1.5, 1.5)))
    res.plot()
    plt.close("all")


def test_certified_bound_dominates_float():
    pytest.importorskip("mpmath")
    from spectralmethods.verify import certified_gamma_upper, certify_spectrum

    A = library.anharmonic_oscillator("V1")
    n, z = 60, -2.0 + 0j
    cert = certified_gamma_upper(A, n, z)
    flt = float(DistSpec(A, n)(np.array([z]))[0])
    assert cert >= flt * (1 - 1e-9)  # float sigma is only accurate to O(u ||B||)
    assert cert <= flt * (1 + 1e-6) + 1e-12
    res = comp_spec_ub(library.free_jacobi(), 20, region=(-0.2, 0.2), spacing=0.1)
    out = certify_spectrum(library.free_jacobi(), res, max_points=3)
    assert np.all(out >= res.errors[:3] - 1e-9)


def test_certify_uses_declared_entry_accuracy():
    pytest.importorskip("mpmath")
    from spectralmethods.operators import AssumptionWarning, DiagonalOperator
    from spectralmethods.verify import certify_spectrum

    J = library.free_jacobi()  # scalar diagonals: exact entries are derived
    res = comp_spec_ub(J, 20, region=(-0.2, 0.2), spacing=0.1)
    exact = certify_spectrum(J, res, max_points=2)
    J.declare(entry_error=1e-6)
    loose = certify_spectrum(J, res, max_points=2)
    assert np.all(loose > exact)
    # an explicit argument can only enlarge the declared accuracy
    assert np.allclose(certify_spectrum(J, res, max_points=2, entry_error=1e-9), loose)

    D = DiagonalOperator(lambda i: 1.0 / (i + 1), real=True)  # accuracy of entries unknown
    rd = comp_spec_ub(D, 20, region=(0.9, 1.1), spacing=0.05)
    with pytest.warns(AssumptionWarning, match="entry accuracy"):
        certify_spectrum(D, rd, max_points=1)
    certify_spectrum(D, rd, max_points=1, entry_error=1e-15)  # caller vouches: no warning
