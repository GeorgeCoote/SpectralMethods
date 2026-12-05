"""Regression tests against values reported in Section 10 of Colbrook & Hansen (slow).

Run with ``pytest -m slow``.
"""

import numpy as np
import pytest
import torch

from spectralmethods import library
from spectralmethods.sci import DistSpec, comp_spec_ub, refine_spectrum

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("name", ["V1", "V2"])
def test_table2_anharmonic(name):
    level, exact = library.ANHARMONIC_GROUND_STATES[name]
    A = library.anharmonic_oscillator(name)
    coarse = comp_spec_ub(A, 500, region=(exact - 0.05, exact + 0.05), spacing=0.01)
    fine = refine_spectrum(A, 500, coarse, levels=4)
    k = np.argmin(np.abs(fine.points - exact))
    assert abs(fine.points[k] - exact) <= fine.errors[k]
    assert fine.errors[k] < 1e-6  # paper: 2e-8 with a finer search


def test_imaginary_cubic_eigenvalues_are_resolvent_minima():
    A = library.imaginary_cubic()
    ds = DistSpec(A, 1000, method="sparse")
    eigs = torch.tensor([1.1562671, 4.1092288, 7.5622739], dtype=torch.complex128)
    away = eigs + 0.5j
    assert torch.all(ds(eigs) < 1e-4)
    assert torch.all(ds(away) > 1e-2)


def test_harmonic_2d_dist_spec_vanishes_at_eigenvalues():
    H = library.harmonic_oscillator(2)
    ds = DistSpec(H, 400)
    vals = ds(torch.tensor([2.0, 4.0, 6.0, 3.0], dtype=torch.complex128)).numpy()
    assert np.all(vals[:3] < 1e-10) and np.isclose(vals[3], 1.0)
