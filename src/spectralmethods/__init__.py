"""spectralmethods: computing spectra of infinite-dimensional operators with error control.

Subpackages
-----------
operators
    Operators on l^2(N) given by matrix elements, dispersion and resolvent control.
sci
    Algorithms of Colbrook & Hansen (2022) realising sharp SCI-hierarchy classifications:
    spectra, pseudospectra, decision problems, spectral gaps, discrete spectra.
pde
    Polynomial differential operators on R^d in the Hermite basis.
library
    Ready-made example operators (Section 10 of the paper and standard models).
viz
    Built-in matplotlib visualisations; every result also has a ``.plot()`` method.
verify
    Optional interval-arithmetic certification of floating-point bounds.

Quick start
-----------
>>> import spectralmethods as sm
>>> A = sm.library.anharmonic_oscillator("V1")            # -d^2/dx^2 + x^2 - 4x^4 + x^6
>>> res = sm.sci.comp_spec_ub(A, 200, region=(-2.5, 0), spacing=1e-3)
>>> res.points, res.errors                                # doctest: +SKIP
"""

from . import grids, library, linalg, operators, pde, results, sci, viz
from .backend import (
    default_device,
    get_default_device,
    get_default_dtype,
    set_default_device,
    set_default_dtype,
)

__version__ = "0.1.0"

__all__ = [
    "operators",
    "sci",
    "pde",
    "library",
    "viz",
    "grids",
    "linalg",
    "results",
    "default_device",
    "get_default_device",
    "get_default_dtype",
    "set_default_device",
    "set_default_dtype",
    "__version__",
]
