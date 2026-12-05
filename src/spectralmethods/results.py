"""Result containers returned by the algorithms.

Every container is a plain :func:`dataclasses.dataclass` holding numpy arrays (so results are
easy to save, inspect and pass to other libraries) plus a ``.plot()`` method that delegates to
:mod:`spectralmethods.viz`.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any

import numpy as np

from .grids import Lattice

__all__ = [
    "GridField",
    "SpectrumResult",
    "PseudospectrumResult",
    "DecisionResult",
    "EssentialSpectrumResult",
    "DiscreteSpectrumResult",
    "EigenvectorResult",
]


@dataclass
class GridField:
    """Values of a real function sampled on a :class:`~spectralmethods.grids.Lattice`.

    ``values`` has shape ``lattice.shape``; entries that were not evaluated are ``nan``.
    """

    lattice: Lattice
    values: np.ndarray

    @property
    def x(self) -> np.ndarray:
        return self.lattice.x

    @property
    def y(self) -> np.ndarray:
        return self.lattice.y

    def plot(self, ax=None, **kwargs):
        """Contour plot (2-D lattices) or line plot (real lattices); see
        :func:`spectralmethods.viz.plot_field`."""
        from .viz import plot_field

        return plot_field(self, ax=ax, **kwargs)


@dataclass
class SpectrumResult:
    r"""Output of ``CompSpecUB``: a finite set :math:`\Gamma_n(A)` with error bounds.

    Attributes
    ----------
    points
        Complex array of the points of :math:`\Gamma_n(A)`.
    errors
        Array of bounds :math:`E(n,z)\ge\operatorname{dist}(z,\operatorname{Sp}(A))`, one per
        point (valid provided the operator's dispersion bound and resolvent control are).
    n
        Truncation parameter.
    field
        Values of ``DistSpec`` (:math:`\tilde\gamma_n`) on the search lattice.
    info
        Extra diagnostics (method, timings, number of evaluations, ...).
    """

    points: np.ndarray
    errors: np.ndarray
    n: int
    field: GridField | None = None
    info: dict[str, Any] = dc_field(default_factory=dict)

    @property
    def error_bound(self) -> float:
        r""":math:`E_n(A)=\max_{z\in\Gamma_n(A)}E(n,z)` (``nan`` if the output is empty)."""
        return float(np.max(self.errors)) if self.errors.size else float("nan")

    def __len__(self) -> int:
        return int(self.points.size)

    def sorted(self) -> SpectrumResult:
        """Copy with points sorted by real part, then imaginary part."""
        order = np.lexsort((self.points.imag, self.points.real))
        return SpectrumResult(self.points[order], self.errors[order], self.n, self.field, self.info)

    def plot(self, ax=None, **kwargs):
        """Plot points with error discs; see :func:`spectralmethods.viz.plot_spectrum`."""
        from .viz import plot_spectrum

        return plot_spectrum(self, ax=ax, **kwargs)


@dataclass
class PseudospectrumResult:
    r"""Output of ``PseudoSpecUB``: lattice points guaranteed to lie in
    :math:`\operatorname{Sp}_\epsilon(A)`.

    ``field`` stores the computed upper bound :math:`\tilde\gamma_n(z,A)+c_n` of
    :math:`\|R(z,A)\|^{-1}`, so pseudospectra for *any* other :math:`\epsilon` can be read off
    with :meth:`level_set` without recomputation.
    """

    points: np.ndarray
    eps: float
    n: int
    field: GridField
    info: dict[str, Any] = dc_field(default_factory=dict)

    def level_set(self, eps: float) -> np.ndarray:
        r"""Lattice points with :math:`\tilde\gamma_n+c_n<\epsilon` for another ``eps``."""
        pts = self.field.lattice.points()
        mask = self.field.lattice.mask & (self.field.values < eps)
        return pts[mask]

    def __len__(self) -> int:
        return int(self.points.size)

    def plot(self, ax=None, **kwargs):
        """Contour plot of the resolvent-norm bound; see
        :func:`spectralmethods.viz.plot_pseudospectrum`."""
        from .viz import plot_pseudospectrum

        return plot_pseudospectrum(self, ax=ax, **kwargs)


@dataclass
class DecisionResult:
    """Output of a decision problem (``TestSpec``, ``SpecGap``, ...).

    ``answer`` is the value of the tower at the given indices (``bool`` for yes/no problems,
    ``int`` for the classification problem). ``info`` contains the intermediate quantities
    used, which is often more informative than the answer itself.
    """

    answer: bool | int
    info: dict[str, Any] = dc_field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.answer)


@dataclass
class EssentialSpectrumResult:
    r"""Output of the essential-spectrum tower :math:`\tilde\Gamma_{n_2,n_1}(A)`: a union of
    closed squares (intervals for real searches) with the given centres and half-width."""

    centres: np.ndarray
    half_width: float
    n1: int
    n2: int
    real: bool = False
    info: dict[str, Any] = dc_field(default_factory=dict)

    def distance(self, z) -> np.ndarray:
        """Euclidean distance from points ``z`` to the union of squares (inf if empty)."""
        z = np.atleast_1d(np.asarray(z, dtype=complex))
        if self.centres.size == 0:
            return np.full(z.shape, np.inf)
        dx = np.abs(z.real[:, None] - self.centres.real[None, :]) - self.half_width
        dy = np.abs(z.imag[:, None] - self.centres.imag[None, :]) - (
            0.0 if self.real else self.half_width
        )
        d = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
        return d.min(axis=1)

    def plot(self, ax=None, **kwargs):
        from .viz import plot_essential_spectrum

        return plot_essential_spectrum(self, ax=ax, **kwargs)


@dataclass
class DiscreteSpectrumResult:
    r"""Output of ``DiscreteSpec``: approximations of isolated eigenvalues of finite
    multiplicity, with error bounds and (optionally) multiplicities."""

    points: np.ndarray
    errors: np.ndarray
    n1: int
    n2: int
    multiplicities: np.ndarray | None = None
    essential: EssentialSpectrumResult | None = None
    info: dict[str, Any] = dc_field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.points.size)

    def plot(self, ax=None, **kwargs):
        from .viz import plot_discrete_spectrum

        return plot_discrete_spectrum(self, ax=ax, **kwargs)


@dataclass
class EigenvectorResult:
    r"""Output of ``ApproxEigenvector``: a finitely supported vector :math:`x` with
    :math:`\|(A-zI)x\|\le\|x\|(E+c_n+\delta)` and :math:`|\,\|x\|-1|<\delta`."""

    vector: np.ndarray
    z: complex
    residual: float
    bound: float
    info: dict[str, Any] = dc_field(default_factory=dict)
