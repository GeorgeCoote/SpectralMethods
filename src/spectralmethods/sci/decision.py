r"""Does a compact set meet the spectrum / pseudospectrum? ``TestSpec`` and ``TestPseudoSpec``.

Algorithm 3 of the paper; these realise the sharp :math:`\Pi_2^A` classifications of
Theorem 3.10. Given a compact set :math:`K\subset\mathbb{C}`, approximated by finite sets
:math:`K_{n_2}\subset\mathbb{Q}+i\mathbb{Q}` with :math:`d_H(K_{n_2},K)\le2^{-(n_2+1)}`, define

.. math::
    \Gamma_{n_2,n_1}(A) = \text{"}\exists z\in K_{n_2}:\ \gamma_{n_1}(z,A) < 2^{-n_2}\text{?"}

with :math:`\gamma_{n_1}(z,A)=\tilde\gamma_{n_1}(z,A)+c_{n_1}` the computable upper bound on
:math:`\|R(z,A)\|^{-1}` (``DistSpec``). Then
:math:`\lim_{n_2}\lim_{n_1}\Gamma_{n_2,n_1}(A)` answers "is :math:`\operatorname{Sp}(A)\cap K`
non-empty?". For the pseudospectrum the threshold is :math:`2^{-n_2}+\epsilon`.

**Two limits are needed**, and Theorem 3.10 shows this cannot be improved even for diagonal
operators: no algorithm can answer these questions with a single limit. A "yes" for fixed
:math:`n_2` is however informative: it certifies that :math:`K` comes within distance
:math:`g^{-1}(2^{-n_2})` of the spectrum.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ..backend import to_numpy
from ..operators.base import Operator
from ..results import DecisionResult
from ._requirements import check_requirements
from .distspec import DistSpec

__all__ = [
    "Box",
    "Disc",
    "PointSet",
    "discretise_compact_set",
    "spectrum_intersects",
    "pseudospectrum_intersects",
]


@dataclass(frozen=True)
class Box:
    """Closed rectangle ``[xmin, xmax] x [ymin, ymax]`` (use ``ymin = ymax`` for intervals)."""

    xmin: float
    xmax: float
    ymin: float = 0.0
    ymax: float = 0.0


@dataclass(frozen=True)
class Disc:
    """Closed disc with given centre and radius."""

    centre: complex
    radius: float


@dataclass(frozen=True)
class PointSet:
    """A finite set of points (used as is for every ``n2``)."""

    points: tuple[complex, ...]


def _axis(lo: float, hi: float, h: float) -> np.ndarray:
    k = max(1, math.ceil((hi - lo) / h))
    return np.linspace(lo, hi, k + 1) if hi > lo else np.array([lo])


def discretise_compact_set(K, n2: int) -> np.ndarray:
    r"""Finite set :math:`K_{n_2}\subset K` with :math:`d_H(K_{n_2},K)\le2^{-(n_2+1)}`.

    ``K`` may be a :class:`Box`, a :class:`Disc`, a :class:`PointSet`, an array of points (taken
    as :math:`K` itself) or a callable ``n2 -> points`` supplying :math:`K_{n_2}` directly.
    """
    if callable(K):
        return np.asarray(K(n2), dtype=complex).ravel()
    if isinstance(K, PointSet):
        return np.asarray(K.points, dtype=complex)
    if not isinstance(K, Box | Disc):
        return np.asarray(K, dtype=complex).ravel()
    tol = 2.0 ** (-(n2 + 1))
    h = tol * math.sqrt(2) * 0.999  # every point of a cell is within h/sqrt(2) of a corner
    if isinstance(K, Box):
        xs, ys = _axis(K.xmin, K.xmax, h), _axis(K.ymin, K.ymax, h)
        X, Y = np.meshgrid(xs, ys)
        return (X + 1j * Y).ravel()
    c, r = complex(K.centre), float(K.radius)
    xs = _axis(c.real - r, c.real + r, h)
    X, Y = np.meshgrid(xs, _axis(c.imag - r, c.imag + r, h))
    Z = (X + 1j * Y).ravel()
    inner = Z[np.abs(Z - c) <= r]
    m = max(8, math.ceil(2 * math.pi * r / tol))
    boundary = c + r * np.exp(2j * math.pi * np.arange(m) / m)
    return np.concatenate([inner, boundary])


def _gamma(A: Operator, n1: int, pts: np.ndarray, **ds_kwargs) -> np.ndarray:
    ds = DistSpec(A, n1, **ds_kwargs)
    return to_numpy(ds(torch.as_tensor(pts))) + ds.c


def spectrum_intersects(A: Operator, K, n1: int, n2: int, **ds_kwargs) -> DecisionResult:
    r"""``TestSpec(n1, n2, K_{n2}, gamma_{n1})``: does :math:`K` intersect
    :math:`\operatorname{Sp}(A)`? (height-2 tower, :math:`\Pi_2^A`).

    Parameters
    ----------
    A
        Operator with known dispersion.
    K
        Compact set (see :func:`discretise_compact_set`).
    n1, n2
        Tower indices: ``n1`` is the truncation size, ``n2`` sets the threshold
        :math:`2^{-n_2}` and the resolution of :math:`K_{n_2}`.
    **ds_kwargs
        Options for :class:`~spectralmethods.sci.DistSpec` (``method``, ``device``, ...).

    Returns
    -------
    DecisionResult
        ``answer`` is ``True`` for "yes"; ``info["witness"]`` is a point of :math:`K_{n_2}`
        with the smallest bound and ``info["min_gamma"]`` that bound.
    """
    assumptions = check_requirements(A, "spectrum_intersects")
    pts = discretise_compact_set(K, n2)
    vals = _gamma(A, n1, pts, **ds_kwargs)
    k = int(np.argmin(vals))
    thresh = 2.0**-n2
    return DecisionResult(
        bool(vals[k] < thresh),
        {"witness": complex(pts[k]), "min_gamma": float(vals[k]), "threshold": thresh,
         "num_points": int(pts.size), "assumptions": assumptions},
    )


def pseudospectrum_intersects(
    A: Operator, K, n1: int, n2: int, eps: float, **ds_kwargs
) -> DecisionResult:
    r"""``TestPseudoSpec(n1, n2, K_{n2}, gamma_{n1}, eps)``: does :math:`K` intersect
    :math:`\operatorname{Sp}_\epsilon(A)`? (height-2 tower, :math:`\Pi_2^A`).

    Same as :func:`spectrum_intersects` with threshold :math:`2^{-n_2}+\epsilon`.
    """
    assumptions = check_requirements(A, "pseudospectrum_intersects")
    pts = discretise_compact_set(K, n2)
    vals = _gamma(A, n1, pts, **ds_kwargs)
    k = int(np.argmin(vals))
    thresh = 2.0**-n2 + eps
    return DecisionResult(
        bool(vals[k] < thresh),
        {"witness": complex(pts[k]), "min_gamma": float(vals[k]), "threshold": thresh,
         "num_points": int(pts.size), "assumptions": assumptions},
    )
