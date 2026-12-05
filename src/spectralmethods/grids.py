r"""Lattices of sample points in the complex plane.

The algorithms of Colbrook & Hansen search over the grid (eq. (6.2))

.. math:: \texttt{Grid}(n) = \tfrac1n(\mathbb{Z}+i\mathbb{Z}) \cap B_n(0),

whose size grows like :math:`\pi n^4`. In practice the algorithms are *local* and one restricts
to a region of interest and decouples the spacing from the truncation size (as is done in
Section 10 of the paper). :class:`Lattice` supports all three cases: the paper's grid, a
rectangular box and an interval of the real line (for self-adjoint operators).

Points are indexed by integer coordinates :math:`(p, q)` with :math:`z = h(p + iq)`, which makes
neighbourhood searches (balls :math:`B_r(z)\cap\texttt{Grid}`) cheap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Lattice"]


@dataclass(frozen=True)
class Lattice:
    """A finite piece of the lattice :math:`h(\\mathbb{Z}+i\\mathbb{Z})`.

    Attributes
    ----------
    spacing
        Lattice spacing ``h``.
    p_range, q_range
        Inclusive integer ranges ``(lo, hi)`` of real and imaginary coordinates.
    radius
        If not ``None``, only points with ``|z| <= radius`` belong to the lattice.
    """

    spacing: float
    p_range: tuple[int, int]
    q_range: tuple[int, int]
    radius: float | None = None
    _mask: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        P, Q = self.coords()
        mask = np.ones(P.shape, dtype=bool)
        if self.radius is not None:
            mask &= (P * self.spacing) ** 2 + (Q * self.spacing) ** 2 <= self.radius**2 * (
                1 + 1e-12
            )
        object.__setattr__(self, "_mask", mask)

    # -- constructors --------------------------------------------------------------------------

    @classmethod
    def paper(cls, n: int, *, real: bool = False) -> Lattice:
        r"""``Grid(n)`` of eq. (6.2): spacing :math:`1/n`, points in the closed disc of radius
        :math:`n`. With ``real=True``, the intersection with the real line."""
        R = n * n
        return cls(1.0 / n, (-R, R), (0, 0) if real else (-R, R), radius=float(n))

    @classmethod
    def box(
        cls, xlim: tuple[float, float], ylim: tuple[float, float], spacing: float
    ) -> Lattice:
        """All lattice points of spacing ``spacing`` in ``[xlim] x [ylim]``."""
        h = float(spacing)
        p = (math.ceil(xlim[0] / h - 1e-9), math.floor(xlim[1] / h + 1e-9))
        q = (math.ceil(ylim[0] / h - 1e-9), math.floor(ylim[1] / h + 1e-9))
        if p[1] < p[0] or q[1] < q[0]:
            raise ValueError("empty lattice: region smaller than the spacing")
        return cls(h, p, q)

    @classmethod
    def interval(cls, xlim: tuple[float, float], spacing: float) -> Lattice:
        """Lattice points of spacing ``spacing`` in the real interval ``xlim``."""
        return cls.box(xlim, (0.0, 0.0), spacing)

    @classmethod
    def from_region(
        cls, region, spacing: float, *, real: bool = False
    ) -> Lattice:
        """Build from ``region = (xmin, xmax)`` (real line) or ``(xmin, xmax, ymin, ymax)``."""
        region = tuple(float(r) for r in region)
        if len(region) == 2 or real:
            return cls.interval(region[:2], spacing)
        if len(region) != 4:
            raise ValueError("region must be (xmin, xmax) or (xmin, xmax, ymin, ymax)")
        return cls.box(region[:2], region[2:], spacing)

    # -- geometry ------------------------------------------------------------------------------

    @property
    def is_real(self) -> bool:
        """``True`` if the lattice lies on the real axis."""
        return self.q_range == (0, 0)

    @property
    def shape(self) -> tuple[int, int]:
        """``(number of q values, number of p values)``: the shape of field arrays."""
        return (self.q_range[1] - self.q_range[0] + 1, self.p_range[1] - self.p_range[0] + 1)

    @property
    def x(self) -> np.ndarray:
        """Real parts of the lattice columns."""
        return np.arange(self.p_range[0], self.p_range[1] + 1) * self.spacing

    @property
    def y(self) -> np.ndarray:
        """Imaginary parts of the lattice rows."""
        return np.arange(self.q_range[0], self.q_range[1] + 1) * self.spacing

    def coords(self) -> tuple[np.ndarray, np.ndarray]:
        """Integer coordinate arrays ``(P, Q)`` of shape :attr:`shape`."""
        p = np.arange(self.p_range[0], self.p_range[1] + 1)
        q = np.arange(self.q_range[0], self.q_range[1] + 1)
        P, Q = np.meshgrid(p, q)
        return P, Q

    @property
    def mask(self) -> np.ndarray:
        """Boolean array (shape :attr:`shape`) of points that belong to the lattice."""
        return self._mask

    def points(self) -> np.ndarray:
        """Complex array (shape :attr:`shape`) of all points in the bounding box."""
        P, Q = self.coords()
        return self.spacing * (P + 1j * Q)

    def __len__(self) -> int:
        return int(self._mask.sum())

    def ball_window(self, iq: int, ip: int, r: float) -> tuple[slice, slice, np.ndarray]:
        r"""Index window and mask of lattice points in the closed ball :math:`B_r(z)`.

        ``(iq, ip)`` are array indices of the centre. Returns ``(rows, cols, mask)`` such that
        ``field[rows, cols][mask]`` are the values at lattice points within distance ``r``.
        """
        h = self.spacing
        R = int(math.floor(r / h + 1e-9))
        nq, np_ = self.shape
        q0, q1 = max(0, iq - R), min(nq, iq + R + 1)
        p0, p1 = max(0, ip - R), min(np_, ip + R + 1)
        dq = (np.arange(q0, q1) - iq)[:, None]
        dp = (np.arange(p0, p1) - ip)[None, :]
        within = (dq * dq + dp * dp) * h * h <= r * r * (1 + 1e-12)
        within &= self._mask[q0:q1, p0:p1]
        return slice(q0, q1), slice(p0, p1), within
