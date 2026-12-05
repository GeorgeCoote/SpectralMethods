r"""Differential operators with polynomial coefficients on :math:`L^2(\mathbb{R}^d)` in the
Hermite basis (Section 7.1 and Section 10.1 of Colbrook & Hansen).

The Hermite functions

.. math:: \psi_m(x) = (2^m m!\sqrt\pi)^{-1/2}e^{-x^2/2}H_m(x)

form an orthonormal basis of :math:`L^2(\mathbb{R})` whose span is a core for any operator
:math:`T=\sum_k a_k(x)\partial^k` with polynomially bounded coefficients (Proposition 7.1). They
satisfy

.. math::
    x\psi_m = \sqrt{\tfrac m2}\psi_{m-1}+\sqrt{\tfrac{m+1}2}\psi_{m+1},\qquad
    \psi_m' = \sqrt{\tfrac m2}\psi_{m-1}-\sqrt{\tfrac{m+1}2}\psi_{m+1},

so multiplication by :math:`x` and differentiation are tridiagonal, and any polynomial
:math:`P(x_1,\dots,x_d,\partial_1,\dots,\partial_d)` is a *banded* infinite matrix whose entries
can be computed exactly (up to rounding). In :math:`d` dimensions we use tensor products
:math:`\psi_{m_1}\otimes\dots\otimes\psi_{m_d}` enumerated shell by shell in the max-norm
:math:`|m|=\max_i m_i` (the "half-spheres" :math:`S_n` of Section 7.1). This gives a dispersion
function :math:`f(n)=(s(n)+L+1)^d` with :math:`s(n)` the shell of the :math:`n`-th basis
function and :math:`L` the polynomial degree, and :math:`c_n=0` (Section 10.1:
:math:`f(n)-n\sim Cn^{(d-1)/d}`).

Building operators
------------------
>>> x, D = hermite_symbols(1)
>>> H = HermiteOperator(-D[0] ** 2 + x[0] ** 2)        # harmonic oscillator, Sp = {1, 3, 5, ...}
>>> T = HermiteOperator(-D[0] ** 2 + 1j * x[0] ** 3)   # imaginary cubic oscillator
>>> x, D = hermite_symbols(2)
>>> H1 = HermiteOperator(-(D[0] ** 2 + D[1] ** 2) + x[0] ** 2 * x[1] ** 2)

Expressions are *non-commutative* polynomials: ``x[0] * D[0]`` is :math:`u\mapsto xu'` while
``D[0] * x[0]`` is :math:`u\mapsto(xu)'`.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from functools import lru_cache
from numbers import Number

import numpy as np
import scipy.sparse as sp
import torch

from ..backend import resolve
from ..operators.base import Operator, Range, _as_range

__all__ = [
    "HermiteExpr",
    "hermite_symbols",
    "HermiteOperator",
    "laplacian",
    "schrodinger",
    "shell_enumeration",
    "hermite_functions",
]

Word = tuple[str, ...]  # one string over {"x", "d"} per dimension


class HermiteExpr:
    r"""Non-commutative polynomial in :math:`x_1,\dots,x_d,\partial_1,\dots,\partial_d`.

    Stored as a map from *words* (one string over ``{"x", "d"}`` per dimension, read left to
    right as operator composition) to complex coefficients. Variables in different dimensions
    commute, so a word is a tuple of per-dimension strings. Support ``+``, ``-``, ``*``
    (composition, or scalar multiplication), ``**`` (non-negative integer powers) and
    :meth:`adjoint`.
    """

    def __init__(self, terms: dict[Word, complex], dim: int) -> None:
        self.dim = int(dim)
        self.terms = {k: complex(v) for k, v in terms.items() if v != 0}

    # -- algebra -------------------------------------------------------------------------------

    def _coerce(self, other) -> HermiteExpr:
        if isinstance(other, HermiteExpr):
            if other.dim != self.dim:
                raise ValueError("cannot combine expressions of different dimension")
            return other
        if isinstance(other, Number):
            return HermiteExpr({("",) * self.dim: complex(other)}, self.dim)
        return NotImplemented

    def __add__(self, other):
        other = self._coerce(other)
        if other is NotImplemented:
            return other
        out = defaultdict(complex, self.terms)
        for k, v in other.terms.items():
            out[k] += v
        return HermiteExpr(dict(out), self.dim)

    __radd__ = __add__

    def __neg__(self):
        return HermiteExpr({k: -v for k, v in self.terms.items()}, self.dim)

    def __sub__(self, other):
        return self + (-self._coerce(other))

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if isinstance(other, Number):
            return HermiteExpr({k: v * other for k, v in self.terms.items()}, self.dim)
        other = self._coerce(other)
        if other is NotImplemented:
            return other
        out: dict[Word, complex] = defaultdict(complex)
        for (w1, c1), (w2, c2) in itertools.product(self.terms.items(), other.terms.items()):
            out[tuple(a + b for a, b in zip(w1, w2, strict=True))] += c1 * c2
        return HermiteExpr(dict(out), self.dim)

    def __rmul__(self, other):
        if isinstance(other, Number):
            return self * other
        return self._coerce(other) * self

    def __truediv__(self, other: Number):
        return self * (1.0 / other)

    def __pow__(self, k: int):
        if not isinstance(k, int) or k < 0:
            raise ValueError("only non-negative integer powers are supported")
        out = HermiteExpr({("",) * self.dim: 1.0}, self.dim)
        for _ in range(k):
            out = out * self
        return out

    def adjoint(self) -> HermiteExpr:
        r"""Formal adjoint: :math:`x^*=x`, :math:`\partial^*=-\partial`, words reversed."""
        out: dict[Word, complex] = defaultdict(complex)
        for w, c in self.terms.items():
            sign = (-1) ** sum(s.count("d") for s in w)
            out[tuple(s[::-1] for s in w)] += sign * c.conjugate()
        return HermiteExpr(dict(out), self.dim)

    @property
    def degree(self) -> int:
        """Maximum word length in any single dimension (the bandwidth per dimension)."""
        return max((len(s) for w in self.terms for s in w), default=0)

    def __repr__(self) -> str:
        def word(w: Word) -> str:
            parts = []
            for i, s in enumerate(w):
                parts += [("x" if ch == "x" else "D") + (f"{i}" if self.dim > 1 else "")
                          for ch in s]
            return "*".join(parts) or "1"

        body = " + ".join(f"({c:g})*{word(w)}" for w, c in self.terms.items())
        return f"HermiteExpr[{self.dim}d]({body or '0'})"


def hermite_symbols(dim: int = 1) -> tuple[tuple[HermiteExpr, ...], tuple[HermiteExpr, ...]]:
    r"""Return ``(x, D)``: tuples of the multiplication operators :math:`x_i` and derivatives
    :math:`\partial_i`, :math:`i=0,\dots,d-1`, as :class:`HermiteExpr` objects."""
    xs, ds = [], []
    for i in range(dim):
        w = [""] * dim
        w[i] = "x"
        xs.append(HermiteExpr({tuple(w): 1.0}, dim))
        w[i] = "d"
        ds.append(HermiteExpr({tuple(w): 1.0}, dim))
    return tuple(xs), tuple(ds)


def laplacian(dim: int) -> HermiteExpr:
    r"""The Laplacian :math:`\Delta=\sum_i\partial_i^2`."""
    _, D = hermite_symbols(dim)
    out = D[0] ** 2
    for i in range(1, dim):
        out = out + D[i] ** 2
    return out


def schrodinger(potential: HermiteExpr) -> HermiteExpr:
    r""":math:`-\Delta+V` for a polynomial potential :math:`V` given as a :class:`HermiteExpr`."""
    return -laplacian(potential.dim) + potential


# ---------------------------------------------------------------------------------------------
# Matrices
# ---------------------------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _letter(ch: str, N: int) -> sp.csr_array:
    """N x N truncation of x (ch='x') or d/dx (ch='d') in the Hermite basis."""
    m = np.arange(1, N, dtype=float)
    up = np.sqrt(m / 2.0)  # coefficient of psi_{m-1} in (x or d) psi_m  -> entry [m-1, m]
    low = np.sqrt(m / 2.0)  # coefficient of psi_{m} in (x or d) psi_{m-1} at row m -> [m, m-1]
    sign = 1.0 if ch == "x" else -1.0
    return sp.diags([sign * low, up], [-1, 1], shape=(N, N), format="csr")


def _word_matrix(word: str, N: int) -> sp.csr_array:
    """Exact N x N block of the 1-D word operator (computed in a padded basis)."""
    L = len(word)
    if L == 0:
        return sp.identity(N, format="csr")
    big = N + L
    out = sp.identity(big, format="csr")
    for ch in word:
        out = out @ _letter(ch, big)
    return sp.csr_array(out[:N, :N])


def shell_enumeration(dim: int, max_shell: int) -> np.ndarray:
    r"""Multi-indices with :math:`|m|_\infty\le` ``max_shell`` ordered shell by shell.

    Returns an integer array of shape ``((max_shell+1)**dim, dim)``; row :math:`k` is the
    multi-index of the :math:`k`-th basis function (0-based).
    """
    if dim == 1:
        return np.arange(max_shell + 1)[:, None]
    grids = np.stack(
        np.meshgrid(*[np.arange(max_shell + 1)] * dim, indexing="ij"), axis=-1
    ).reshape(-1, dim)
    shell = grids.max(axis=1)
    order = np.lexsort(tuple(grids[:, i] for i in reversed(range(dim))) + (shell,))
    return grids[order]


def _shell_of(index: int, dim: int) -> int:
    """Shell (max-norm) of the basis function with 0-based ``index``."""
    s = int(round((index + 1) ** (1.0 / dim))) - 1
    while (s + 1) ** dim <= index:
        s += 1
    while s > 0 and s**dim > index:
        s -= 1
    return s


class HermiteOperator(Operator):
    r"""A polynomial differential operator, represented in the Hermite basis.

    Parameters
    ----------
    expr
        The operator as a :class:`HermiteExpr`.
    hermitian
        Whether the operator is (essentially) self-adjoint. ``None`` checks symmetry of the
        matrix numerically. (Symmetry of the matrix is necessary; for polynomial operators
        that are bounded below or of Schrödinger type it is also sufficient, cf. the
        Faris-Lavine theorem used in Section 10.1.1.) Only an explicit ``True`` implies the
        identity resolvent control; a symmetry detected with ``None`` does not, since e.g.
        :math:`-d^2/dx^2-x^4` has a symmetric matrix but is not essentially self-adjoint.
    **kwargs
        Forwarded to :class:`~spectralmethods.operators.Operator` (e.g. ``resolvent_control``
        for non-normal operators, ``name``, or facts such as ``bounded_below=True``).

    Notes
    -----
    Matrix elements are computed exactly in exact arithmetic (in floating point they are
    products of square roots), so :math:`c_n=0`. Entries grow polynomially in the index (like
    :math:`m^{L/2}`), which is the "intrinsic problem of dealing with such matrices" mentioned
    in Section 10.1.1: for high degree and large truncations double precision may be
    insufficient.
    """

    def __init__(self, expr: HermiteExpr, *, hermitian: bool | None = None, **kwargs) -> None:
        self.expr = expr
        self.dim = expr.dim
        self.L = max(expr.degree, 0)
        self._box_side = 0
        self._box_matrix: sp.csr_array | None = None
        self._perm: np.ndarray | None = None
        super().__init__(dispersion=self._f, hermitian=False, **kwargs)
        if hermitian is None:
            N = (2 * self.L + 4) ** self.dim if self.dim > 1 else 4 * self.L + 8
            M = self._exact_block(N, N).toarray()
            # symmetry is necessary, not sufficient: detected, not declared
            self._detect_symmetric(np.allclose(M, M.conj().T, rtol=1e-12, atol=1e-12))
        elif hermitian:
            self.declare(self_adjoint=True)

    def _f(self, n: int) -> int:
        if self.dim == 1:
            return n + self.L
        s = _shell_of(n - 1, self.dim) if n > 0 else 0
        return (s + self.L + 1) ** self.dim

    def _ensure_box(self, needed_index: int) -> None:
        """Make sure the cached shell-ordered matrix covers indices < needed_index exactly."""
        s = _shell_of(max(needed_index - 1, 0), self.dim)
        side = s + 1  # box {0..s}^d contains the first (s+1)^d basis functions
        if side <= self._box_side:
            return
        side = max(side, int(self._box_side * 1.5))
        d = self.dim
        total = None
        for w, c in self.expr.terms.items():
            mats = [_word_matrix(word, side) for word in w]
            K = mats[0]
            for Mi in mats[1:]:
                K = sp.kron(K, Mi, format="csr")
            total = c * K if total is None else total + c * K
        if total is None:
            total = sp.csr_array((side**d, side**d), dtype=complex)
        if d > 1:
            idx = shell_enumeration(d, side - 1)
            lex = np.ravel_multi_index(tuple(idx.T), (side,) * d)
            total = sp.csr_array(total)[lex][:, lex]
        self._box_matrix = sp.csr_array(total, dtype=np.complex128)
        self._box_side = side

    def _exact_block(self, rows: Range, cols: Range) -> sp.csr_array:
        r0, r1 = _as_range(rows)
        c0, c1 = _as_range(cols)
        self._ensure_box(max(r1, c1))
        return sp.csr_array(self._box_matrix[r0:r1][:, c0:c1])

    def entries(self, i, j):
        i, j = torch.broadcast_tensors(torch.as_tensor(i), torch.as_tensor(j))
        if i.numel() == 0:
            return torch.zeros(i.shape, dtype=torch.complex128)
        self._ensure_box(int(max(i.max(), j.max())) + 1)
        vals = self._box_matrix[i.reshape(-1).cpu().numpy(), j.reshape(-1).cpu().numpy()]
        return torch.as_tensor(np.asarray(vals).reshape(tuple(i.shape)))

    def sparse_block(self, rows: Range, cols: Range) -> sp.csr_array:
        return self._exact_block(rows, cols)

    def block(self, rows: Range, cols: Range, *, device=None, dtype=None) -> torch.Tensor:
        device, dtype = resolve(device, dtype)
        return torch.as_tensor(self._exact_block(rows, cols).toarray()).to(
            device=device, dtype=dtype
        )

    @property
    def H(self) -> Operator:
        if self.hermitian:
            return self
        B = HermiteOperator(
            self.expr.adjoint(), hermitian=False, resolvent_control=self._resolvent_control
        )
        B._declared = self._declared  # A* has the same facts as A
        return B

    def __repr__(self) -> str:
        return f"<HermiteOperator {self.name or self.expr!r}>"


def hermite_functions(m_max: int, x) -> np.ndarray:
    r"""Values :math:`\psi_m(x)` for :math:`m=0,\dots,m_{\max}` (shape ``(m_max+1, len(x))``),
    computed with the stable three-term recurrence. Useful to plot eigenfunctions from
    coefficient vectors (e.g. from :func:`~spectralmethods.sci.approx_eigenvector`)."""
    x = np.asarray(x, dtype=float)
    out = np.empty((m_max + 1,) + x.shape)
    out[0] = np.pi**-0.25 * np.exp(-(x**2) / 2)
    if m_max >= 1:
        out[1] = math.sqrt(2.0) * x * out[0]
    for m in range(2, m_max + 1):
        out[m] = math.sqrt(2.0 / m) * x * out[m - 1] - math.sqrt((m - 1) / m) * out[m - 2]
    return out
