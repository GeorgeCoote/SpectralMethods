r"""Structured operators: banded and diagonal matrices on :math:`\ell^2(\mathbb{N})`,
finite matrices, and banded operators on :math:`\ell^2(\mathbb{Z})`.

Banded operators are the most common source of operators with *known* bounded dispersion: if
:math:`A_{ij}=0` whenever :math:`|i-j|>b` then eq. (3.9) holds with :math:`f(n)=n+b` and
:math:`c_n=0`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from numbers import Number

import numpy as np
import scipy.sparse as sp
import torch

from ..backend import float64_evaluation, resolve, to_numpy
from .base import Operator, Range, _as_range
from .facts import DERIVED, Facts, merge

__all__ = [
    "BandedOperator",
    "DiagonalOperator",
    "MatrixOperator",
    "BiInfiniteBandedOperator",
    "z_to_n",
    "n_to_z",
]

Diagonal = Callable[[torch.Tensor], torch.Tensor] | Number | np.ndarray | torch.Tensor


def _diagonal_facts(diagonals: Mapping[int, Diagonal]) -> Facts:
    r"""Facts that follow from diagonals given as numbers or finite arrays.

    :math:`\|A\|\le\sum_k\sup|d_k|` (each diagonal is a bounded multiplication operator
    composed with a shift of norm at most 1), and the entries are exactly the given numbers.
    With scalar diagonals the matrix is Hermitian iff :math:`d_{-k}=\overline{d_k}`. Nothing
    is derived when some diagonal is a callable.
    """
    nb = 0.0
    for d in diagonals.values():
        if isinstance(d, Number):
            nb += abs(complex(d))
        elif isinstance(d, np.ndarray | torch.Tensor):
            a = np.abs(np.asarray(to_numpy(d) if isinstance(d, torch.Tensor) else d))
            nb += float(a.max()) if a.size else 0.0
        else:
            return Facts()
    symmetric = all(isinstance(d, Number) for d in diagonals.values()) and all(
        complex(diagonals.get(-k, 0)) == complex(d).conjugate() for k, d in diagonals.items()
    )
    return Facts.make(DERIVED, norm_bound=nb, entry_error=0.0, symmetric=symmetric)


def _eval_diag(d: Diagonal, idx: torch.Tensor) -> torch.Tensor:
    """Evaluate a diagonal specification at integer positions ``idx``."""
    if callable(d):
        with float64_evaluation():  # so that e.g. 1.0 / (i + 1) is not computed in float32
            return torch.as_tensor(d(idx), device=idx.device)
    if isinstance(d, Number):
        # explicit dtype: torch.full would use the default dtype (float32), rounding the value
        dtype = torch.complex128 if isinstance(d, complex) else torch.float64
        return torch.full(idx.shape, d, dtype=dtype, device=idx.device)
    arr = torch.as_tensor(np.asarray(d) if not isinstance(d, torch.Tensor) else d)
    if idx.numel() and int(idx.max()) >= arr.shape[0]:
        raise IndexError("finite diagonal array is too short for the requested truncation")
    return arr.to(idx.device)[idx]


class BandedOperator(Operator):
    r"""Banded infinite matrix specified diagonal by diagonal.

    Parameters
    ----------
    diagonals
        Mapping ``offset -> diagonal``. Offset ``k`` stores :math:`A_{i,i+k}` (``k > 0`` is a
        superdiagonal, ``k < 0`` a subdiagonal). Each diagonal is either a scalar, or a
        vectorised callable ``d(i)`` of the *row* index ``i`` (0-based, integer tensor).
        Callables are evaluated with ``float64`` as torch's default dtype (see
        :func:`~spectralmethods.backend.float64_evaluation`).
    hermitian
        Declare the operator self-adjoint.
    **kwargs
        Forwarded to :class:`~spectralmethods.operators.Operator` (e.g. ``resolvent_control``,
        or facts such as ``normal=True``).

    Notes
    -----
    The dispersion function is :math:`f(n)=n+b` with :math:`b=\max\{|k|\}` the bandwidth, and
    :math:`c_n=0`. If every diagonal is a number or a finite array, the norm bound
    :math:`\sum_k\sup|d_k|` and exact entries are derived; with scalar diagonals symmetry is
    derived too (hence self-adjointness, the operator being bounded).

    Examples
    --------
    The free Jacobi operator (discrete Laplacian on the half-line), spectrum :math:`[-2,2]`:

    >>> J = BandedOperator({-1: 1.0, 1: 1.0}, hermitian=True)
    >>> J.f(10)
    11
    """

    def __init__(
        self,
        diagonals: Mapping[int, Diagonal],
        *,
        hermitian: bool = False,
        **kwargs,
    ) -> None:
        if not diagonals:
            raise ValueError("at least one diagonal is required")
        self.diagonals = {int(k): v for k, v in diagonals.items()}
        self.bandwidth = max(abs(k) for k in self.diagonals)
        b = self.bandwidth
        super().__init__(dispersion=lambda n: n + b, hermitian=hermitian, **kwargs)

    def _structural_facts(self) -> Facts:
        return _diagonal_facts(self.diagonals)

    def entries(self, i, j):
        i, j = torch.broadcast_tensors(torch.as_tensor(i), torch.as_tensor(j))
        out = torch.zeros(i.shape, dtype=torch.complex128, device=i.device)
        for k, d in self.diagonals.items():
            mask = (j - i) == k
            if mask.any():
                out[mask] = _eval_diag(d, i[mask]).to(out.dtype)
        return out

    def block(self, rows: Range, cols: Range, *, device=None, dtype=None) -> torch.Tensor:
        device, dtype = resolve(device, dtype)
        r0, r1 = _as_range(rows)
        c0, c1 = _as_range(cols)
        out = torch.zeros(r1 - r0, c1 - c0, device=device, dtype=dtype)
        for k, d in self.diagonals.items():
            lo = max(r0, c0 - k)
            hi = min(r1, c1 - k)
            if hi <= lo:
                continue
            i = torch.arange(lo, hi, device=device)
            out[i - r0, i + k - c0] = _eval_diag(d, i).to(device=device, dtype=dtype)
        return out

    def sparse_block(self, rows: Range, cols: Range) -> sp.csr_array:
        r0, r1 = _as_range(rows)
        c0, c1 = _as_range(cols)
        data, ii, jj = [], [], []
        for k, d in self.diagonals.items():
            lo, hi = max(r0, c0 - k), min(r1, c1 - k)
            if hi <= lo:
                continue
            i = np.arange(lo, hi)
            data.append(to_numpy(_eval_diag(d, torch.as_tensor(i))).astype(np.complex128))
            ii.append(i - r0)
            jj.append(i + k - c0)
        if not data:
            return sp.csr_array((r1 - r0, c1 - c0), dtype=np.complex128)
        return sp.csr_array(
            (np.concatenate(data), (np.concatenate(ii), np.concatenate(jj))),
            shape=(r1 - r0, c1 - c0),
        )


class DiagonalOperator(BandedOperator):
    r"""Diagonal operator :math:`A=\operatorname{diag}(d_0,d_1,\dots)`.

    ``diagonal`` is a scalar, an array (for finitely many prescribed values; requesting larger
    truncations raises) or a vectorised callable of the index. The operator is declared
    self-adjoint if ``real=True``. A diagonal operator is always normal, so ``normal`` is
    derived and the resolvent control is :class:`~spectralmethods.operators.IdentityControl`.

    Examples
    --------
    >>> D = DiagonalOperator(lambda i: 1.0 / (i + 1), real=True)  # compact, Sp = {0, 1, 1/2, ...}
    """

    def __init__(self, diagonal: Diagonal, *, real: bool = False, **kwargs) -> None:
        super().__init__({0: diagonal}, hermitian=real, **kwargs)

    def _structural_facts(self) -> Facts:
        return merge(super()._structural_facts(), Facts.make(DERIVED, normal=True))


class MatrixOperator(BandedOperator):
    r"""A finite :math:`N\times N` matrix :math:`M`, viewed as the operator :math:`M\oplus 0` on
    :math:`\ell^2(\mathbb{N})`.

    Useful for testing and for finite-dimensional problems. Note that the zero block contributes
    :math:`0` to the spectrum of the infinite operator unless ``pad`` is set to a different
    value (the operator is then :math:`M \oplus \mathrm{pad}\cdot I`).

    The norm bound :math:`\max(\|M\|_F,|\mathrm{pad}|)` and exact entries are derived. If
    :math:`M` is exactly Hermitian (and ``pad`` real) the operator is self-adjoint; with
    ``hermitian=None`` (default) a matrix that is Hermitian only up to rounding is recorded as
    *detected* symmetric, which certifies nothing.
    """

    def __init__(self, M, *, pad: complex = 0.0, hermitian: bool | None = None, **kwargs):
        M = np.asarray(to_numpy(M), dtype=np.complex128)
        if M.ndim != 2 or M.shape[0] != M.shape[1]:
            raise ValueError("M must be a square matrix")
        N = M.shape[0]
        self.M, self.N, self.pad = M, N, complex(pad)
        nz = np.argwhere(M != 0)
        offsets = set((nz[:, 1] - nz[:, 0]).tolist()) | {0}
        diagonals = {}
        for k in offsets:
            vals = np.zeros(N, dtype=np.complex128)
            lo, hi = max(0, -k), min(N, N - k)
            vals[lo:hi] = M[np.arange(lo, hi), np.arange(lo, hi) + k]
            diagonals[k] = self._make_diag(vals, k, N, self.pad)
        self._exactly_hermitian = bool(np.array_equal(M, M.conj().T)) and self.pad.imag == 0
        super().__init__(diagonals, hermitian=bool(hermitian), **kwargs)
        if hermitian is None and not self._exactly_hermitian:
            # a tolerance check is not a declaration (no implied resolvent control)
            self._detect_symmetric(bool(np.allclose(M, M.conj().T)) and self.pad.imag == 0)

    def _structural_facts(self) -> Facts:
        nb = max(float(np.linalg.norm(self.M, "fro")), abs(self.pad))  # ||M||_2 <= ||M||_F
        return Facts.make(DERIVED, norm_bound=nb, entry_error=0.0,
                          symmetric=self._exactly_hermitian)

    @staticmethod
    def _make_diag(vals: np.ndarray, k: int, N: int, pad: complex):
        t = torch.as_tensor(vals)

        def d(i: torch.Tensor) -> torch.Tensor:
            out = torch.zeros(i.shape, dtype=torch.complex128, device=i.device)
            inside = i < N
            out[inside] = t.to(i.device)[i[inside]]
            if k == 0 and pad != 0:
                out[~inside] = pad
            return out

        return d


# ---------------------------------------------------------------------------------------------
# Operators on l^2(Z)
# ---------------------------------------------------------------------------------------------


def n_to_z(idx: torch.Tensor) -> torch.Tensor:
    r"""Enumeration of the integers: indices 0, 1, 2, 3, 4 map to sites 0, 1, -1, 2, -2 (and so on)."""
    idx = torch.as_tensor(idx)
    return torch.where(idx % 2 == 1, (idx + 1) // 2, -(idx // 2))


def z_to_n(k: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`n_to_z`."""
    k = torch.as_tensor(k)
    return torch.where(k > 0, 2 * k - 1, -2 * k)


class BiInfiniteBandedOperator(Operator):
    r"""Banded operator on :math:`\ell^2(\mathbb{Z})`, re-indexed to :math:`\ell^2(\mathbb{N})`.

    :math:`\mathbb{Z}` is enumerated as :math:`0,1,-1,2,-2,\dots` (see :func:`n_to_z`). This
    turns bandwidth :math:`b` on :math:`\mathbb{Z}` into dispersion :math:`f(n)=n+2b` on
    :math:`\mathbb{N}` (Section 6.1 of the paper treats general graphs in the same way).

    Parameters
    ----------
    diagonals
        Mapping ``offset -> diagonal`` with offset ``k`` storing :math:`A_{x,x+k}`,
        :math:`x\in\mathbb{Z}`; callables receive the integer site ``x`` (which may be negative).

    Examples
    --------
    Almost Mathieu operator :math:`(Hu)_x = u_{x-1}+u_{x+1}+2\lambda\cos(2\pi\alpha x)u_x`:

    >>> import math
    >>> H = BiInfiniteBandedOperator(
    ...     {-1: 1.0, 1: 1.0, 0: lambda x: 2 * torch.cos(2 * math.pi * 0.3 * x)}, hermitian=True)
    """

    def __init__(self, diagonals: Mapping[int, Diagonal], *, hermitian: bool = False, **kwargs):
        self.diagonals = {int(k): v for k, v in diagonals.items()}
        self.bandwidth = max(abs(k) for k in self.diagonals)
        b = self.bandwidth
        super().__init__(dispersion=lambda n: n + 2 * b, hermitian=hermitian, **kwargs)

    def _structural_facts(self) -> Facts:
        return _diagonal_facts(self.diagonals)

    def entries(self, i, j):
        x, y = torch.broadcast_tensors(n_to_z(torch.as_tensor(i)), n_to_z(torch.as_tensor(j)))
        out = torch.zeros(x.shape, dtype=torch.complex128, device=x.device)
        for k, d in self.diagonals.items():
            mask = (y - x) == k
            if mask.any():
                out[mask] = _eval_diag(d, x[mask]).to(out.dtype)
        return out

    def block(self, rows, cols, *, device=None, dtype=None):
        device, dtype = resolve(device, dtype)
        r0, r1 = _as_range(rows)
        c0, c1 = _as_range(cols)
        out = torch.zeros(r1 - r0, c1 - c0, device=device, dtype=dtype)
        x = n_to_z(torch.arange(r0, r1, device=device))
        for k, d in self.diagonals.items():
            jn = z_to_n(x + k)
            mask = (jn >= c0) & (jn < c1)
            if not mask.any():
                continue
            rows_idx = torch.nonzero(mask).squeeze(1)
            out[rows_idx, jn[mask] - c0] = _eval_diag(d, x[mask]).to(device=device, dtype=dtype)
        return out

    def sparse_block(self, rows, cols):
        return sp.csr_array(to_numpy(self.block(rows, cols, device="cpu", dtype=torch.complex128)))
