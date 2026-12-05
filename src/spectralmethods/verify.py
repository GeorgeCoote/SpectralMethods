r"""Rigorous a-posteriori verification with interval arithmetic (optional, needs ``mpmath``).

The algorithms in :mod:`spectralmethods.sci` run in floating point. As in Section 10 of the
paper (where INTLAB was used), floating-point candidates can be turned into rigorous bounds:
for any vector :math:`v\ne0`,

.. math:: \sigma_{\inf}(B) \le \frac{\|Bv\|}{\|v\|},

so evaluating the right-hand side in interval arithmetic gives a *certified upper bound* on the
injection modulus of the truncation, which is all the error bounds need. If the stored matrix
:math:`\tilde B` differs from the exact :math:`B` (e.g. because matrix elements such as
:math:`\sqrt{m/2}` were rounded) by at most ``entry_error`` per stored entry, the bound is
increased by :math:`\|B-\tilde B\|_2\le\text{entry\_error}\cdot\sqrt{\mathrm{nnz}}`.

Interval arithmetic in pure Python is slow; verify a handful of points (e.g. the output of
``CompSpecUB`` near eigenvalues), not whole grids.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import torch

from .backend import to_numpy
from .operators.base import Operator

__all__ = ["certified_sigma_upper", "certified_gamma_upper", "certify_spectrum"]


def _iv():
    try:
        from mpmath import iv
    except ImportError as exc:  # pragma: no cover
        raise ImportError("verification needs mpmath: pip install mpmath") from exc
    iv.prec = 53
    return iv


def _residual_norm_upper(B_csr, v: np.ndarray) -> float:
    """Rigorous upper bound on ||B v|| / ||v|| for a complex sparse matrix and vector."""
    iv = _iv()
    vr = [iv.mpf(float(a)) for a in v.real]
    vi = [iv.mpf(float(a)) for a in v.imag]
    total = iv.mpf(0)
    indptr, indices, data = B_csr.indptr, B_csr.indices, B_csr.data
    for r in range(B_csr.shape[0]):
        sr, si = iv.mpf(0), iv.mpf(0)
        for k in range(indptr[r], indptr[r + 1]):
            j = indices[k]
            a, b = iv.mpf(float(data[k].real)), iv.mpf(float(data[k].imag))
            sr += a * vr[j] - b * vi[j]
            si += a * vi[j] + b * vr[j]
        total += sr * sr + si * si
    vnorm2 = iv.mpf(0)
    for a, b in zip(vr, vi, strict=True):
        vnorm2 += a * a + b * b
    ratio = iv.sqrt(total) / iv.sqrt(vnorm2)
    return float(ratio.b)


def _smallest_right_singular_vector(B: np.ndarray) -> np.ndarray:
    _, _, Vh = np.linalg.svd(B, full_matrices=False)
    return Vh[-1].conj()


def certified_sigma_upper(
    A: Operator,
    n: int,
    z: complex,
    *,
    adjoint: bool = False,
    entry_error: float = 0.0,
    v: np.ndarray | None = None,
) -> float:
    r"""Certified upper bound on :math:`\sigma_{\inf}(P_{f(n)}(A-zI)P_n)` (or the adjoint
    version with ``adjoint=True``).

    Parameters
    ----------
    entry_error
        Bound on the absolute error of each stored matrix element of :math:`A` (the rounding
        in forming :math:`A-zI` is accounted for separately).
    v
        Candidate right singular vector (computed by a dense SVD if omitted).
    """
    import scipy.sparse as sp

    fn = A.f(n)
    if adjoint:
        M = A.sparse_block(n, fn).conj().T.tocsr()
        zz = complex(z).conjugate()
    else:
        M = A.sparse_block(fn, n)
        zz = complex(z)
    B = (sp.csr_array(M) - zz * sp.eye(fn, n, format="csr")).tocsr()
    B.sum_duplicates()
    if v is None:
        v = _smallest_right_singular_vector(B.toarray())
    bound = _residual_norm_upper(B, np.asarray(v, dtype=complex))
    if entry_error:
        bound += entry_error * math.sqrt(B.nnz + n)
    if zz != 0:
        # B_ii = fl(M_ii - z) was rounded: |fl(x) - x| <= u|x| <= u|fl(x)|/(1-u), and the
        # error matrix is diagonal, so its norm is at most 2u max|B_ii|
        diag = np.abs(B.diagonal())
        if diag.size:
            bound += 2.0**-52 * float(diag.max())
    return float(np.nextafter(bound, np.inf))


def certified_gamma_upper(A: Operator, n: int, z: complex, *, entry_error: float = 0.0) -> float:
    r"""Certified upper bound on :math:`\|R(z,A)\|^{-1}`: the minimum of the certified bounds for
    :math:`A-zI` and :math:`A^*-\bar zI`, plus the dispersion bound :math:`c_n`."""
    s1 = certified_sigma_upper(A, n, z, entry_error=entry_error)
    s2 = s1 if A.hermitian else certified_sigma_upper(A, n, z, adjoint=True,
                                                      entry_error=entry_error)
    return min(s1, s2) + A.c(n)


def certify_spectrum(
    A: Operator, result, *, entry_error: float | None = None, max_points: int = 50
):
    r"""Recompute the error bounds of a :class:`~spectralmethods.results.SpectrumResult` with
    interval arithmetic.

    Returns an array of certified bounds :math:`g^{-1}(\cdot)` on
    :math:`\operatorname{dist}(z,\operatorname{Sp}(A))` for (at most ``max_points``) output
    points, using the operator's resolvent control.

    The accuracy of the matrix elements is taken from ``A.facts.entry_error`` (declare it with
    ``A.declare(entry_error=...)``). ``entry_error`` may only enlarge it. If neither is known,
    the entries are assumed exact and an
    :class:`~spectralmethods.operators.AssumptionWarning` is emitted.
    """
    from .sci._requirements import check_requirements

    with warnings.catch_warnings():
        if entry_error is not None:  # the caller vouches for the accuracy
            warnings.filterwarnings("ignore", message="certify_spectrum")
        check_requirements(A, "certify_spectrum")
    declared = A.facts.entry_error_at(A.f(result.n))  # covers both truncations
    entry_error = max(declared or 0.0, entry_error or 0.0)
    pts = result.points[:max_points]
    out = np.empty(pts.size)
    g = A.resolvent_control
    for k, z in enumerate(pts):
        y = certified_gamma_upper(A, result.n, complex(z), entry_error=entry_error)
        m = max(1, math.ceil(abs(z)))
        inv = g.inverse(m, torch.tensor([y], dtype=torch.float64))
        if inv is None:
            from .sci.distspec import comp_inv_g

            inv = comp_inv_g(result.n, torch.tensor([y]), g, m, exact=False)
        out[k] = float(to_numpy(inv)[0])
    return out
