r"""Spectra and pseudospectra with error control: ``CompSpecUB`` and ``PseudoSpecUB``.

These realise the :math:`\Sigma_1^A` classifications of Theorem 3.8 (and, via a basis, of
Theorems 3.3 and 3.6 for differential operators):

* :func:`comp_spec_ub` (Algorithm 1) returns finite sets :math:`\Gamma_n(A)` converging to
  :math:`\operatorname{Sp}(A)` in the Attouch-Wets metric, together with bounds
  :math:`E(n,z)\ge\operatorname{dist}(z,\operatorname{Sp}(A))` for every output point. The
  output never contains "spectral pollution": every point comes with a certificate.
* :func:`pseudo_spec_ub` (Algorithm 2) returns :math:`\Gamma_n(A)\subset
  \operatorname{Sp}_\epsilon(A)` converging to :math:`\operatorname{Sp}_\epsilon(A)`.

Search regions
--------------
By default the search lattice is the paper's ``Grid(n)``, i.e. spacing :math:`1/n` in the disc
:math:`|z|\le n`, which has roughly :math:`\pi n^4` points and is only feasible for small
``n``. Because the algorithms are local, it is standard (and done in Section 10 of the paper)
to pass a ``region`` of interest and a ``spacing``; the output is then the algorithm applied
with ``Grid`` replaced by that lattice, and the error bounds remain valid.
"""

from __future__ import annotations

import math
import time
import warnings

import numpy as np
import torch

from ..backend import to_numpy
from ..grids import Lattice
from ..operators.base import Operator
from ..results import GridField, PseudospectrumResult, SpectrumResult
from ._requirements import check_requirements
from .distspec import DistSpec, comp_inv_g

__all__ = ["make_lattice", "evaluate_field", "comp_spec_ub", "pseudo_spec_ub", "refine_spectrum"]

_LARGE_GRID = 2_000_000


def make_lattice(
    n: int,
    *,
    region=None,
    spacing: float | None = None,
    real: bool = False,
) -> Lattice:
    """Search lattice used by the algorithms.

    ``region=None`` gives ``Grid(n)`` of eq. (6.2) (spacing ``1/n`` unless ``spacing`` is given,
    disc of radius ``n``); otherwise a box ``(xmin, xmax, ymin, ymax)`` or interval
    ``(xmin, xmax)`` with the given spacing (default ``1/n``).
    """
    h = 1.0 / n if spacing is None else float(spacing)
    if region is None:
        if spacing is None:
            lat = Lattice.paper(n, real=real)
        else:
            R = int(math.floor(n / h))
            lat = Lattice(h, (-R, R), (0, 0) if real else (-R, R), radius=float(n))
    else:
        lat = Lattice.from_region(region, h, real=real)
    if len(lat) > _LARGE_GRID:
        warnings.warn(
            f"search lattice has {len(lat):,} points; pass region=... and/or spacing=... "
            "to restrict the search (the algorithms are local)",
            stacklevel=3,
        )
    return lat


def evaluate_field(ds: DistSpec, lattice: Lattice) -> np.ndarray:
    r"""Evaluate :math:`\tilde\gamma_n` (via ``ds``) at all lattice points; ``nan`` elsewhere."""
    pts = lattice.points()
    F = np.full(lattice.shape, np.nan)
    mask = lattice.mask
    F[mask] = to_numpy(ds(torch.as_tensor(pts[mask])))
    return F


def comp_spec_ub(
    A: Operator,
    n: int,
    *,
    region=None,
    spacing: float | None = None,
    real: bool | None = None,
    method: str = "svd",
    exact_inverse: bool = True,
    device=None,
    dtype=None,
    batch_size: int | None = None,
) -> SpectrumResult:
    r"""``CompSpecUB`` (Algorithm 1): spectrum of an operator with error control.

    For each lattice point :math:`z`, compute :math:`F(z)=\tilde\gamma_n(z,A)` (``DistSpec``).
    If :math:`F(z)\le(|z|^2+1)^{-1}`, set :math:`r=\texttt{CompInvg}(n,F(z),g_{\lceil|z|\rceil})`
    and let :math:`M_z` be the minimisers of :math:`F` over the lattice points in
    :math:`B_r(z)`; otherwise :math:`M_z=\emptyset`. The output is
    :math:`\Gamma_n(A)=\bigcup_z M_z` with error bounds

    .. math:: E(n,z)=\texttt{CompInvg}(n,F(z)+c_n,g_{\lceil|z|\rceil})
        \ \ge\ \operatorname{dist}(z,\operatorname{Sp}(A)).

    Parameters
    ----------
    A
        Operator with known dispersion :math:`f` and bound :math:`c_n` (``A.f``, ``A.c``) and
        resolvent control (``A.resolvent_control``). Raises
        :class:`~spectralmethods.operators.MissingResolventControl` if the operator has none
        (it is implied by established normality, e.g. ``hermitian=True``).
    n
        Truncation size: the algorithm uses the :math:`f(n)\times n` matrices
        :math:`P_{f(n)}(A-zI)P_n`.
    region, spacing
        Search region and lattice spacing (see module docstring); default ``Grid(n)``.
    real
        Restrict the search to the real line (defaults to ``A.hermitian``). For operators not
        established to be self-adjoint this warns: the points and bounds stay valid, but
        non-real spectrum is missed.
    method
        Singular-value kernel, see :mod:`spectralmethods.linalg`.
    exact_inverse
        Use the closed-form inverse of :math:`g` when available instead of the ``1/n``-grid
        search of ``CompInvg`` (gives tighter, still valid, error bounds).
    device, dtype, batch_size
        Computational backend options.

    Returns
    -------
    SpectrumResult
        Points of :math:`\Gamma_n(A)` with error bounds, plus the ``DistSpec`` field.

    Examples
    --------
    >>> from spectralmethods.operators import BandedOperator
    >>> J = BandedOperator({-1: 1.0, 1: 1.0}, hermitian=True)  # Sp(J) = [-2, 2]
    >>> res = comp_spec_ub(J, 200, region=(-3, 3), spacing=0.01)
    >>> bool(res.points.real.min() > -2.05 and res.points.real.max() < 2.05)
    True
    """
    real = A.hermitian if real is None else bool(real)
    assumptions = check_requirements(A, "comp_spec_ub", real=real)  # fails early if no g
    g = A.resolvent_control
    t0 = time.perf_counter()
    lattice = make_lattice(n, region=region, spacing=spacing, real=real)
    ds = DistSpec(A, n, method=method, device=device, dtype=dtype, batch_size=batch_size)
    F = evaluate_field(ds, lattice)
    t1 = time.perf_counter()

    pts = lattice.points()
    mask = lattice.mask
    with np.errstate(invalid="ignore"):
        cand = mask & (F <= 1.0 / (np.abs(pts) ** 2 + 1.0))
    ciq, cip = np.nonzero(cand)
    m_c = np.maximum(np.ceil(np.abs(pts[ciq, cip])), 1).astype(np.int64)
    radii = to_numpy(comp_inv_g(n, F[ciq, cip], g, m_c, exact=exact_inverse))
    selected = np.zeros(lattice.shape, dtype=bool)
    Fm = np.where(mask, F, np.inf)
    for iq, ip, r in zip(ciq, cip, radii, strict=True):
        rows, cols, within = lattice.ball_window(int(iq), int(ip), float(r))
        window = np.where(within, Fm[rows, cols], np.inf)
        selected[rows, cols] |= within & (window == window.min())
    out_pts = pts[selected]
    m_s = np.maximum(np.ceil(np.abs(out_pts)), 1).astype(np.int64)
    errors = to_numpy(comp_inv_g(n, F[selected] + ds.c, g, m_s, exact=exact_inverse))
    t2 = time.perf_counter()
    res = SpectrumResult(
        points=out_pts,
        errors=np.asarray(errors, dtype=float),
        n=n,
        field=GridField(lattice, F),
        info={
            "method": method,
            "f(n)": ds.fn,
            "c_n": ds.c,
            "lattice_points": len(lattice),
            "candidates": int(cand.sum()),
            "time_distspec": t1 - t0,
            "time_total": t2 - t0,
            "assumptions": assumptions,
        },
    )
    if not len(res):
        res.info["note"] = (
            "empty output: increase n or enlarge the region (Remark 6.1 of the paper)"
        )
    return res


def pseudo_spec_ub(
    A: Operator,
    n: int,
    eps: float,
    *,
    region=None,
    spacing: float | None = None,
    real: bool = False,
    method: str = "svd",
    device=None,
    dtype=None,
    batch_size: int | None = None,
) -> PseudospectrumResult:
    r"""``PseudoSpecUB`` (Algorithm 2): points guaranteed to lie in the
    :math:`\epsilon`-pseudospectrum.

    Returns :math:`\Gamma_n(A)=\{z\in\texttt{Grid}: \tilde\gamma_n(z,A)+c_n<\epsilon\}`. Since
    :math:`\tilde\gamma_n(z,A)+c_n\ge\|R(z,A)\|^{-1}`, every output point lies in
    :math:`\operatorname{Sp}_\epsilon(A)=\operatorname{cl}\{z:\|R(z,A)\|>1/\epsilon\}`, and
    :math:`\Gamma_n(A)\to\operatorname{Sp}_\epsilon(A)` (Theorem 3.8). No resolvent control is
    needed. The algorithm also works when the spectrum is empty (Remark 3.9).

    The full field of bounds is stored in the result, so the plot can show several level
    sets and :meth:`~spectralmethods.results.PseudospectrumResult.level_set` gives other
    :math:`\epsilon` for free.

    Examples
    --------
    >>> from spectralmethods.operators import BandedOperator
    >>> S = BandedOperator({-1: 1.0})  # unilateral shift, Sp(S) = closed unit disc
    >>> res = pseudo_spec_ub(S, 100, 0.1, region=(-1.5, 1.5, -1.5, 1.5), spacing=0.1)
    >>> bool(np.all(np.abs(res.points) < 1.1 + 1e-12))
    True
    """
    if eps <= 0:
        raise ValueError("eps must be positive")
    assumptions = check_requirements(A, "pseudo_spec_ub")
    t0 = time.perf_counter()
    lattice = make_lattice(n, region=region, spacing=spacing, real=real)
    ds = DistSpec(A, n, method=method, device=device, dtype=dtype, batch_size=batch_size)
    F = evaluate_field(ds, lattice) + ds.c
    pts = lattice.points()
    inside = lattice.mask & (F < eps)
    return PseudospectrumResult(
        points=pts[inside],
        eps=float(eps),
        n=n,
        field=GridField(lattice, F),
        info={
            "assumptions": assumptions,
            "method": method,
            "f(n)": ds.fn,
            "c_n": ds.c,
            "lattice_points": len(lattice),
            "time_total": time.perf_counter() - t0,
        },
    )


def refine_spectrum(
    A: Operator,
    n: int,
    result: SpectrumResult,
    *,
    levels: int = 3,
    factor: float = 10.0,
    max_points: int = 64,
    **kwargs,
) -> SpectrumResult:
    r"""Sharpen the output of :func:`comp_spec_ub` near isolated points by local zooming.

    ``CompSpecUB`` is local: the output near a point only depends on lattice points nearby. So
    once eigenvalues are roughly located, one may rerun the algorithm on a small window around
    each output point with a finer lattice (Section 10.1.1 of the paper uses adaptive grid
    spacing in exactly this way). At each of ``levels`` stages the spacing is divided by
    ``factor`` and the window is :math:`\pm` (old spacing + old error bound). Every returned
    point still carries a valid error bound.

    Intended for discrete spectrum; for continuous spectrum the number of points explodes, so
    at most ``max_points`` (those with the smallest error bounds) are refined.

    Parameters
    ----------
    A, n
        Operator and truncation size (as for :func:`comp_spec_ub`).
    result
        A previous ``comp_spec_ub`` output (its lattice spacing is the starting spacing).
    **kwargs
        Forwarded to :func:`comp_spec_ub` (``method``, ``device``, ...).
    """
    if result.field is None:
        raise ValueError("result has no lattice information")
    real = result.field.lattice.is_real
    h = result.field.lattice.spacing
    pts, errs = result.points, result.errors
    for _ in range(levels):
        if pts.size == 0:
            break
        order = np.argsort(errs)[:max_points]
        pts, errs = pts[order], errs[order]
        new_h = h / factor
        new_pts, new_errs = [], []
        for z, e in zip(pts, errs, strict=True):
            w = h + min(e, 10 * h)
            region = (
                (z.real - w, z.real + w)
                if real
                else (z.real - w, z.real + w, z.imag - w, z.imag + w)
            )
            sub = comp_spec_ub(A, n, region=region, spacing=new_h, real=real, **kwargs)
            new_pts.append(sub.points)
            new_errs.append(sub.errors)
        pts = np.concatenate(new_pts)
        errs = np.concatenate(new_errs)
        pts, idx = np.unique(np.round(pts / new_h) * new_h, return_index=True)
        errs = errs[idx]
        h = new_h
    return SpectrumResult(
        points=pts, errors=errs, n=n, field=None,
        info={"refined_from": result.info, "final_spacing": h, "levels": levels},
    )
