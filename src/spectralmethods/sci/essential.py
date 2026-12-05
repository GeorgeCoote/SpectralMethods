r"""The essential spectrum of bounded normal operators: the height-2 tower
:math:`\tilde\Gamma_{n_2,n_1}` of Ben-Artzi, Colbrook, Hansen, Nevanlinna & Seidel, as written
out in the proof of Theorem 3.15 of Colbrook & Hansen (2022).

With :math:`Q_m=I-P_m`, define the injection moduli of truncations with the first :math:`m`
columns removed,

.. math::
    \mu_{m,n}(z) = \min\{\sigma_{\inf}(P_{f(n)}(A-zI)|_{Q_mP_n}),\
    \sigma_{\inf}(P_{f(n)}(A-zI)^*|_{Q_mP_n})\}.

Removing finitely many columns does not change the essential spectrum, but it does remove
isolated eigenvalues of finite multiplicity as :math:`m\to\infty`. For a centre
:math:`z\in2^{-m}(\mathbb{Z}+i\mathbb{Z})` with square
:math:`\Upsilon_m(z)=z+\{|\mathrm{Re}\,w|,|\mathrm{Im}\,w|\le2^{-(m+1)}\}`, let

.. math::
    S_{m,n}(z) &= \{j\in\{m+1,\dots,n\}:\exists w\in\Upsilon_m(z)\cap G_j,\ \mu_{m,j}(w)\le 1/m\},\\
    T_{m,n}(z) &= \{j\in\{m+1,\dots,n\}:\exists w\in\Upsilon_m(z)\cap G_j,\
    \mu_{m,j}(w)\le 1/(m+1)\},\\
    E_{m,n}(z) &= |S_{m,n}(z)|+|T_{m,n}(z)|-n,

where :math:`G_j=2^{-j}(\mathbb{Z}+i\mathbb{Z})\cap[-2^j,2^j]^2`. Then for :math:`n_1>n_2`,

.. math:: \tilde\Gamma_{n_2,n_1}(A)=\bigcup\{\Upsilon_{n_2}(z): E_{n_2,n_1}(z)>0\},

the first limit (in :math:`n_1`) is eventually constant, and the limits
:math:`\tilde\Gamma_{n_2}(A)` decrease to :math:`\operatorname{Sp}_{\mathrm{ess}}(A)`.

Practical deviations
--------------------
The grids :math:`G_j` refine exponentially with :math:`j`. Since every :math:`\mu_{m,j}` is
1-Lipschitz in :math:`w`, we sample each square on a fixed sub-grid of
``samples_per_square`` points per side (the paper's grids are recovered with
``samples_per_square=None``, feasible only for tiny parameters). Centres are restricted to a
user-supplied ``region``, and ``j_values`` may subsample the inner truncation sizes (counts are
rescaled so that :math:`E` keeps its meaning).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch

from ..backend import resolve, to_numpy
from ..linalg import shifted_sigma_min
from ..operators.base import Operator
from ..results import EssentialSpectrumResult
from ._requirements import check_requirements

__all__ = ["mu_restricted", "ess_spec"]


def mu_restricted(
    A: Operator, m: int, n: int, w, *, method: str = "svd", device=None, dtype=None
) -> torch.Tensor:
    r""":math:`\mu_{m,n}(w)`: injection modulus of :math:`P_{f(n)}(A-wI)` restricted to the
    span of :math:`e_{m},\dots,e_{n-1}` (0-based), minimised with the adjoint version."""
    device, dtype = resolve(device, dtype)
    fn = A.f(n)
    w_t = torch.as_tensor(np.asarray(w, dtype=complex)).reshape(-1).to(device=device, dtype=dtype)
    M = A.block(fn, (m, n), device=device, dtype=dtype)
    s1 = shifted_sigma_min(M, w_t, method=method, col_offset=m)
    if A.hermitian and bool(torch.all(M.imag == 0)):
        return s1
    Ms = A.block((m, n), fn, device=device, dtype=dtype).mH
    s2 = shifted_sigma_min(Ms, w_t.conj(), method=method, col_offset=m)
    return torch.minimum(s1, s2)


def _centres(region, h: float, real: bool) -> np.ndarray:
    xs = np.arange(math.ceil(region[0] / h), math.floor(region[1] / h) + 1) * h
    if real:
        return xs.astype(complex)
    ys = np.arange(math.ceil(region[2] / h), math.floor(region[3] / h) + 1) * h
    X, Y = np.meshgrid(xs, ys)
    return (X + 1j * Y).ravel()


def _square_samples(m: int, j: int, s: int | None, real: bool, half: float) -> np.ndarray:
    """Offsets of sample points in the square of half-width ``half``, at level j."""
    if s is None:  # exact G_j points inside the square
        k = 2 ** (j - m - 1) if j > m else 0
        offs = np.arange(-k, k + 1) * 2.0**-j
    else:
        offs = np.linspace(-half, half, s) if s > 1 else np.array([0.0])
    if real:
        return offs.astype(complex)
    X, Y = np.meshgrid(offs, offs)
    return (X + 1j * Y).ravel()


def ess_spec(
    A: Operator,
    n1: int,
    n2: int,
    *,
    region=None,
    real: bool | None = None,
    samples_per_square: int | None = 3,
    j_values: Sequence[int] | None = None,
    threshold: float | None = None,
    square_width: float | None = None,
    prefilter: bool = True,
    method: str = "svd",
    device=None,
    dtype=None,
) -> EssentialSpectrumResult:
    r"""The essential-spectrum tower :math:`\tilde\Gamma_{n_2,n_1}(A)` (see module docstring).

    Parameters
    ----------
    A
        Bounded normal operator with known dispersion (warns unless both properties are
        established in ``A.facts``).
    n1, n2
        Tower indices: ``n2`` (= :math:`m`) sets square size :math:`2^{-n_2}` and thresholds
        :math:`1/n_2`, :math:`1/(n_2+1)`; ``n1`` (= :math:`n`) is the largest truncation size.
    region
        ``(xmin, xmax)`` (real search) or ``(xmin, xmax, ymin, ymax)`` containing the centres
        to test. Defaults to :math:`[-n_2,n_2]` (squared in the complex case).
    real
        Search only real centres and real samples (self-adjoint operators). Defaults to
        ``A.hermitian``; warns if self-adjointness is not established.
    samples_per_square
        Points per side of the sub-grid sampled in each square (``None``: the paper's
        :math:`G_j`, exponentially many).
    j_values
        Subset of :math:`\{m+1,\dots,n\}` of truncation sizes to use (default: all).
    threshold, square_width
        Practical decoupling of the parameters tied to :math:`m=n_2` in the paper: the
        thresholds :math:`(1/m, 1/(m+1))` become ``(threshold, threshold * m/(m+1))`` and the
        square side :math:`2^{-m}` becomes ``square_width``. Smaller thresholds give a tighter
        enclosure of the essential spectrum but need larger ``n1``. Defaults: the paper's.
    prefilter
        Skip squares that provably fail every test. If :math:`c_{n_1}=0` (exact sparsity),
        :math:`\mu_{m,j}(w)\ge	ilde\gamma_{j}(w)\ge	ilde\gamma_{n_1}(w)` for
        :math:`j\le n_1` (restricting columns increases the injection modulus, and
        :math:`	ilde\gamma_j` is non-increasing), and all these functions are 1-Lipschitz, so
        a square whose centre has :math:`	ilde\gamma_{n_1}>	au_1+` half-diagonal is never
        selected. This does not change the output, only the cost.

    Returns
    -------
    EssentialSpectrumResult
        Centres of the selected squares (half-width :math:`2^{-(n_2+1)}`); ``info["E"]`` holds
        :math:`E_{m,n}` for every tested centre.
    """
    real = A.hermitian if real is None else bool(real)
    assumptions = check_requirements(A, "ess_spec", real=real)
    m, n = int(n2), int(n1)
    if n <= m:
        return EssentialSpectrumResult(
            np.array([1.0 + 0j]), 0.0, n1, n2, real,
            {"note": "n1 <= n2: output {1}", "assumptions": assumptions},
        )
    if region is None:
        region = (-m, m) if real else (-m, m, -m, m)
    width = 2.0**-m if square_width is None else float(square_width)
    tau1 = 1.0 / m if threshold is None else float(threshold)
    tau2 = tau1 * m / (m + 1)
    if samples_per_square is None and square_width is not None:
        raise ValueError("samples_per_square=None (exact G_j) requires the paper's square width")
    centres = _centres(region, width, real)
    js = list(range(m + 1, n + 1)) if j_values is None else sorted(
        j for j in j_values if m < j <= n
    )
    if not js:
        raise ValueError("no admissible j values (need n2 < j <= n1)")
    active = np.ones(centres.size, dtype=bool)
    if prefilter and A.c(n) == 0 and centres.size:
        from .distspec import DistSpec

        half_diag = (width / 2) * (1.0 if real else np.sqrt(2.0))
        g = to_numpy(DistSpec(A, n, method=method, device=device, dtype=dtype)(centres))
        active = g <= tau1 + half_diag + 1e-12
    S = np.zeros(centres.size)
    T = np.zeros(centres.size)
    act_idx = np.flatnonzero(active)
    for j in js:
        if act_idx.size == 0:
            break
        offs = _square_samples(m, j, samples_per_square, real, width / 2)
        w = (centres[act_idx, None] + offs[None, :]).ravel()
        if samples_per_square is None:  # restrict to G_j's bounding box
            keep = (np.abs(w.real) <= 2.0**j) & (np.abs(w.imag) <= 2.0**j)
        else:
            keep = np.ones(w.shape, dtype=bool)
        mu = np.full(w.shape, np.inf)
        if keep.any():
            mu[keep] = to_numpy(
                mu_restricted(A, m, j, w[keep], method=method, device=device, dtype=dtype)
            )
        mu_min = mu.reshape(act_idx.size, offs.size).min(axis=1)
        S[act_idx] += mu_min <= tau1
        T[act_idx] += mu_min <= tau2
    scale = (n - m) / len(js)  # rescale counts if j was subsampled
    E = scale * (S + T) - n
    sel = E > 0
    return EssentialSpectrumResult(
        centres[sel],
        width / 2,
        n1,
        n2,
        real,
        {"E": E, "tested_centres": centres, "j_values": js, "thresholds": (tau1, tau2),
         "prefiltered_out": int((~active).sum()), "assumptions": assumptions},
    )
