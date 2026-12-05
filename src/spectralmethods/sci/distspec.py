r"""Estimating the reciprocal resolvent norm: ``CompInvg`` and ``DistSpec`` (Algorithm 1).

For a closed operator :math:`A` the function

.. math:: \gamma(z,A) = \min\{\sigma_{\inf}(A-zI),\ \sigma_{\inf}(A^*-\bar zI)\}
    = \|R(z,A)\|^{-1}

(Lemma 6.4) is approximated from rectangular truncations (Theorem 6.7):

.. math:: \tilde\gamma_n(z,A) = \min\{\sigma_{\inf}(P_{f(n)}(A-zI)P_n),\
    \sigma_{\inf}(P_{f(n)}(A^*-\bar zI)P_n)\}.

With dispersion bound :math:`c_n` one has :math:`\gamma(z,A)\le\tilde\gamma_n(z,A)+c_n`, and
:math:`\tilde\gamma_n` decreases to :math:`\gamma` as :math:`n\to\infty` (up to :math:`c_n`),
locally uniformly in :math:`z`. Combined with resolvent control :math:`g` this gives the
computable error bound :math:`\operatorname{dist}(z,\operatorname{Sp}(A))\le
g^{-1}(\tilde\gamma_n(z,A)+c_n)`.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from ..backend import real_dtype, resolve, to_numpy
from ..linalg import shifted_sigma_min, sparse_shifted_sigma_min
from ..operators.base import Operator, ResolventControl

__all__ = ["comp_inv_g", "DistSpec", "dist_spec", "dist_spec_reference"]


def comp_inv_g(
    n: int,
    y,
    g: ResolventControl | Callable[[torch.Tensor], torch.Tensor],
    m: int | np.ndarray | torch.Tensor = 1,
    *,
    exact: bool = True,
    max_doublings: int = 200,
) -> torch.Tensor:
    r"""``CompInvg`` (eq. (6.3)): :math:`\min\{k/n : k\in\mathbb{N},\ g_m(k/n) > y\}`.

    This over-approximates :math:`g_m^{-1}(y)` by at most :math:`1/n` using only evaluations of
    :math:`g_m`. The paper's pseudocode is a linear scan; we use exponential search followed by
    bisection, vectorised over ``y`` (cost :math:`O(\log(n\,g^{-1}(y)))` evaluations).

    Parameters
    ----------
    n
        Resolution parameter (output is a multiple of ``1/n``).
    y
        Real tensor/array of values (``>= 0``).
    g
        A :class:`~spectralmethods.operators.ResolventControl` (family :math:`g_m`) or a plain
        callable ``g(x)`` (a single function).
    m
        Index of :math:`g_m` to use, scalar or per-entry (the paper uses
        :math:`m=\lceil |z|\rceil`).
    exact
        If ``True`` (default) and ``g`` provides a closed-form inverse, return
        :math:`g_m^{-1}(y)` itself (tighter than the ``1/n``-grid value).

    Returns
    -------
    torch.Tensor
        Real tensor with the shape of ``y``.
    """
    y = torch.as_tensor(y, dtype=torch.float64)
    shape = y.shape
    y = y.reshape(-1)
    m_t = torch.as_tensor(m, dtype=torch.long).reshape(-1).expand(y.shape)
    out = torch.empty_like(y)
    for mm in torch.unique(m_t).tolist():
        sel = m_t == mm
        yy = y[sel]
        if isinstance(g, ResolventControl):
            ex = g.inverse(mm, yy) if exact else None

            def gm(x, mm=mm):
                return g(mm, x)
        else:
            ex = None

            def gm(x):
                return torch.as_tensor(g(x), dtype=torch.float64)

        if ex is not None:
            out[sel] = torch.as_tensor(ex, dtype=torch.float64)
        else:
            out[sel] = _search_inverse(n, yy, gm, max_doublings)
    return out.reshape(shape)


def _search_inverse(n, y, g, max_doublings) -> torch.Tensor:
    """Vectorised min{k/n : g(k/n) > y} by doubling then bisection on k."""
    y = torch.atleast_1d(y)
    hi = torch.ones_like(y, dtype=torch.long)
    for _ in range(max_doublings):
        bad = ~(g(hi.double() / n) > y)
        if not bad.any():
            break
        hi = torch.where(bad, hi * 2, hi)
    else:
        raise RuntimeError("CompInvg: g never exceeded y (is g unbounded and increasing?)")
    lo = hi // 2  # g(lo/n) <= y or lo == 0
    lo = torch.where(g(lo.double() / n) > y, torch.zeros_like(lo), lo)
    while ((hi - lo) > 1).any():
        mid = (lo + hi) // 2
        good = g(mid.double() / n) > y
        hi = torch.where(good, mid, hi)
        lo = torch.where(good, lo, mid)
    # k must be a natural number (k >= 1); hi >= 1 always here
    return hi.double() / n


class DistSpec:
    r"""Evaluator of :math:`\tilde\gamma_n(z,A)` (the routine ``DistSpec``) for fixed ``A, n``.

    Building the evaluator assembles the rectangular truncations
    :math:`P_{f(n)}AP_n` and :math:`P_{f(n)}A^*P_n` once; calling it evaluates
    :math:`\tilde\gamma_n` on any batch of points.

    Parameters
    ----------
    A
        Operator with known dispersion ``f``.
    n
        Number of columns in the truncation.
    method
        Kernel for smallest singular values: ``"svd"`` (default), ``"gram"``, ``"sparse"`` or
        ``"cholesky"`` (see :mod:`spectralmethods.linalg`).
    resolution
        For ``method="cholesky"``: grid size of the output (the paper uses ``1/n``).
    device, dtype
        Where to compute (defaults from :mod:`spectralmethods.backend`).
    batch_size
        Number of points processed together.

    Notes
    -----
    The value returned approximates :math:`\tilde\gamma_n(z,A)` from above (``"cholesky"`` to
    within ``resolution``, ``"gram"``/``"sparse"`` via residual norms; ``"svd"`` to within
    :math:`O(u\|P_{f(n)}AP_n\|)`). Add :meth:`Operator.c` to obtain an upper bound on
    :math:`\|R(z,A)\|^{-1}`. For self-adjoint operators with real matrix elements only one
    singular value problem is solved per point.

    Examples
    --------
    >>> from spectralmethods.operators import DiagonalOperator
    >>> D = DiagonalOperator(lambda i: (i + 1.0), real=True)
    >>> ds = DistSpec(D, 50)
    >>> float(ds(torch.tensor([2.5 + 0j]))[0])  # distance from 2.5 to {1, 2, 3, ...}
    0.5
    """

    def __init__(
        self,
        A: Operator,
        n: int,
        *,
        method: str = "svd",
        resolution: float | None = None,
        device=None,
        dtype=None,
        batch_size: int | None = None,
    ) -> None:
        self.A, self.n = A, int(n)
        self.device, self.dtype = resolve(device, dtype)
        self.method = method
        self.resolution = resolution if resolution is not None else 1.0 / self.n
        self.batch_size = batch_size
        self.fn = A.f(self.n)
        self._sparse = self._sparse_star = None
        if method == "sparse":
            # never densify: large banded truncations stay sparse on the CPU
            self.M = self.Mstar = None
            self._sparse = A.sparse_block(self.fn, self.n)
            self._sparse_star = (
                self._sparse if A.hermitian else A.sparse_block(self.n, self.fn).conj().T.tocsr()
            )
            self._real_hermitian = A.hermitian and not np.any(self._sparse.data.imag)
        else:
            self.M, self.Mstar = A.rectangular_truncation(
                self.n, device=self.device, dtype=self.dtype
            )
            self._real_hermitian = A.hermitian and bool(torch.all(self.M.imag == 0))

    @property
    def c(self) -> float:
        """Dispersion bound :math:`c_n` of the operator at this truncation size."""
        return self.A.c(self.n)

    def _sigma(self, M, z, sparse):
        if sparse is not None:
            vals = sparse_shifted_sigma_min(sparse, to_numpy(z))
            return torch.as_tensor(vals, device=self.device, dtype=real_dtype(self.dtype))
        return shifted_sigma_min(
            M,
            z,
            method=self.method,
            batch_size=self.batch_size,
            resolution=self.resolution,
            sparse_matrix=sparse,
        )

    def __call__(self, z) -> torch.Tensor:
        """Evaluate :math:`\\tilde\\gamma_n(z, A)` for a tensor/array of points ``z``."""
        z_t = torch.as_tensor(np.asarray(z) if not isinstance(z, torch.Tensor) else z)
        shape = z_t.shape
        z_t = z_t.reshape(-1).to(device=self.device, dtype=self.dtype)
        s1 = self._sigma(self.M, z_t, self._sparse)
        if self._real_hermitian:
            # sigma(M - conj(z)) = sigma(conj(M - z)) for real M
            out = s1
        else:
            s2 = self._sigma(self.Mstar, z_t.conj(), self._sparse_star)
            out = torch.minimum(s1, s2)
        return out.reshape(shape).to(real_dtype(self.dtype))

    def upper_bound(self, z) -> torch.Tensor:
        r"""Upper bound :math:`\tilde\gamma_n(z,A) + c_n \ge \|R(z,A)\|^{-1}`."""
        return self(z) + self.c

    def error_bound(self, z, *, exact_inverse: bool = True) -> torch.Tensor:
        r"""Bound :math:`E(n,z) = g^{-1}_{\lceil|z|\rceil}(\tilde\gamma_n(z,A)+c_n)` on
        :math:`\operatorname{dist}(z,\operatorname{Sp}(A))`."""
        z_t = torch.as_tensor(np.asarray(z) if not isinstance(z, torch.Tensor) else z)
        y = self.upper_bound(z_t).cpu()
        m = torch.ceil(z_t.abs().cpu()).to(torch.long).clamp(min=1)
        return comp_inv_g(self.n, y, self.A.resolvent_control, m, exact=exact_inverse)


def dist_spec(A: Operator, n: int, z, **kwargs) -> torch.Tensor:
    r"""Functional form of :class:`DistSpec`: :math:`\tilde\gamma_n(z,A)` at the points ``z``."""
    return DistSpec(A, n, **kwargs)(z)


def dist_spec_reference(A: Operator, n: int, z: complex) -> float:
    r"""Literal transcription of the pseudocode ``DistSpec(A, n, z, f(n))`` (Appendix A).

    Forms :math:`S=B^*B` and :math:`T=C^*C` for :math:`B=P_{f(n)}(A-zI)P_n`,
    :math:`C=P_{f(n)}(A-zI)^*P_n`, and returns :math:`l/n` for the smallest :math:`l\in\mathbb{N}`
    such that :math:`S-(l/n)^2I` or :math:`T-(l/n)^2I` fails to be positive definite (a linear
    scan with a Cholesky-based ``IsPosDef``). Intended for testing and teaching; it costs
    :math:`O(n\,\|A\|)` factorisations.
    """
    fn = A.f(n)
    Af = A.matrix(fn, n, device="cpu", dtype=torch.complex128)
    Astar = A.block(n, fn, device="cpu", dtype=torch.complex128).mH
    Itil = torch.eye(fn, n, dtype=torch.complex128)
    B = Af - z * Itil
    C = Astar - complex(z).conjugate() * Itil
    S, T = B.mH @ B, C.mH @ C
    eye = torch.eye(n, dtype=torch.complex128)
    l = 0
    while True:
        l += 1
        shift = (l / n) ** 2
        p = torch.linalg.cholesky_ex(S - shift * eye).info == 0
        q = torch.linalg.cholesky_ex(T - shift * eye).info == 0
        if not (p and q):
            return l / n
        if l > 10**8:  # pragma: no cover - defensive
            raise RuntimeError("DistSpec reference loop did not terminate")

