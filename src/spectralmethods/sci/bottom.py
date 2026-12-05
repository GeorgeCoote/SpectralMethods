r"""The spectral gap problem and spectral classification: ``SpecGap`` and ``SpecClass``.

Both concern a self-adjoint operator :math:`A` that is bounded below, with
:math:`a(A)=\inf\operatorname{Sp}(A)`. They are built on the eigenvalues
:math:`\mu_1^{(n)}\le\dots\le\mu_n^{(n)}` of the finite sections :math:`P_nAP_n`, which by the
min-max principle (Lemmas 8.1 and 8.2) converge from above to the eigenvalues below the
essential spectrum (or to its infimum).

``SpecGap`` (Algorithm 4)
    :math:`\Xi_{\mathrm{gap}}(A)` = "is :math:`a(A)` an isolated eigenvalue of multiplicity
    one?". Realises the sharp :math:`\Sigma_2^A` classification (Theorem 3.13): the answer is
    reached after two limits, and a final "yes" is never retracted in the outer limit.

``SpecClass`` (Algorithm 5)
    :math:`\Xi_{\mathrm{class}}(A)\in\{1,2,3,4\}`: (1) :math:`a(A)` is a discrete eigenvalue of
    multiplicity 1, (2) of multiplicity :math:`>1`, (3) :math:`a(A)` is in the essential
    spectrum but isolated in the spectrum, (4) :math:`a(A)` is a cluster point of the
    spectrum. :math:`\Pi_2^A` with dispersion (Theorem 3.13).

The intervals :math:`J^1_{n_2}=[0,1/(2n_2)]` and :math:`J^2_{n_2}=(1/n_2,\infty)` separate
"gap closing" from "gap open" while preventing infinite oscillation of the first limit.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from ..backend import to_numpy
from ..linalg import eigenvalues_to_precision
from ..operators.base import Operator
from ..results import DecisionResult
from ._requirements import check_requirements, nested_call
from .distspec import DistSpec
from .spectrum import comp_spec_ub

__all__ = ["FiniteSectionEigenvalues", "spec_gap", "spec_class"]


def _require_hermitian(A: Operator) -> None:
    if not A.hermitian:
        raise ValueError(
            f"finite-section eigenvalue routines require a Hermitian matrix; {A!r} is not "
            "(known to be) Hermitian"
        )


class FiniteSectionEigenvalues:
    r"""Cached eigenvalues :math:`\mu^{(k)}_1\le\dots\le\mu^{(k)}_k` of :math:`P_kAP_k`.

    ``method="eigh"`` uses LAPACK; ``method="bisection"`` uses the inertia-counting
    construction of Corollary 6.9 with precision ``1/k`` (slow; for verification).
    """

    def __init__(self, A: Operator, *, method: str = "eigh") -> None:
        _require_hermitian(A)
        self.A, self.method = A, method
        self._cache: dict[int, np.ndarray] = {}
        self._big: torch.Tensor | None = None

    def _section(self, k: int) -> torch.Tensor:
        if self._big is None or self._big.shape[0] < k:
            self._big = self.A.matrix(max(k, 2 * (0 if self._big is None else self._big.shape[0])),
                                      device="cpu", dtype=torch.complex128)
        return self._big[:k, :k]

    def __call__(self, k: int) -> np.ndarray:
        if k not in self._cache:
            M = self._section(k)
            if self.method == "eigh":
                self._cache[k] = to_numpy(torch.linalg.eigvalsh(M))
            else:
                self._cache[k] = eigenvalues_to_precision(M, 1.0 / k, method="bisection")
        return self._cache[k]


def _intervals(n2: int) -> tuple[float, float]:
    return 1.0 / (2 * n2), 1.0 / n2


def spec_gap(
    A: Operator, n1: int, n2: int, *, eig_method: str = "eigh", full_scan: bool = False
) -> DecisionResult:
    r"""``SpecGap(n1, n2, P_{n1} A P_{n1})`` (Algorithm 4): is :math:`\operatorname{Sp}(A)`
    gapped at the bottom?

    For :math:`k=2,\dots,n_1` let :math:`l_k=\mu_2^{(k)}-\mu_1^{(k)}`. Take the largest
    :math:`k` with :math:`l_k\in J^1_{n_2}\cup J^2_{n_2}`; answer "no" if
    :math:`l_k\in J^1_{n_2}` (or no such :math:`k` exists) and "yes" if
    :math:`l_k\in J^2_{n_2}`.

    Parameters
    ----------
    A
        Self-adjoint operator, bounded below. Raises ``ValueError`` if the matrix is not
        Hermitian, and warns (:class:`~spectralmethods.operators.AssumptionWarning`) unless
        both properties are established in ``A.facts``.
    n1, n2
        Tower indices (inner limit ``n1`` = truncation size, outer limit ``n2``).
    eig_method
        ``"eigh"`` (LAPACK) or ``"bisection"`` (Corollary 6.9).
    full_scan
        Compute :math:`l_k` for every :math:`k` (as in the pseudocode). By default we search
        downward from :math:`k=n_1` and stop at the first hit, which gives the same answer.

    Returns
    -------
    DecisionResult
        ``answer`` is ``True`` ("gapped") or ``False``; ``info`` holds the gaps computed.
    """
    _require_hermitian(A)
    assumptions = check_requirements(A, "spec_gap")
    if n1 == 1:
        return DecisionResult(True, {"note": "n1 = 1", "assumptions": assumptions})
    eig = FiniteSectionEigenvalues(A, method=eig_method)
    j1, j2 = _intervals(n2)
    gaps: dict[int, float] = {}
    hit = None
    for k in range(n1, 1, -1):
        mu = eig(k)
        gaps[k] = float(mu[1] - mu[0])
        if hit is None and (gaps[k] <= j1 or gaps[k] > j2):
            hit = k
            if not full_scan:
                break
    if hit is None:
        return DecisionResult(False, {"gaps": gaps, "k": None, "assumptions": assumptions})
    return DecisionResult(gaps[hit] > j2, {"gaps": gaps, "k": hit, "J1": (0, j1), "J2": j2,
                                           "assumptions": assumptions})


def spec_class(
    A: Operator,
    n1: int,
    n2: int,
    *,
    region: tuple[float, float] | None = None,
    spacing: float | None = None,
    k_values: Sequence[int] | None = None,
    eig_method: str = "eigh",
    method: str = "svd",
) -> DecisionResult:
    r"""``SpecClass(n1, n2, A, f)`` (Algorithm 5): classify the bottom of the spectrum.

    Returns 1, 2, 3 or 4 as described in the module docstring.

    Steps (with :math:`l^j_n=\mu^{(n)}_{j+1}-\mu^{(n)}_1`):

    1. If :math:`n_1\le n_2` return 1.
    2. For :math:`j=1,\dots,n_2` let :math:`k^j` be maximal, :math:`k^j<n_1`, with
       :math:`l^j_{k^j}\in J^1_{n_2}\cup J^2_{n_2}`.
    3. If :math:`l^1_{k^1}\in J^2_{n_2}` return 1; else if some :math:`l^m_{k^m}\in J^2_{n_2}`
       (:math:`2\le m\le n_2`) return 2.
    4. Otherwise use ``CompSpecUB`` (:math:`\hat\Gamma_k`, :math:`E(k,\cdot)`) to compute
       :math:`a_k=\min_{x\in\hat\Gamma_k}(x+E(k,x))`,
       :math:`q_k=E(k,a_k+1/n_2)+1/k` and :math:`b=\min_k q_k`. Return 3 if
       :math:`b\ge1/n_2`, else 4.

    Parameters
    ----------
    A
        Self-adjoint, bounded-below operator with known dispersion (warns unless both
        properties are established in ``A.facts``).
    n1, n2
        Tower indices.
    region, spacing
        Real interval and lattice spacing for the ``CompSpecUB`` calls in step 4. The paper
        searches ``Grid(k)`` (i.e. :math:`[-k,k]` with spacing :math:`1/k`); restricting to an
        interval containing the bottom of the spectrum is much faster.
    k_values
        Which :math:`k\le n_1` to use in step 4 (default: all :math:`1,\dots,n_1`, as in the
        paper). Using fewer values can only increase :math:`b`.
    eig_method, method
        Eigenvalue and singular-value kernels.
    """
    _require_hermitian(A)
    assumptions = check_requirements(A, "spec_class")
    if n1 <= n2:
        return DecisionResult(1, {"note": "n1 <= n2", "assumptions": assumptions})
    eig = FiniteSectionEigenvalues(A, method=eig_method)
    j1, j2 = _intervals(n2)

    def in_j(x: float) -> bool:
        return x <= j1 or x > j2

    kj: dict[int, int | None] = {}
    lj: dict[int, float | None] = {}
    for j in range(1, n2 + 1):
        kj[j], lj[j] = None, None
        for k in range(n1 - 1, j, -1):  # l^j_k defined for k > j
            mu = eig(k)
            val = float(mu[j] - mu[0])
            if in_j(val):
                kj[j], lj[j] = k, val
                break
    info = {"k^j": kj, "l^j": lj, "J1": (0, j1), "J2": j2, "assumptions": assumptions}
    if lj[1] is not None and lj[1] > j2:
        return DecisionResult(1, info)
    if any(lj[m] is not None and lj[m] > j2 for m in range(2, n2 + 1)):
        return DecisionResult(2, info)

    ks = range(1, n1 + 1) if k_values is None else k_values
    q = {}
    for k in ks:
        with nested_call():
            res = comp_spec_ub(A, k, region=region, spacing=spacing, real=True, method=method)
        if not len(res):
            q[k] = np.inf
            continue
        a_k = float(np.min(res.points.real + res.errors))
        ds = DistSpec(A, k, method=method)
        e = float(ds.error_bound(torch.tensor([a_k + 1.0 / n2 + 0j]))[0])
        q[k] = e + 1.0 / k
    b = min(q.values()) if q else np.inf
    info.update({"q_k": q, "b": b})
    return DecisionResult(3 if b >= j2 else 4, info)
