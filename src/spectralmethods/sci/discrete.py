r"""Discrete spectra, multiplicities and eigenvectors (Section 3.4 of the paper).

``DiscreteSpec`` (Algorithm 6)
    A height-2 tower :math:`\Gamma_{n_2,n_1}(A)` for :math:`\operatorname{cl}(\operatorname{Sp}_d(A))`
    of bounded normal operators with known dispersion (:math:`\Sigma_2^A`, Theorem 3.15).
    Each first limit :math:`\Gamma_{n_2}(A)` is *contained in* the discrete spectrum, and each
    isolated eigenvalue is approximated by at most one output point.
``Multiplicity`` (Algorithm 6)
    Counts the eigenvalues of :math:`P_{n_1}(A-zI)^*P_{f(n_1)}(A-zI)P_{n_1}` below a threshold
    via an :math:`LDL^*` inertia computation, converging to the multiplicity :math:`h(A,z)`.
``DiscSpecEmpty`` (Algorithm 7)
    Decides whether the discrete spectrum is non-empty (:math:`\Sigma_2^A`).
``ApproxEigenvector`` (Algorithm 8, Theorem 3.16)
    Produces a finitely supported vector :math:`x` with
    :math:`\|(A-zI)x\|\le\|x\|(E(n,z)+c_n+\delta)` from the ``DistSpec`` bound.

All routines take the outputs of the height-1 spectrum tower (``CompSpecUB``:
:math:`\hat\Gamma_{n_1}(A)` with :math:`E(n_1,\cdot)`) and of the essential-spectrum tower
(:func:`~spectralmethods.sci.ess_spec`) as inputs; they are computed on demand if not given.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import torch

from ..backend import to_numpy
from ..linalg import inertia_negative, ldl_negative_direction
from ..operators.base import Operator
from ..results import (
    DecisionResult,
    DiscreteSpectrumResult,
    EigenvectorResult,
    EssentialSpectrumResult,
    SpectrumResult,
)
from ._requirements import check_requirements, nested_call
from .distspec import DistSpec
from .essential import ess_spec
from .spectrum import comp_spec_ub

__all__ = [
    "cluster_points",
    "discrete_spec",
    "multiplicity",
    "disc_spec_empty",
    "approx_eigenvector",
]

EssSpecProvider = Callable[[int], EssentialSpectrumResult]


def cluster_points(points: np.ndarray, radii: np.ndarray) -> np.ndarray:
    r"""Equivalence classes of the relation ":math:`B_{E(z)}(z)\cap B_{E(w)}(w)\ne\emptyset`",
    closed under chaining (connected components). Returns a label per point."""
    if points.size == 0:
        return np.zeros(0, dtype=int)
    d = np.abs(points[:, None] - points[None, :])
    # closed balls; the small relative slack makes exactly touching balls (common, since the
    # points lie on a lattice) count as intersecting despite rounding
    slack = 1e-9 * (1.0 + np.abs(points[:, None]) + np.abs(points[None, :]))
    adj = sp.csr_array(d <= radii[:, None] + radii[None, :] + slack)
    _, labels = csgraph.connected_components(adj, directed=False)
    return labels


def _gamma_hat(A, n1, spectrum, spectrum_kwargs) -> SpectrumResult:
    if spectrum is not None:
        return spectrum
    return comp_spec_ub(A, n1, **spectrum_kwargs)


def _ess_provider(A, n1, essential, ess_kwargs) -> EssSpecProvider:
    if essential is None:
        cache: dict[int, EssentialSpectrumResult] = {}

        def provider(k: int) -> EssentialSpectrumResult:
            if k not in cache:
                cache[k] = ess_spec(A, n1, k, **ess_kwargs)
            return cache[k]

        return provider
    if isinstance(essential, EssentialSpectrumResult):
        return lambda k: essential
    if isinstance(essential, dict):
        return lambda k: essential[k]
    return essential


def _zeta(spec: SpectrumResult, ess: EssentialSpectrumResult, k: int) -> np.ndarray:
    """Indices of points z of the spectrum output with E(z) < dist(z, ess) - 1/k."""
    dist = ess.distance(spec.points)
    return np.nonzero(spec.errors < dist - 1.0 / k)[0]


def discrete_spec(
    A: Operator,
    n1: int,
    n2: int,
    *,
    spectrum: SpectrumResult | None = None,
    essential: EssentialSpectrumResult | dict | EssSpecProvider | None = None,
    max_k: int | None = None,
    multiplicities: bool = False,
    spectrum_kwargs: dict | None = None,
    ess_kwargs: dict | None = None,
) -> DiscreteSpectrumResult:
    r"""``DiscreteSpec`` (Algorithm 6): approximate :math:`\operatorname{cl}(\operatorname{Sp}_d(A))`.

    For :math:`k=n_2,\dots,n_1`:

    1. :math:`\zeta_{k,n_1}=\{z\in\hat\Gamma_{n_1}(A): E(n_1,z)<
       \operatorname{dist}(z,\tilde\Gamma_{k,n_1}(A))-1/k\}` (points certified to be away from
       the essential spectrum);
    2. group :math:`\zeta_{k,n_1}` into classes of chained overlapping error balls and keep, in
       each class, a point of minimal :math:`E(n_1,\cdot)`: this is :math:`\Phi_{k,n_1}`;
    3. return :math:`\Phi_{k,n_1}` for the smallest :math:`k` with
       :math:`\zeta_{k,n_1}\ne\emptyset`.

    If :math:`n_2>n_1` or no :math:`\zeta_{k,n_1}` is non-empty the paper outputs
    :math:`\{0\}`; we return an empty result with ``info["paper_output"] = [0]``.

    Parameters
    ----------
    A
        Bounded normal operator with known dispersion and resolvent control (warns unless
        boundedness and normality are established in ``A.facts``).
    n1, n2
        Tower indices.
    spectrum
        :math:`\hat\Gamma_{n_1}(A)` with errors (output of ``comp_spec_ub(A, n1, ...)``);
        computed with ``spectrum_kwargs`` if omitted.
    essential
        :math:`\tilde\Gamma_{k,n_1}(A)`: a single result (used for every ``k``), a dict
        ``k -> result`` or a callable ``k -> result``; computed with ``ess_kwargs`` (passed to
        :func:`~spectralmethods.sci.ess_spec`) if omitted.
    max_k
        Largest ``k`` tried (default ``n1``; the essential-spectrum tower becomes expensive
        quickly as ``k`` grows, so a small cap such as ``n2 + 2`` is often sensible).
    multiplicities
        Also run :func:`multiplicity` at each output point.
    """
    assumptions = check_requirements(A, "discrete_spec")
    spectrum_kwargs = dict(spectrum_kwargs or {})
    ess_kwargs = dict(ess_kwargs or {})
    if n2 > n1:
        return DiscreteSpectrumResult(
            np.zeros(0, complex), np.zeros(0), n1, n2,
            info={"paper_output": [0.0], "assumptions": assumptions},
        )
    with nested_call():
        spec = _gamma_hat(A, n1, spectrum, spectrum_kwargs)
    provider = _quiet(_ess_provider(A, n1, essential, ess_kwargs))
    k_hi = n1 if max_k is None else min(n1, max_k)
    for k in range(n2, k_hi + 1):
        ess = provider(k)
        idx = _zeta(spec, ess, k)
        if idx.size == 0:
            continue
        pts, errs = spec.points[idx], spec.errors[idx]
        labels = cluster_points(pts, errs)
        reps = [np.flatnonzero(labels == c)[np.argmin(errs[labels == c])]
                for c in np.unique(labels)]
        reps = np.asarray(reps, dtype=int)
        out = DiscreteSpectrumResult(
            pts[reps], errs[reps], n1, n2, essential=ess,
            info={"k": k, "zeta_size": int(idx.size), "spectrum": spec,
                  "assumptions": assumptions},
        )
        if multiplicities:
            with nested_call():
                out.multiplicities = np.array(
                    [multiplicity(A, n1, n2, z, error=e)
                     for z, e in zip(out.points, out.errors, strict=True)]
                )
        return out
    return DiscreteSpectrumResult(
        np.zeros(0, complex), np.zeros(0), n1, n2, essential=provider(n2),
        info={"paper_output": [0.0], "spectrum": spec, "assumptions": assumptions},
    )


def _quiet(provider: EssSpecProvider) -> EssSpecProvider:
    def wrapped(k: int) -> EssentialSpectrumResult:
        with nested_call():
            return provider(k)

    return wrapped


def _gram(A: Operator, n: int, z: complex) -> tuple[np.ndarray, np.ndarray]:
    fn = A.f(n)
    B = A.matrix(fn, n, device="cpu", dtype=torch.complex128) - z * torch.eye(
        fn, n, dtype=torch.complex128
    )
    B = to_numpy(B)
    return B, B.conj().T @ B


def multiplicity(
    A: Operator,
    n1: int,
    n2: int,
    z: complex,
    *,
    d: float | None = None,
    error: float | None = None,
    method: str = "ldl",
) -> int:
    r"""``Multiplicity(A, n1, n2, f(n1), z_{n1}, d_{n1})`` (Algorithm 6).

    Counts negative eigenvalues of

    .. math:: B = P_{n_1}(A-zI)^*P_{f(n_1)}(A-zI)P_{n_1} - (1/n_2 - d_{n_1})I

    (via :math:`LDL^*` and Sylvester's law of inertia) and returns
    :math:`h_{n_2,n_1}(A,z)=\min\{n_2,\#\}`. As :math:`z=z_{n_1}\to z_\star\in\operatorname{Sp}_d(A)`,
    :math:`\lim_{n_2}\lim_{n_1}h_{n_2,n_1}` is the multiplicity of :math:`z_\star`.

    Parameters
    ----------
    z
        Approximate eigenvalue (e.g. an output point of :func:`discrete_spec`).
    d
        The perturbation allowance :math:`d_{n_1}`. If omitted, the formula from the proof of
        Theorem 3.15 is used:
        :math:`d=(E+c)(E+2|z|+2k+c)` with :math:`E=E(n_1,z)` (``error``, computed if omitted),
        :math:`c=c_{n_1}` and :math:`k\ge\|P_{f(n_1)}AP_{n_1}\|`.
    method
        ``"ldl"`` (Lemma 6.8) or ``"eigh"``.
    """
    check_requirements(A, "multiplicity")
    z = complex(z)
    _, G = _gram(A, n1, z)
    if d is None:
        c = A.c(n1)
        if error is None:
            error = float(DistSpec(A, n1).error_bound(torch.tensor([z]))[0])
        fn = A.f(n1)
        k = float(torch.linalg.matrix_norm(A.matrix(fn, n1, device="cpu"), ord=2)) * (1 + 1e-12)
        d = (error + c) * (error + 2 * abs(z) + 2 * k + c)
    shift = 1.0 / n2 - d
    count = inertia_negative(G - shift * np.eye(G.shape[0]), method=method)
    return int(min(n2, count))


def disc_spec_empty(
    A: Operator,
    n1: int,
    n2: int,
    *,
    spectrum: SpectrumResult | None = None,
    essential: EssentialSpectrumResult | None = None,
    spectrum_kwargs: dict | None = None,
    ess_kwargs: dict | None = None,
) -> DecisionResult:
    r"""``DiscSpecEmpty`` (Algorithm 7): is :math:`\operatorname{Sp}_d(A)` non-empty?

    Returns "yes" (``True``) iff
    :math:`\zeta_{n_2,n_1}=\{z\in\hat\Gamma_{n_1}: E(n_1,z)<\operatorname{dist}(z,
    \tilde\Gamma_{n_2,n_1})-1/n_2\}` is non-empty. :math:`\Sigma_2^A` (Theorem 3.15): a "yes"
    for large ``n1`` certifies a discrete eigenvalue.
    """
    assumptions = check_requirements(A, "disc_spec_empty")
    with nested_call():
        spec = _gamma_hat(A, n1, spectrum, dict(spectrum_kwargs or {}))
        ess = (essential if essential is not None
               else ess_spec(A, n1, n2, **dict(ess_kwargs or {})))
    idx = _zeta(spec, ess, n2)
    return DecisionResult(
        bool(idx.size), {"zeta": spec.points[idx], "errors": spec.errors[idx], "essential": ess,
                         "assumptions": assumptions}
    )


def approx_eigenvector(
    A: Operator,
    n: int,
    z: complex,
    *,
    delta: float = 1e-8,
    error: float | None = None,
    method: str = "eigh",
) -> EigenvectorResult:
    r"""``ApproxEigenvector(A, n, f(n), z, E(n, z), delta)`` (Algorithm 8, Theorem 3.16).

    With :math:`\epsilon=(E(n,z)+\delta)^2` the Hermitian matrix
    :math:`B=P_n(A-zI)^*P_{f(n)}(A-zI)P_n-\epsilon I` is not positive semi-definite, and any
    :math:`x` with :math:`x^*Bx<0` satisfies :math:`\|P_{f(n)}(A-zI)x\|<\sqrt\epsilon\|x\|`,
    hence :math:`\|(A-zI)x\|\le\|x\|(E(n,z)+c_n+\delta)`.

    Parameters
    ----------
    method
        ``"ldl"``: the construction in the proof (a negative direction of the :math:`LDL^*`
        factorisation). ``"eigh"`` (default): the eigenvector of the smallest eigenvalue of
        :math:`B`, which also satisfies :math:`x^*Bx<0` and has the smallest residual.
    error
        :math:`E(n,z)`, an upper bound of :math:`\sigma_{\inf}(P_{f(n)}(A-zI)P_n)`
        (computed with ``DistSpec`` if omitted).

    Returns
    -------
    EigenvectorResult
        ``vector`` (length ``n``, unit norm), ``residual`` :math:`=\|P_{f(n)}(A-zI)x\|` and the
        guaranteed ``bound`` :math:`E+c_n+\delta`.
    """
    check_requirements(A, "approx_eigenvector")
    z = complex(z)
    B, G = _gram(A, n, z)
    if error is None:
        ds = DistSpec(A, n)
        error = float(ds(torch.tensor([z]))[0])
    eps = (error + delta) ** 2
    H = G - eps * np.eye(n)
    if method == "eigh":
        w, V = np.linalg.eigh(H)
        if w[0] >= 0:
            raise ValueError("E(n, z) is not an upper bound for the smallest singular value")
        x = V[:, 0]
    elif method == "ldl":
        x = ldl_negative_direction(H)
    else:
        raise ValueError("method must be 'eigh' or 'ldl'")
    x = x / np.linalg.norm(x)
    residual = float(np.linalg.norm(B @ x))
    return EigenvectorResult(
        vector=x,
        z=z,
        residual=residual,
        bound=float(error + A.c(n) + delta),
        info={"n": n, "f(n)": A.f(n), "method": method},
    )
