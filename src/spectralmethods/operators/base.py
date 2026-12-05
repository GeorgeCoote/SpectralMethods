r"""Abstract operators on :math:`\ell^2(\mathbb{N})` described by their matrix elements.

An operator :math:`A` with domain :math:`\mathcal{D}(A) \subset \ell^2(\mathbb{N})` is described
by its matrix elements :math:`A_{ij} = \langle A e_j, e_i\rangle` with respect to the canonical
basis :math:`\{e_j\}`. Indices in this package are **0-based**: ``A.matrix(m, n)`` returns the
:math:`m \times n` block :math:`P_m A P_n` with entries :math:`A_{ij}`, :math:`0\le i<m`,
:math:`0\le j<n`.

Besides matrix elements, the algorithms of Colbrook & Hansen (2022) need two further pieces of
information (their set :math:`\Lambda`):

**Bounded dispersion** (eq. (3.9) of the paper). A function :math:`f:\mathbb{N}\to\mathbb{N}`
with :math:`f(n)\ge n` and a null sequence :math:`c_n` such that

.. math::

    D_{f,n}(A) = \max\{\|(I-P_{f(n)})AP_n\|,\ \|(I-P_{f(n)})A^*P_n\|\} \le c_n .

For banded matrices with bandwidth :math:`b` one can take :math:`f(n)=n+b`, :math:`c_n=0`.
``dispersion`` is ``f`` and ``dispersion_bound`` is ``n -> c_n``.

**Resolvent control** (eq. (3.10)). A family :math:`g=\{g_m\}` of strictly increasing
continuous functions vanishing at zero with
:math:`g_m(\operatorname{dist}(z,\operatorname{Sp}(A))) \le \|R(z,A)\|^{-1}` for :math:`|z|\le m`.
For normal operators :math:`g_m(x)=x`. There is **no default**: the identity is used only for
operators known to be normal (declared with ``hermitian=True`` or ``normal=True``, or derived
from the structure; symmetry detected numerically does not count); otherwise a control must be
supplied, and algorithms that need one raise :class:`MissingResolventControl` if it is absent.
See :class:`ResolventControl`.

**Facts.** Properties that decide whether an algorithm's guarantees apply (self-adjointness,
normality, boundedness, semiboundedness, accuracy of the entries) are recorded on the operator
with their provenance (declared, derived or detected): see :attr:`Operator.facts`,
:meth:`Operator.declare` and :mod:`spectralmethods.operators.facts`.

Subclasses only need to implement :meth:`Operator.entries` (vectorised matrix elements) or,
for efficiency, override :meth:`Operator.block`.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from numbers import Number

import numpy as np
import scipy.sparse as sp
import torch

from ..backend import float64_evaluation, resolve, to_numpy
from .facts import (
    DECLARED,
    DERIVED,
    DETECTED,
    UNIT_ROUNDOFF,
    Facts,
    adjoint_facts,
    merge,
    scaled_facts,
    sum_facts,
    with_rounding,
    without,
)

__all__ = [
    "Operator",
    "FunctionOperator",
    "AdjointOperator",
    "SumOperator",
    "ScaledOperator",
    "IdentityOperator",
    "MissingResolventControl",
    "ResolventControl",
    "IdentityControl",
    "LinearControl",
    "FunctionControl",
    "Range",
]

#: A contiguous index range ``(start, stop)`` or a single ``stop`` (meaning ``(0, stop)``).
Range = int | tuple[int, int]


def _as_range(r: Range) -> tuple[int, int]:
    if isinstance(r, tuple):
        start, stop = int(r[0]), int(r[1])
    else:
        start, stop = 0, int(r)
    if start < 0 or stop < start:
        raise ValueError(f"invalid index range {r!r}")
    return start, stop


# ---------------------------------------------------------------------------------------------
# Resolvent control
# ---------------------------------------------------------------------------------------------


class ResolventControl(ABC):
    r"""A family :math:`g=\{g_m\}_{m\in\mathbb{N}}` controlling the resolvent, eq. (3.10).

    The defining property is

    .. math:: g_m(\operatorname{dist}(z,\operatorname{Sp}(A))) \le \|R(z,A)\|^{-1},
        \qquad |z|\le m,

    so that an upper bound :math:`y \ge \|R(z,A)\|^{-1}` yields the error bound
    :math:`\operatorname{dist}(z,\operatorname{Sp}(A)) \le g_m^{-1}(y)`. Each :math:`g_m` must be
    continuous, strictly increasing, vanish at zero and diverge at infinity.
    """

    @abstractmethod
    def __call__(self, m: int, x: torch.Tensor) -> torch.Tensor:
        """Evaluate :math:`g_m(x)` elementwise (``x`` is a real tensor)."""

    def inverse(self, m: int, y: torch.Tensor) -> torch.Tensor | None:
        """Exact inverse :math:`g_m^{-1}(y)` if available in closed form, else ``None``.

        When ``None`` is returned, :func:`spectralmethods.sci.comp_inv_g` falls back to the
        search routine ``CompInvg`` of the paper (eq. (6.3)).
        """
        return None


class MissingResolventControl(ValueError):
    """Raised when an algorithm needs resolvent control (eq. (3.10)) that was not supplied."""


class IdentityControl(ResolventControl):
    r""":math:`g_m(x) = x`. Valid for normal (in particular self-adjoint) and hyponormal operators,
    for which :math:`\|R(z,A)\|^{-1} = \operatorname{dist}(z, \operatorname{Sp}(A))`."""

    def __call__(self, m, x):
        return x

    def inverse(self, m, y):
        return y

    def __repr__(self) -> str:
        return "IdentityControl()"


class LinearControl(ResolventControl):
    r""":math:`g_m(x) = x/\kappa`.

    Valid for operators similar to a normal operator, :math:`A = SNS^{-1}`, with
    :math:`\kappa \ge \kappa(S)=\|S\|\|S^{-1}\|` (Remark 3.2 of the paper).
    """

    def __init__(self, kappa: float) -> None:
        if kappa < 1:
            raise ValueError("a condition number is always >= 1")
        self.kappa = float(kappa)

    def __call__(self, m, x):
        return x / self.kappa

    def inverse(self, m, y):
        return y * self.kappa

    def __repr__(self) -> str:
        return f"LinearControl(kappa={self.kappa})"


class FunctionControl(ResolventControl):
    """Resolvent control from a user callable ``g(m, x)`` (optionally with its inverse)."""

    def __init__(
        self,
        g: Callable[[int, torch.Tensor], torch.Tensor],
        inverse: Callable[[int, torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self._g = g
        self._inv = inverse

    def __call__(self, m, x):
        return self._g(m, x)

    def inverse(self, m, y):
        return None if self._inv is None else self._inv(m, y)


def _scaled_control(g: ResolventControl | None, alpha: complex) -> ResolventControl | None:
    r"""Resolvent control of :math:`\alpha A` from that of :math:`A`.

    For :math:`|z|\le m`, :math:`\|R(z,\alpha A)\|^{-1}=|\alpha|\,\|R(z/\alpha,A)\|^{-1}` and
    :math:`|z/\alpha|\le\lceil m/|\alpha|\rceil`, so
    :math:`g'_m(x)=|\alpha|\,g_{\lceil m/|\alpha|\rceil}(x/|\alpha|)` is valid for
    :math:`\alpha A`.
    """
    a = abs(alpha)
    if g is None or a == 0:
        return None
    if isinstance(g, (IdentityControl, LinearControl)):
        return g  # both are invariant under scaling

    def m_of(m: int) -> int:
        return max(1, math.ceil(m / a))

    def g_new(m, x):
        return a * g(m_of(m), x / a)

    def inv_new(m, y):
        inv = g.inverse(m_of(m), y / a)
        return None if inv is None else a * inv

    return FunctionControl(g_new, inv_new)


def _shifted_control(g: ResolventControl | None, c: complex) -> ResolventControl | None:
    r"""Resolvent control of :math:`A+cI` from that of :math:`A`.

    :math:`\|R(z,A+c)\|=\|R(z-c,A)\|`, :math:`\operatorname{dist}(z,\operatorname{Sp}(A+c))
    =\operatorname{dist}(z-c,\operatorname{Sp}(A))` and :math:`|z-c|\le m+\lceil|c|\rceil` for
    :math:`|z|\le m`, so :math:`g'_m=g_{m+\lceil|c|\rceil}` is valid for :math:`A+cI`.
    """
    if g is None:
        return None
    k = math.ceil(abs(c))
    if k == 0 or isinstance(g, (IdentityControl, LinearControl)):
        return g  # independent of m

    return FunctionControl(lambda m, x: g(m + k, x), lambda m, y: g.inverse(m + k, y))


# ---------------------------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------------------------


class Operator(ABC):
    r"""Base class for (possibly unbounded) operators on :math:`\ell^2(\mathbb{N})`.

    Parameters
    ----------
    dispersion
        The function :math:`f` in eq. (3.9), mapping ``n`` to an integer ``f(n) >= n``. Rows with
        index ``>= f(n)`` of the first ``n`` columns of :math:`A` and :math:`A^*` are (up to
        ``dispersion_bound(n)``) negligible. ``None`` means "unknown"; algorithms that need it
        will raise.
    dispersion_bound
        The null sequence :math:`c_n` with :math:`D_{f,n}(A)\le c_n`. Defaults to ``0`` (exact
        sparsity, e.g. banded matrices).
    resolvent_control
        The family :math:`\{g_m\}` of eq. (3.10). There is no default: if omitted, the control
        is :class:`IdentityControl` when the operator is known to be normal (declared with
        ``hermitian=True`` or ``normal=True``, or derived; see :attr:`facts`), is carried over
        from the components of ``A + c``, ``alpha * A`` and ``A.H``, and is *unknown*
        otherwise, in which case the algorithms that need it (spectra with error bounds,
        ``DistSpec.error_bound``, certification) raise :class:`MissingResolventControl`.
        Pseudospectra never need it. **Supplying an incorrect control invalidates error bounds
        for the spectrum.**
    hermitian
        Declare the operator self-adjoint (shorthand for ``self_adjoint=True``), which implies
        :class:`IdentityControl`. Symmetry detected numerically (``hermitian=None`` in
        :class:`~spectralmethods.pde.HermiteOperator` and
        :class:`~spectralmethods.operators.MatrixOperator`) is recorded as *detected* and
        implies nothing.
    name
        Optional human-readable label used in plots and ``repr``.
    **facts
        Further facts to declare (``normal``, ``bounded``, ``norm_bound``, ``bounded_below``,
        ``lower_bound``, ``entry_error``, ``symmetric``, ``self_adjoint``); see
        :meth:`declare` and :mod:`spectralmethods.operators.facts`.
    """

    def __init__(
        self,
        *,
        dispersion: Callable[[int], int] | None = None,
        dispersion_bound: Callable[[int], float] | None = None,
        resolvent_control: ResolventControl | None = None,
        hermitian: bool = False,
        name: str | None = None,
        **facts,
    ) -> None:
        self._dispersion = dispersion
        self._dispersion_bound = dispersion_bound
        self._resolvent_control = resolvent_control
        self._declared = Facts()
        self._detected_symmetric = False
        self.name = name
        if hermitian:
            facts.setdefault("self_adjoint", True)
        self.declare(**facts)

    # -- information in Lambda ---------------------------------------------------------------

    @property
    def has_dispersion(self) -> bool:
        """``True`` if a dispersion function ``f`` is known."""
        return self._dispersion is not None

    def f(self, n: int) -> int:
        """Dispersion function :math:`f(n)\\ge n` of eq. (3.9)."""
        if self._dispersion is None:
            raise ValueError(
                f"{self!r} has no known dispersion function f(n); pass dispersion=... "
                "when constructing the operator"
            )
        fn = int(self._dispersion(int(n)))
        if fn < n:
            raise ValueError(f"dispersion function returned f({n}) = {fn} < {n}")
        return fn

    def c(self, n: int) -> float:
        """Dispersion bound :math:`c_n \\ge D_{f,n}(A)` (0 if not specified)."""
        return 0.0 if self._dispersion_bound is None else float(self._dispersion_bound(int(n)))

    # -- facts -------------------------------------------------------------------------------

    @property
    def facts(self) -> Facts:
        """Everything established about the operator: declared facts, facts that follow from
        its structure or its components, and their implications
        (:mod:`spectralmethods.operators.facts`). Recomputed on access, so a fact declared
        later on a component is seen by the operators built from it."""
        parts = [self._structural_facts(), self._declared]
        if self._detected_symmetric:
            parts.append(Facts.make(DETECTED, symmetric=True))
        return merge(*parts)

    def declare(self, **facts) -> Operator:
        """Declare facts about the operator and return it, so that calls can be chained.

        Accepts the names in :data:`~spectralmethods.operators.facts.FACT_NAMES`, e.g.
        ``A.declare(normal=True, norm_bound=2.0)``. Passing ``False`` or ``None`` withdraws an
        earlier declaration (facts that follow from the structure remain). **Declaring a fact
        that does not hold invalidates the guarantees that depend on it.**
        """
        retract = [k for k, v in facts.items() if v is None or v is False]
        new = Facts.make(DECLARED, **facts)
        kept = without(self._declared, *retract, *new.established())
        values = {k: getattr(kept, k) for k in kept.established()}
        values.update({k: getattr(new, k) for k in new.established()})
        self._declared = Facts(**values, sources=dict.fromkeys(values, DECLARED))
        return self

    def _structural_facts(self) -> Facts:
        """Facts that follow from the operator's structure (override in subclasses)."""
        return Facts()

    def _detect_symmetric(self, value: bool) -> None:
        """Record symmetry found by a numerical check on a truncation (not a declaration).

        It is used for computational shortcuts and to restrict searches to the real line, but
        certifies nothing: matrix symmetry does not imply self-adjointness.
        """
        self._detected_symmetric = bool(value)

    @property
    def hermitian(self) -> bool:
        """Whether the matrix is Hermitian (declared, derived or detected numerically).

        This decides computational shortcuts only. Whether self-adjointness is *established*
        is ``A.facts.self_adjoint``. Setting ``A.hermitian = True`` declares self-adjointness;
        ``False`` withdraws declared symmetry/self-adjointness and any detected symmetry.
        """
        return self.facts.symmetric

    @hermitian.setter
    def hermitian(self, value: bool) -> None:
        if value:
            self.declare(self_adjoint=True)
        else:
            self.declare(self_adjoint=False, symmetric=False)
            self._detected_symmetric = False

    # -- resolvent control -------------------------------------------------------------------

    def _structural_control(self) -> ResolventControl | None:
        """Resolvent control carried over from components (override in composites)."""
        return None

    def _control_or_none(self) -> ResolventControl | None:
        if self._resolvent_control is not None:
            return self._resolvent_control
        if self.facts.normal:
            return IdentityControl()
        return self._structural_control()

    @property
    def has_resolvent_control(self) -> bool:
        """``True`` if resolvent control is known (supplied, implied by normality, or carried
        over from components)."""
        return self._control_or_none() is not None

    @property
    def resolvent_control(self) -> ResolventControl:
        r"""The family :math:`\{g_m\}` of eq. (3.10).

        Raises :class:`MissingResolventControl` if none was supplied and none follows from the
        established facts (symmetry detected numerically does not count).
        """
        g = self._control_or_none()
        if g is None:
            detected = (
                " Self-adjointness was only detected from matrix symmetry, which does not "
                "certify it: pass hermitian=True (or call A.declare(self_adjoint=True)) if "
                "the operator is self-adjoint."
                if self.hermitian
                else ""
            )
            raise MissingResolventControl(
                f"{self!r} has no resolvent control. Error bounds for the spectrum need g_m "
                "with g_m(dist(z, Sp(A))) <= ||R(z, A)||^{-1} for |z| <= m (eq. (3.10)): "
                "declare A normal if it is (A.declare(normal=True) implies g_m(x) = x), or "
                "pass resolvent_control=... (e.g. IdentityControl() if A is hyponormal, "
                "LinearControl(kappa) if it is similar to a normal operator with condition "
                "number <= kappa), or use pseudo_spec_ub, which needs none." + detected
            )
        return g

    @resolvent_control.setter
    def resolvent_control(self, g: ResolventControl | None) -> None:
        self._resolvent_control = g

    def g(self, m: int, x: torch.Tensor) -> torch.Tensor:
        """Shorthand for ``self.resolvent_control(m, x)``."""
        return self.resolvent_control(m, x)

    # -- matrix elements ---------------------------------------------------------------------

    @abstractmethod
    def entries(self, i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
        r"""Matrix elements :math:`A_{ij}=\langle Ae_j,e_i\rangle` for broadcastable integer
        index tensors ``i`` and ``j`` (0-based). Must return a tensor of the broadcast shape."""

    def block(
        self,
        rows: Range,
        cols: Range,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Dense block of matrix elements with rows ``rows`` and columns ``cols``.

        ``rows``/``cols`` are either an integer ``m`` (meaning ``range(0, m)``) or a tuple
        ``(start, stop)``. Override in subclasses for structured operators.
        """
        device, dtype = resolve(device, dtype)
        r0, r1 = _as_range(rows)
        c0, c1 = _as_range(cols)
        i = torch.arange(r0, r1, device=device)[:, None]
        j = torch.arange(c0, c1, device=device)[None, :]
        out = self.entries(i, j)
        out = torch.as_tensor(out, device=device)
        return torch.broadcast_to(out, (r1 - r0, c1 - c0)).to(dtype)

    def matrix(
        self,
        m: int,
        n: int | None = None,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        r"""The :math:`m\times n` truncation :math:`P_mAP_n` as a dense tensor (``n=m`` default)."""
        return self.block(m, m if n is None else n, device=device, dtype=dtype)

    def sparse_block(self, rows: Range, cols: Range) -> sp.csr_array:
        """Block of matrix elements as a :class:`scipy.sparse.csr_array` (complex128, CPU).

        The default implementation densifies; banded operators override this.
        """
        return sp.csr_array(to_numpy(self.block(rows, cols, device="cpu", dtype=torch.complex128)))

    def rectangular_truncation(
        self, n: int, *, device=None, dtype=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Return the pair :math:`(P_{f(n)}AP_n,\ P_{f(n)}A^*P_n)` used by ``DistSpec``.

        The second matrix is computed as :math:`(P_nAP_{f(n)})^*`.
        """
        fn = self.f(n)
        A = self.block(fn, n, device=device, dtype=dtype)
        if self.hermitian:
            return A, A
        Astar = self.block(n, fn, device=device, dtype=dtype).mH
        return A, Astar

    # -- algebra -------------------------------------------------------------------------------

    @property
    def H(self) -> Operator:
        """The adjoint operator :math:`A^*` (matrix elements :math:`\\overline{A_{ji}}`)."""
        return self if self.hermitian else AdjointOperator(self)

    def __add__(self, other: Operator | Number) -> Operator:
        if isinstance(other, Number):
            return SumOperator(self, ScaledOperator(other, IdentityOperator()))
        return SumOperator(self, other)

    __radd__ = __add__

    def __neg__(self) -> Operator:
        return ScaledOperator(-1.0, self)

    def __sub__(self, other: Operator | Number) -> Operator:
        return self + (-other)

    def __rsub__(self, other: Operator | Number) -> Operator:
        return (-self) + other

    def __mul__(self, alpha: Number) -> Operator:
        if not isinstance(alpha, Number):
            return NotImplemented
        return ScaledOperator(alpha, self)

    __rmul__ = __mul__

    def __truediv__(self, alpha: Number) -> Operator:
        return ScaledOperator(1.0 / alpha, self)

    def __repr__(self) -> str:
        label = f" {self.name!r}" if self.name else ""
        return f"<{type(self).__name__}{label}>"

    # -- conveniences --------------------------------------------------------------------------

    def finite_section_eigenvalues(self, n: int) -> np.ndarray:
        """Eigenvalues of the square truncation :math:`P_nAP_n` (the *finite section method*).

        Provided for comparison only: finite section can miss spectrum and produce spectral
        pollution, and comes with no error control.
        """
        M = self.matrix(n, device="cpu")
        if self.hermitian:
            return to_numpy(torch.linalg.eigvalsh(M)).astype(complex)
        return to_numpy(torch.linalg.eigvals(M))


class FunctionOperator(Operator):
    r"""Operator defined by a vectorised function of the indices.

    Parameters
    ----------
    entries
        ``entries(i, j)`` returning :math:`A_{ij}` for broadcastable integer tensors (0-based),
        evaluated with ``float64`` as torch's default dtype.
    **kwargs
        Passed to :class:`Operator` (``dispersion``, ``dispersion_bound``, facts, ...).

    Examples
    --------
    The unilateral shift :math:`e_j\mapsto e_{j+1}` with :math:`f(n)=n+1`:

    >>> S = FunctionOperator(lambda i, j: (i == j + 1).double(), dispersion=lambda n: n + 1)
    >>> S.matrix(3).real
    tensor([[0., 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.]], dtype=torch.float64)
    """

    def __init__(self, entries: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], **kwargs):
        super().__init__(**kwargs)
        self._entries = entries

    def entries(self, i, j):
        with float64_evaluation():  # so that e.g. 1.0 / (i + j + 1) is not computed in float32
            return torch.as_tensor(self._entries(i, j))


class AdjointOperator(Operator):
    """The adjoint :math:`A^*`, with matrix elements :math:`\\overline{A_{ji}}`.

    It has the same facts and the same resolvent control as :math:`A`
    (:math:`\\|R(\\bar z,A^*)\\|=\\|R(z,A)\\|` and
    :math:`\\operatorname{Sp}(A^*)=\\overline{\\operatorname{Sp}(A)}`).
    """

    def __init__(self, A: Operator) -> None:
        super().__init__(
            dispersion=A._dispersion,
            dispersion_bound=A._dispersion_bound,
            name=f"{A.name}*" if A.name else None,
        )
        self.A = A

    def _structural_facts(self) -> Facts:
        return adjoint_facts(self.A.facts)

    def _structural_control(self) -> ResolventControl | None:
        return self.A._control_or_none()

    def entries(self, i, j):
        return torch.as_tensor(self.A.entries(j, i)).conj()

    def block(self, rows, cols, *, device=None, dtype=None):
        return self.A.block(cols, rows, device=device, dtype=dtype).mH

    @property
    def H(self) -> Operator:
        return self.A


class IdentityOperator(Operator):
    """The identity operator, :math:`f(n)=n`."""

    def __init__(self) -> None:
        super().__init__(dispersion=lambda n: n, name="I")

    def _structural_facts(self) -> Facts:
        return Facts.make(DERIVED, self_adjoint=True, norm_bound=1.0, lower_bound=1.0,
                          entry_error=0.0)

    def entries(self, i, j):
        return (i == j).to(torch.float64)

    def block(self, rows, cols, *, device=None, dtype=None):
        device, dtype = resolve(device, dtype)
        r0, r1 = _as_range(rows)
        c0, c1 = _as_range(cols)
        out = torch.zeros(r1 - r0, c1 - c0, device=device, dtype=dtype)
        lo, hi = max(r0, c0), min(r1, c1)
        if hi > lo:
            k = torch.arange(lo, hi, device=device)
            out[k - r0, k - c0] = 1
        return out


def _combine_f(*ops: Operator) -> Callable[[int], int] | None:
    if any(op._dispersion is None for op in ops):
        return None
    return lambda n: max(op.f(n) for op in ops)


def _max_entry(op: Operator) -> Callable[[int], float]:
    """``N -> max |computed A_ij|`` over ``i, j < N`` (evaluated on demand)."""

    def m(N: int) -> float:
        if N <= 0:
            return 0.0
        data = op.sparse_block(N, N).data
        return float(np.abs(data).max()) if data.size else 0.0

    return m


def _identity_multiple(op: Operator) -> complex | None:
    """``c`` if ``op`` is (structurally) ``c * I``, else ``None``."""
    if isinstance(op, IdentityOperator):
        return 1.0
    if isinstance(op, ScaledOperator):
        inner = _identity_multiple(op.A)
        return None if inner is None else op.alpha * inner
    return None


class SumOperator(Operator):
    r""":math:`A+B`. Dispersion :math:`f=\max(f_A,f_B)`, bound :math:`c_n^A+c_n^B`.

    Facts follow the rules of :mod:`spectralmethods.operators.facts`; in particular the sum is
    self-adjoint only if both terms are and one of them is bounded. Resolvent control is not
    inherited (a sum of normal operators need not be normal) unless the sum is known to be
    normal, or one term is a scalar multiple :math:`cI` of the identity (as in ``A + c``), in
    which case it is shifted (:math:`g'_m=g_{m+\lceil|c|\rceil}`). Otherwise set
    ``resolvent_control`` on the result if one is known.
    """

    def __init__(self, A: Operator, B: Operator) -> None:
        super().__init__(
            dispersion=_combine_f(A, B),
            dispersion_bound=lambda n: A.c(n) + B.c(n),
        )
        self.A, self.B = A, B

    def _structural_facts(self) -> Facts:
        f = sum_facts(
            self.A.facts,
            self.B.facts,
            a_scalar=_identity_multiple(self.A) is not None,
            b_scalar=_identity_multiple(self.B) is not None,
        )
        return with_rounding(f, 2 * UNIT_ROUNDOFF, _max_entry(self))  # fl(a + b)

    def _structural_control(self) -> ResolventControl | None:
        if (c := _identity_multiple(self.B)) is not None:
            return _shifted_control(self.A._control_or_none(), c)
        if (c := _identity_multiple(self.A)) is not None:
            return _shifted_control(self.B._control_or_none(), c)
        return None

    def entries(self, i, j):
        return torch.as_tensor(self.A.entries(i, j)) + torch.as_tensor(self.B.entries(i, j))

    def block(self, rows, cols, *, device=None, dtype=None):
        return self.A.block(rows, cols, device=device, dtype=dtype) + self.B.block(
            rows, cols, device=device, dtype=dtype
        )

    def sparse_block(self, rows, cols):
        return (self.A.sparse_block(rows, cols) + self.B.sparse_block(rows, cols)).tocsr()


class ScaledOperator(Operator):
    r""":math:`\alpha A` for a scalar :math:`\alpha`."""

    def __init__(self, alpha: Number, A: Operator) -> None:
        alpha = complex(alpha)
        super().__init__(
            dispersion=A._dispersion,
            dispersion_bound=lambda n: abs(alpha) * A.c(n),
        )
        self.alpha = alpha.real if alpha.imag == 0 else alpha
        self.A = A

    def _structural_facts(self) -> Facts:
        f = scaled_facts(self.A.facts, self.alpha)
        if self.alpha == 0:
            return f  # exact zeros
        return with_rounding(f, 4 * UNIT_ROUNDOFF, _max_entry(self))  # fl(alpha * a)

    def _structural_control(self) -> ResolventControl | None:
        return _scaled_control(self.A._control_or_none(), self.alpha)

    def entries(self, i, j):
        return self.alpha * torch.as_tensor(self.A.entries(i, j))

    def block(self, rows, cols, *, device=None, dtype=None):
        return self.alpha * self.A.block(rows, cols, device=device, dtype=dtype)

    def sparse_block(self, rows, cols):
        return (self.alpha * self.A.sparse_block(rows, cols)).tocsr()
