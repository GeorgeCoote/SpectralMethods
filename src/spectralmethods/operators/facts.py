r"""Mathematical facts about an operator, and where they come from.

The algorithms of Colbrook & Hansen (2022) carry guarantees for *classes* of operators
(self-adjoint, normal, bounded, bounded below, ...). This module records which of these
properties are known for an operator, so that routines can check their hypotheses instead of
taking them on trust from function arguments.

Each fact is *established* (known to hold) or not; nothing records that a property fails.
Every established fact has a provenance:

``"declared"``
    stated by the user, or by a constructor that knows it mathematically (for instance
    ``hermitian=True``, or :meth:`Operator.declare <spectralmethods.operators.Operator.declare>`);
``"derived"``
    follows from the operator's structure, from the facts of its components (sums, scalar
    multiples, adjoints) or from other established facts, by the rules below;
``"detected"``
    found by a numerical check on a finite truncation. Only ``symmetric`` can be detected,
    and a detected fact never certifies anything: matrix symmetry does not imply
    self-adjointness (:math:`-d^2/dx^2-x^4` has a symmetric matrix but is not essentially
    self-adjoint), and no property of the infinite operator can be read off finitely many
    entries in general.

Facts
-----
``symmetric``
    The matrix is Hermitian, :math:`A_{ij}=\overline{A_{ji}}` (:math:`A\subset A^*`). Used for
    computational shortcuts; it may be detected.
``self_adjoint``
    :math:`A` (the closure of its restriction to finitely supported vectors) is self-adjoint.
``normal``
    :math:`A^*A=AA^*`. Implies the identity resolvent control.
``bounded``, ``norm_bound``
    :math:`A` is bounded, and :math:`\|A\|\le` ``norm_bound`` if known.
``bounded_below``, ``lower_bound``
    :math:`\langle Ax,x\rangle\ge\beta\|x\|^2` for some :math:`\beta`, and
    :math:`\beta=` ``lower_bound`` if known (meaningful for symmetric operators).
``entry_error``
    A function :math:`N\mapsto e_N` with :math:`|\tilde A_{ij}-A_{ij}|\le e_N` for all
    :math:`i,j<N`, where :math:`\tilde A_{ij}` is the matrix element as computed (by
    :meth:`~spectralmethods.operators.Operator.sparse_block`, in double precision) and
    :math:`A_{ij}` the true one. It is ``0`` when the entries are exactly the specified
    numbers. Indexing by the block size :math:`N` (rather than by :math:`n`) lets one bound
    cover both :math:`P_{f(n)}AP_n` and :math:`P_nAP_{f(n)}`, which lie in the
    :math:`f(n)\times f(n)` block.

Implications (applied to every operator)
----------------------------------------
* self-adjoint :math:`\Rightarrow` symmetric and normal;
* a norm bound :math:`\Rightarrow` bounded; a lower bound :math:`\Rightarrow` bounded below;
* bounded and (non-detected) symmetric :math:`\Rightarrow` self-adjoint;
* self-adjoint and bounded :math:`\Rightarrow` bounded below, with
  :math:`\beta\ge-\|A\|` when a norm bound is known.

Composition rules
-----------------
:math:`A+B`
    symmetric if both are; **self-adjoint only if both are and one is bounded** (Kato-Rellich
    with relative bound 0; the sum of two unbounded self-adjoint operators need not be
    essentially self-adjoint, e.g. :math:`-d^2/dx^2` and :math:`-x^4`); normal if one term is
    :math:`cI` and the other is normal; bounded with :math:`\|A\|+\|B\|`; bounded below with
    :math:`\beta_A+\beta_B`; entry error :math:`e^A_N+e^B_N+2u\max_{i,j<N}|\tilde A_{ij}+
    \tilde B_{ij}|`.
:math:`\alpha A`
    symmetric/self-adjoint if :math:`\alpha` is real; normal if :math:`A` is; norm bound
    :math:`|\alpha|\|A\|`; lower bound :math:`\alpha\beta` for :math:`\alpha>0`; entry error
    :math:`|\alpha|e_N+4u\max_{i,j<N}|\alpha\tilde A_{ij}|` (exact zeros for :math:`\alpha=0`).
:math:`A^*`
    the same facts as :math:`A`.

The last terms of the entry errors account for the rounding incurred in forming the entries
of a composite, with :math:`u=2^{-53}` the unit roundoff: a computed sum is
:math:`\mathrm{fl}(a+b)=(a+b)(1+\delta)` with :math:`|\delta|\le u`, a complex product has
relative error at most :math:`\sqrt2\gamma_2\approx2.83u` (Higham, *Accuracy and Stability of
Numerical Algorithms*, Lemma 3.5), and :math:`|a+b|\le|\mathrm{fl}(a+b)|/(1-u)`; the
constants 2 and 4 leave room for these factors. The maximum is taken over the computed block,
which is evaluated only when the bound is requested.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from numbers import Real

__all__ = [
    "Facts",
    "AssumptionWarning",
    "DECLARED",
    "DERIVED",
    "DETECTED",
    "FACT_NAMES",
    "UNIT_ROUNDOFF",
]

DECLARED = "declared"
DERIVED = "derived"
DETECTED = "detected"
_RANK = {DECLARED: 2, DERIVED: 1, DETECTED: 0}

#: Function ``N -> e_N`` bounding the errors of the computed entries ``A_ij``, ``i, j < N``.
EntryError = Callable[[int], float]

#: Unit roundoff of IEEE double precision.
UNIT_ROUNDOFF = 2.0**-53

_FLAGS = ("symmetric", "self_adjoint", "normal", "bounded", "bounded_below")
_NUMBERS = ("norm_bound", "lower_bound", "entry_error")
#: Names accepted by :meth:`Operator.declare <spectralmethods.operators.Operator.declare>`.
FACT_NAMES = _FLAGS + _NUMBERS


class AssumptionWarning(UserWarning):
    """A routine ran on an operator for which the hypotheses behind its guarantee (convergence
    of the tower, or validity of its error bounds) are not established. The result is computed
    as usual but carries no guarantee."""


class _ConstantError:
    """Picklable constant entry-error function with a readable repr."""

    def __init__(self, value: float) -> None:
        self.value = float(value)

    def __call__(self, n: int) -> float:
        return self.value

    def __repr__(self) -> str:
        return f"{self.value:g}"


class _CombinedError:
    """Entry-error function of a composite, with a readable repr."""

    def __init__(self, fn: EntryError, text: str) -> None:
        self.fn, self.text = fn, text

    def __call__(self, n: int) -> float:
        return float(self.fn(n))

    def __repr__(self) -> str:
        return self.text


def _add_errors(ea: EntryError, eb: EntryError) -> EntryError:
    if isinstance(ea, _ConstantError) and isinstance(eb, _ConstantError):
        return _ConstantError(ea.value + eb.value)
    return _CombinedError(lambda n: ea(n) + eb(n), f"({ea!r}) + ({eb!r})")


def _scale_error(e: EntryError, a: float) -> EntryError:
    if isinstance(e, _ConstantError):
        return _ConstantError(a * e.value)
    return _CombinedError(lambda n: a * e(n), f"{a:g} * ({e!r})")


def _as_entry_error(e) -> EntryError:
    if callable(e):
        return e
    if not isinstance(e, Real) or e < 0:
        raise ValueError(f"entry_error must be a non-negative number or a callable, not {e!r}")
    return _ConstantError(e)


@dataclass(frozen=True)
class Facts:
    """Established facts about an operator and their provenance (see the module docstring).

    Flags are ``True`` when established and ``False`` when unknown; numbers are ``None`` when
    unknown. ``sources`` maps each established fact to ``"declared"``, ``"derived"`` or
    ``"detected"``.
    """

    symmetric: bool = False
    self_adjoint: bool = False
    normal: bool = False
    bounded: bool = False
    norm_bound: float | None = None
    bounded_below: bool = False
    lower_bound: float | None = None
    entry_error: EntryError | None = None
    sources: Mapping[str, str] = field(default_factory=dict, compare=False)

    # -- construction ----------------------------------------------------------------------

    @classmethod
    def make(cls, source: str = DECLARED, **facts) -> Facts:
        """Validated facts, all with the given provenance. ``False``/``None`` values are
        ignored (they mean "not known", never "known to fail")."""
        unknown = set(facts) - set(FACT_NAMES)
        if unknown:
            raise TypeError(
                f"unknown operator fact(s) {sorted(unknown)}; valid names: {list(FACT_NAMES)}"
            )
        if source == DETECTED and any(facts.get(k) for k in FACT_NAMES if k != "symmetric"):
            raise ValueError("only 'symmetric' can be detected numerically")
        values: dict = {}
        for k, v in facts.items():
            if v is None or v is False:
                continue
            if k in _FLAGS:
                if v is not True:
                    raise TypeError(f"{k} must be True, False or None, not {v!r}")
                values[k] = True
            elif k == "entry_error":
                values[k] = _as_entry_error(v)
            else:
                if not isinstance(v, Real):
                    raise TypeError(f"{k} must be a real number, not {v!r}")
                if k == "norm_bound" and v < 0:
                    raise ValueError("norm_bound must be non-negative")
                values[k] = float(v)
        return cls(**values, sources={k: source for k in values})

    # -- queries ---------------------------------------------------------------------------

    def has(self, name: str) -> bool:
        """``True`` if the fact ``name`` is established (with any provenance)."""
        v = getattr(self, name)
        return v is not None and v is not False

    def certified(self, name: str) -> bool:
        """``True`` if the fact is established and was not merely detected numerically."""
        return self.has(name) and self.sources.get(name) != DETECTED

    def source(self, name: str) -> str | None:
        """Provenance of an established fact (``None`` if it is not established)."""
        return self.sources.get(name) if self.has(name) else None

    def entry_error_at(self, size: int) -> float | None:
        """:math:`e_N` for the block size ``N = size``, or ``None`` if the entry accuracy is
        unknown."""
        return None if self.entry_error is None else float(self.entry_error(int(size)))

    def established(self) -> dict[str, str]:
        """``{name: provenance}`` for every established fact."""
        return {k: self.sources.get(k, DERIVED) for k in FACT_NAMES if self.has(k)}

    def __repr__(self) -> str:
        parts = []
        for k, src in self.established().items():
            v = getattr(self, k)
            parts.append(f"{k} [{src}]" if v is True else f"{k}={v!r} [{src}]")
        return f"Facts({', '.join(parts)})"


# ---------------------------------------------------------------------------------------------
# Combination rules (internal)
# ---------------------------------------------------------------------------------------------


class _Builder:
    """Mutable accumulator of facts that keeps the best provenance / tightest bound."""

    def __init__(self, base: Facts | None = None) -> None:
        self.values: dict = {}
        self.sources: dict[str, str] = {}
        if base is not None:
            self.merge(base)

    def has(self, k: str) -> bool:
        return k in self.values

    def certified(self, k: str) -> bool:
        return k in self.values and self.sources[k] != DETECTED

    def add(self, k: str, v=True, src: str = DERIVED) -> bool:
        """Record a fact; returns ``True`` if anything changed."""
        if v is None or v is False:
            return False
        if k not in self.values:
            self.values[k], self.sources[k] = v, src
            return True
        old = self.values[k]
        if k == "norm_bound" and v < old or k == "lower_bound" and v > old:
            self.values[k], self.sources[k] = v, src
            return True
        if k == "entry_error" and src == DECLARED and self.sources[k] != DECLARED:
            self.values[k], self.sources[k] = v, src  # a declaration replaces a derivation
            return True
        if _RANK[src] > _RANK[self.sources[k]] and (k in _FLAGS or v == old):
            self.sources[k] = src
            return True
        return False

    def merge(self, f: Facts) -> _Builder:
        for k, src in f.established().items():
            self.add(k, getattr(f, k), src)
        return self

    def close(self) -> Facts:
        """Apply the implications of the module docstring until nothing changes."""
        for _ in range(4):
            changed = False
            if self.has("self_adjoint"):
                changed |= self.add("symmetric") | self.add("normal")
            if self.has("norm_bound"):
                changed |= self.add("bounded")
            if self.has("lower_bound"):
                changed |= self.add("bounded_below")
            if self.has("bounded") and self.certified("symmetric"):
                changed |= self.add("self_adjoint")
            if self.has("self_adjoint") and self.has("bounded"):
                changed |= self.add("bounded_below")
                if self.has("norm_bound"):
                    changed |= self.add("lower_bound", -self.values["norm_bound"])
            if not changed:
                break
        return Facts(**self.values, sources=dict(self.sources))


def closure(f: Facts) -> Facts:
    """``f`` together with everything it implies."""
    return _Builder(f).close()


def merge(*facts: Facts) -> Facts:
    """Union of several sets of facts about the *same* operator, closed under implication."""
    b = _Builder()
    for f in facts:
        b.merge(f)
    return b.close()


def _weakest(*srcs: str) -> str:
    return DETECTED if DETECTED in srcs else DERIVED


def sum_facts(a: Facts, b: Facts, *, a_scalar: bool = False, b_scalar: bool = False) -> Facts:
    """Facts of :math:`A+B` from those of :math:`A` and :math:`B`. ``a_scalar``/``b_scalar``
    say that the term is (structurally) a multiple of the identity."""
    out = _Builder()
    if a.symmetric and b.symmetric:
        out.add("symmetric", src=_weakest(a.sources["symmetric"], b.sources["symmetric"]))
    if a.self_adjoint and b.self_adjoint and (a.bounded or b.bounded):
        out.add("self_adjoint")  # Kato-Rellich: a bounded perturbation keeps self-adjointness
    if (a_scalar and b.normal) or (b_scalar and a.normal):
        out.add("normal")
    if a.bounded and b.bounded:
        out.add("bounded")
        if a.norm_bound is not None and b.norm_bound is not None:
            out.add("norm_bound", a.norm_bound + b.norm_bound)
    if a.bounded_below and b.bounded_below:
        out.add("bounded_below")
        if a.lower_bound is not None and b.lower_bound is not None:
            out.add("lower_bound", a.lower_bound + b.lower_bound)
    if a.entry_error is not None and b.entry_error is not None:
        out.add("entry_error", _add_errors(a.entry_error, b.entry_error))
    return out.close()


def scaled_facts(f: Facts, alpha: complex) -> Facts:
    r"""Facts of :math:`\alpha A` from those of :math:`A`."""
    alpha = complex(alpha)
    if alpha == 0:  # the zero operator
        return Facts.make(DERIVED, self_adjoint=True, norm_bound=0.0, lower_bound=0.0,
                          entry_error=0.0)
    real = alpha.imag == 0
    a = abs(alpha)
    out = _Builder()
    if real and f.symmetric:
        out.add("symmetric", src=_weakest(f.sources["symmetric"]))
    if real and f.self_adjoint:
        out.add("self_adjoint")
    if f.normal:
        out.add("normal")
    if f.bounded:
        out.add("bounded")
        if f.norm_bound is not None:
            out.add("norm_bound", a * f.norm_bound)
    if real and alpha.real > 0 and f.bounded_below:
        out.add("bounded_below")
        if f.lower_bound is not None:
            out.add("lower_bound", alpha.real * f.lower_bound)
    if f.entry_error is not None:
        out.add("entry_error", _scale_error(f.entry_error, a))
    return out.close()


def adjoint_facts(f: Facts) -> Facts:
    """Facts of :math:`A^*` from those of :math:`A` (the same facts, re-labelled derived)."""
    out = _Builder()
    for k, src in f.established().items():
        out.add(k, getattr(f, k), DETECTED if src == DETECTED else DERIVED)
    return out.close()


def with_rounding(f: Facts, rel: float, max_entry: Callable[[int], float]) -> Facts:
    """``f`` with ``rel * max_entry(N)`` added to its entry error (if that is known): the
    rounding incurred in forming a composite whose computed entries in the ``N x N`` block
    are at most ``max_entry(N)`` in modulus."""
    if f.entry_error is None:
        return f
    e = f.entry_error
    new = _CombinedError(
        lambda N: e(N) + rel * max_entry(N), f"{e!r} + {rel / UNIT_ROUNDOFF:g}u*max|A_ij|"
    )
    return replace(f, entry_error=new)


def without(f: Facts, *names: str) -> Facts:
    """``f`` with the given facts removed (no closure is applied)."""
    vals = {k: getattr(f, k) for k in f.established() if k not in names}
    return Facts(**vals, sources={k: f.sources[k] for k in vals})
