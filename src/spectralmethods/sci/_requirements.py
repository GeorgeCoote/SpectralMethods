r"""What each routine assumes about the operator, and how this is enforced.

Every routine runs on any operator for which it can be evaluated. Two kinds of hypotheses are
distinguished:

* **needed to compute** (``raises``): without a dispersion function the truncations cannot be
  formed, and without resolvent control there are no error bounds to report, so the routine
  raises (``ValueError`` / :class:`~spectralmethods.operators.MissingResolventControl`);
* **needed for the guarantee** (``needs``): class membership such as self-adjointness,
  normality or boundedness, on which the convergence of a tower or the validity of a bound
  depends. If one of these is not established in
  :attr:`A.facts <spectralmethods.operators.Operator.facts>`, the routine emits an
  :class:`~spectralmethods.operators.AssumptionWarning` and still runs; the result records
  what was assumed in ``result.info["assumptions"]``.

Restricting a search to the real line (``real=True``) for an operator not established to be
self-adjoint also warns: points and error bounds stay valid, but non-real spectrum is missed.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from ..operators.base import Operator
from ..operators.facts import AssumptionWarning

__all__ = ["Requirement", "REQUIREMENTS", "check_requirements", "nested_call"]


@dataclass(frozen=True)
class Requirement:
    """Hypotheses of one routine (see the module docstring)."""

    theorem: str
    needs: tuple[str, ...] = ()
    raises: tuple[str, ...] = ()
    note: str = ""


_SPEC = ("dispersion", "resolvent_control")

#: Hypotheses of every routine (mirrored by the table in docs/theory.rst; a test checks
#: that every routine appears there).
REQUIREMENTS: dict[str, Requirement] = {
    "comp_spec_ub": Requirement("Theorem 3.8", raises=_SPEC),
    "pseudo_spec_ub": Requirement("Theorem 3.8", raises=("dispersion",)),
    "spectrum_intersects": Requirement("Theorem 3.10", raises=("dispersion",)),
    "pseudospectrum_intersects": Requirement("Theorem 3.10", raises=("dispersion",)),
    "spec_gap": Requirement(
        "Theorem 3.13", needs=("self_adjoint", "bounded_below"),
        note="raises ValueError if the matrix is not Hermitian",
    ),
    "spec_class": Requirement(
        "Theorem 3.13", needs=("self_adjoint", "bounded_below"), raises=("dispersion",),
        note="step 4 also needs resolvent control, implied by self-adjointness",
    ),
    "ess_spec": Requirement(
        "proof of Theorem 3.15", needs=("bounded", "normal"), raises=("dispersion",)
    ),
    "discrete_spec": Requirement("Theorem 3.15", needs=("bounded", "normal"), raises=_SPEC),
    "disc_spec_empty": Requirement("Theorem 3.15", needs=("bounded", "normal"), raises=_SPEC),
    "multiplicity": Requirement(
        "Theorem 3.15", needs=("bounded", "normal"), raises=("dispersion",),
        note="needs resolvent control unless d or error is given",
    ),
    "approx_eigenvector": Requirement("Theorem 3.16", raises=("dispersion",)),
    "certify_spectrum": Requirement(
        "interval arithmetic (spectralmethods.verify)", needs=("entry_error",), raises=_SPEC,
        note="entries are assumed exact when their accuracy is not declared",
    ),
}

_WORDS = {
    "self_adjoint": "self-adjoint",
    "normal": "normal",
    "bounded": "bounded",
    "bounded_below": "bounded below",
    "entry_error": "of known entry accuracy",
}


def _hint(names) -> str:
    return ", ".join(f"{k}=..." if k == "entry_error" else f"{k}=True" for k in names)


def check_requirements(
    A: Operator, routine: str, *, real: bool = False, stacklevel: int = 3
) -> dict:
    """Enforce the hypotheses of ``routine`` for ``A``: raise for those needed to compute,
    warn for those needed for the guarantee. Returns the record stored in
    ``result.info["assumptions"]``."""
    req = REQUIREMENTS[routine]
    if "dispersion" in req.raises and not A.has_dispersion:
        A.f(1)  # raises with an informative message
    if "resolvent_control" in req.raises:
        _ = A.resolvent_control  # raises MissingResolventControl
    facts = A.facts
    missing = [k for k in req.needs if not facts.certified(k)]
    record = {
        "routine": routine,
        "theorem": req.theorem,
        "established": {k: facts.source(k) for k in req.needs if facts.certified(k)},
        "missing": missing,
        "real_search": bool(real),
    }
    if missing:
        warnings.warn(
            f"{routine}: the guarantee of {req.theorem} assumes the operator is "
            f"{' and '.join(_WORDS[k] for k in req.needs)}, but "
            f"{', '.join(_WORDS[k] for k in missing)} is not established for {A!r}. The "
            "result is computed but carries no guarantee. If the assumption holds, declare "
            f"it: A.declare({_hint(missing)}).",
            AssumptionWarning,
            stacklevel=stacklevel,
        )
    if real and not facts.self_adjoint:
        record["missing"] = [*missing, "self_adjoint (real-line search)"]
        warnings.warn(
            f"{routine}: searching only the real line, but {A!r} is not established to be "
            "self-adjoint, so non-real spectrum may be missed (points found and their error "
            "bounds remain valid). Pass real=False, or declare self_adjoint=True if it holds.",
            AssumptionWarning,
            stacklevel=stacklevel,
        )
    return record


@contextmanager
def nested_call() -> Iterator[None]:
    """Silence assumption warnings of routines called by a routine that has already checked
    (and warned about) its own, stronger hypotheses."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AssumptionWarning)
        yield

