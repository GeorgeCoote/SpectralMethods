Background
==========

The computational spectral problem
----------------------------------

Given an operator :math:`A` on :math:`\ell^2(\mathbb{N})`, known through its matrix elements
:math:`A_{ij}=\langle Ae_j,e_i\rangle`, we would like to compute :math:`\operatorname{Sp}(A)`.
The classical approach, the *finite section method*, computes eigenvalues of the square
truncations :math:`P_nAP_n`. It can fail badly: it can miss parts of the spectrum (the shift
operator), converge to the wrong set (non-normal operators), or produce *spectral pollution*
(spurious eigenvalues in gaps of the essential spectrum). It also gives no indication of which
output points can be trusted.

The SCI hierarchy
-----------------

The Solvability Complexity Index (SCI) of a problem is the smallest number of successive limits
any algorithm needs to solve it. The classes most relevant here are:

:math:`\Delta_1`
    computable in one limit **with** an explicit error bound :math:`2^{-n}`;
:math:`\Sigma_1`
    one limit, and every output point is guaranteed to be close to the true answer (the
    algorithm "never makes mistakes", but may not yet show everything);
:math:`\Pi_1`
    one limit, and the true answer is guaranteed to be close to the output;
:math:`\Delta_2`
    one limit, no error control;
:math:`\Sigma_2,\Pi_2`
    two limits, the outer one with :math:`\Sigma_1`/:math:`\Pi_1`-type control.

:math:`\Sigma_1` algorithms are what computer-assisted proofs need. Colbrook & Hansen show that
spectra and pseudospectra of large classes of operators (including partial differential
operators on unbounded domains) are in :math:`\Sigma_1`, and that this is sharp. In contrast,
spectral gaps, spectral classification and discrete spectra need two limits.

The extra information
---------------------

Matrix elements alone are not enough for :math:`\Sigma_1`. The algorithms also need:

**Bounded dispersion** (eq. (3.9)). A function :math:`f(n)\ge n` and a null sequence
:math:`c_n` with

.. math::
   \max\{\|(I-P_{f(n)})AP_n\|,\ \|(I-P_{f(n)})A^*P_n\|\}\le c_n .

This allows the algorithms to work with *rectangular* truncations :math:`P_{f(n)}AP_n`, whose
smallest singular values converge to the injection modulus :math:`\sigma_{\inf}(A-zI)`. Banded
matrices with bandwidth :math:`b` have :math:`f(n)=n+b` and :math:`c_n=0`. In this package, see
:meth:`spectralmethods.operators.Operator.f` and :meth:`~spectralmethods.operators.Operator.c`.

**Resolvent control** (eq. (3.10)). Functions :math:`g_m` with
:math:`g_m(\operatorname{dist}(z,\operatorname{Sp}(A)))\le\|R(z,A)\|^{-1}` for :math:`|z|\le m`.
For normal operators :math:`g_m(x)=x`. Resolvent control turns a bound on the resolvent into a
bound on the distance to the spectrum. Pseudospectra do not need it. The package never assumes
it: the identity is used automatically only for operators known to be normal (see below), and
the spectral routines raise if any other operator has no control attached. See
:class:`spectralmethods.operators.ResolventControl`.

Facts and assumptions
---------------------

Every guarantee in the paper is stated for a *class* of operators: self-adjoint and bounded
below (spectral gap and classification), bounded and normal (essential and discrete spectra),
and so on. These properties cannot be read off finitely many matrix elements, so the package
records what is *known* about each operator in :attr:`A.facts
<spectralmethods.operators.Operator.facts>`, with its provenance:

``declared``
    stated by you (``hermitian=True``, ``A.declare(normal=True, norm_bound=2.0)``, ...) or by a
    library constructor that knows it;
``derived``
    follows from the structure (a banded matrix with scalar diagonals has a computable norm
    bound), from the components of ``A + B``, ``alpha * A`` and ``A.H``, or from other facts
    (bounded and symmetric implies self-adjoint; self-adjoint implies normal, hence the
    identity resolvent control);
``detected``
    a numerical check on a truncation. Only matrix symmetry is ever detected, and it certifies
    nothing: :math:`-d^2/dx^2-x^4` has a symmetric matrix but is not essentially self-adjoint.

Composite operators derive their facts from their components when asked, so a fact declared
later on a component is seen by everything built from it. The composition rules are
conservative. For instance, a sum of self-adjoint operators is only self-adjoint if one of them
is bounded (Kato-Rellich), since :math:`-d^2/dx^2` and :math:`-x^4` are both self-adjoint but
their sum is not. The full list is in :mod:`spectralmethods.operators.facts`.

The routines check their hypotheses against these facts. What is needed to *compute* raises an
error when missing: a dispersion function, and resolvent control wherever error bounds are
reported. What is needed for the *guarantee* (convergence of a tower, validity of a bound)
emits an :class:`~spectralmethods.operators.AssumptionWarning` when it is not established. The
routine still runs, and ``result.info["assumptions"]`` records what was assumed.

.. currentmodule:: spectralmethods.sci

.. list-table::
   :header-rows: 1
   :widths: 25 15 30 30

   * - Routine
     - Reference
     - Raises without
     - Warns unless established
   * - :func:`comp_spec_ub`
     - Thm 3.8
     - dispersion, resolvent control
     - --
   * - :func:`pseudo_spec_ub`
     - Thm 3.8
     - dispersion
     - --
   * - :func:`spectrum_intersects`
     - Thm 3.10
     - dispersion
     - --
   * - :func:`pseudospectrum_intersects`
     - Thm 3.10
     - dispersion
     - --
   * - :func:`spec_gap`
     - Thm 3.13
     - Hermitian matrix
     - self-adjoint, bounded below
   * - :func:`spec_class`
     - Thm 3.13
     - dispersion, Hermitian matrix; resolvent control in step 4
     - self-adjoint, bounded below
   * - :func:`ess_spec`
     - proof of Thm 3.15
     - dispersion
     - bounded, normal
   * - :func:`discrete_spec`
     - Thm 3.15
     - dispersion, resolvent control
     - bounded, normal
   * - :func:`disc_spec_empty`
     - Thm 3.15
     - dispersion, resolvent control
     - bounded, normal
   * - :func:`multiplicity`
     - Thm 3.15
     - dispersion; resolvent control unless ``d`` or ``error`` is given
     - bounded, normal
   * - :func:`approx_eigenvector`
     - Thm 3.16
     - dispersion
     - --
   * - :func:`~spectralmethods.verify.certify_spectrum`
     - interval arithmetic
     - dispersion, resolvent control
     - entry accuracy (otherwise assumed exact)

Restricting a search to the real line (``real=True``, the default for operators with a
Hermitian matrix) also warns unless the operator is established to be self-adjoint: the points
found and their error bounds remain valid, but non-real spectrum would be missed.

The key quantity
----------------

Everything is built on

.. math::
   \tilde\gamma_n(z,A)=\min\{\sigma_{\inf}(P_{f(n)}(A-zI)P_n),\
   \sigma_{\inf}(P_{f(n)}(A^*-\bar zI)P_n)\},

which satisfies :math:`\|R(z,A)\|^{-1}\le\tilde\gamma_n(z,A)+c_n` and converges as
:math:`n\to\infty` (Theorem 6.7). This is ``DistSpec``,
:class:`spectralmethods.sci.DistSpec`. ``CompSpecUB`` searches for local minima of
:math:`\tilde\gamma_n` on a lattice, and ``PseudoSpecUB`` thresholds it.

Floating point
--------------

The algorithms are proven correct in exact arithmetic. As in the paper, the implementation uses
floating point, and the bounds are accurate to roughly :math:`u\|P_{f(n)}AP_n\|` (where
:math:`u\approx10^{-16}`). For rigorous results, :mod:`spectralmethods.verify` recomputes
upper bounds on :math:`\tilde\gamma_n` with interval arithmetic. It uses the fact that
:math:`\sigma_{\inf}(B)\le\|Bv\|/\|v\|` for every vector :math:`v`.
