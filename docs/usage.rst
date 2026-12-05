Usage
=====

Defining operators
------------------

Banded operators on :math:`\ell^2(\mathbb{N})` are specified diagonal by diagonal. Each entry is
either a scalar or a vectorised function of the row index:

.. code-block:: python

   import torch
   from spectralmethods.operators import BandedOperator, BiInfiniteBandedOperator

   # Jacobi operator with a boundary perturbation; f(n) = n + 1 is set automatically
   A = BandedOperator({-1: 1.0, 1: 1.0, 0: lambda i: 3.0 * (i == 0)}, hermitian=True)

   # almost Mathieu operator on l^2(Z), re-indexed to l^2(N) with f(n) = n + 2
   H = BiInfiniteBandedOperator(
       {-1: 1.0, 1: 1.0, 0: lambda x: 2 * torch.cos(2 * torch.pi * 0.3 * x)}, hermitian=True)

For general operators, use :class:`~spectralmethods.operators.FunctionOperator` with your own
``dispersion=`` and ``dispersion_bound=``.

Differential operators with polynomial coefficients are written with symbols:

.. code-block:: python

   from spectralmethods.pde import HermiteOperator, hermite_symbols

   x, D = hermite_symbols(2)
   H1 = HermiteOperator(-(D[0]**2 + D[1]**2) + x[0]**2 * x[1]**2, hermitian=True)

Declaring what you know
-----------------------

The guarantees of the algorithms depend on properties of the operator (self-adjoint, normal,
bounded, bounded below, ...) that cannot be checked numerically. Each operator records what is
established in ``A.facts``, and you add to it with keyword arguments or :meth:`declare
<spectralmethods.operators.Operator.declare>`:

.. code-block:: python

   from spectralmethods.operators import DiagonalOperator

   D = DiagonalOperator(lambda i: 1.0 / (i + 1), real=True, norm_bound=1.0)
   H1.declare(lower_bound=0.0)
   print(D.facts)
   # Facts(symmetric [derived], self_adjoint [declared], normal [derived], bounded [derived],
   #       bounded_below [derived], norm_bound=1.0 [declared], lower_bound=-1.0 [derived])

Much is derived automatically. A banded operator with scalar diagonals knows its norm bound
and, if its matrix is Hermitian, that it is self-adjoint. Diagonal operators are normal. Sums,
multiples and adjoints work out their facts from their components (see
:mod:`spectralmethods.operators.facts`). Declaring ``hermitian=True`` asserts
self-adjointness. With the default ``hermitian=None`` of ``HermiteOperator`` and
``MatrixOperator``, symmetry is checked numerically and recorded as *detected*. That is used
for computational shortcuts but certifies nothing.

When a routine's hypotheses are not established it emits an
:class:`~spectralmethods.operators.AssumptionWarning`, still computes the result, and records
the gap in ``result.info["assumptions"]``. The table in :doc:`theory` lists what every routine
needs. **Declaring a fact that does not hold invalidates the guarantees that depend on it.**

Non-normal operators
--------------------

The error bounds of ``comp_spec_ub`` (and ``DistSpec.error_bound``, ``refine_spectrum``,
``discrete_spec``, ``certify_spectrum``, ...) need resolvent control, and these routines raise
``MissingResolventControl`` without it. There is no default. The identity is implied only for
operators known to be normal (declared ``hermitian=True`` or ``normal=True``, or derived, as for
diagonal operators), and it is carried over to ``A + c``, ``alpha * A`` and ``A.H``. For any
other operator, supply a control yourself. For example, if :math:`A` is similar to a normal
operator with condition number at most 5:

.. code-block:: python

   from spectralmethods.operators import IdentityControl, LinearControl
   A.resolvent_control = LinearControl(5.0)
   # if A is normal: A.declare(normal=True); if hyponormal: A.resolvent_control = IdentityControl()

Pseudospectra (``pseudo_spec_ub``) never need resolvent control.

Choosing parameters
-------------------

``n``
    Truncation size. The cost per lattice point is one SVD of an :math:`f(n)\times n` matrix.
``region``, ``spacing``
    The algorithms are local, so search only where you need to. The paper's default grid,
    ``Grid(n)``, has about :math:`\pi n^4` points.
``method``
    ``"svd"`` (accurate), ``"gram"`` (faster), ``"sparse"`` (large banded truncations, looser
    near eigenvalues), ``"cholesky"`` (the paper's literal ``DistSpec``).
``refine_spectrum``
    Once isolated eigenvalues are located, zoom in to tighten the error bounds.

Plotting
--------

Every result has a ``.plot()`` method, and :mod:`spectralmethods.viz` contains the underlying
functions, which all take an ``ax=`` argument:

.. code-block:: python

   import spectralmethods as sm
   res = sm.sci.comp_spec_ub(A, 200, region=(-3, 4), spacing=0.02)
   sm.viz.compare_with_finite_section(A, 200, res)   # flags spectral pollution
