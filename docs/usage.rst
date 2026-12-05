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

Declaring ``hermitian=True`` asserts self-adjointness (which also gives the identity resolvent
control). With the default ``hermitian=None`` symmetry is checked numerically and used for
searching on the real line, but spectral error bounds then need an explicit control.

Non-normal operators
--------------------

The error bounds of ``comp_spec_ub`` (and ``DistSpec.error_bound``, ``refine_spectrum``,
``certify_spectrum``, ...) need resolvent control. There is no default: it is implied only for
operators explicitly declared self-adjoint (``hermitian=True``; symmetry detected automatically
when ``HermiteOperator`` or ``MatrixOperator`` get ``hermitian=None`` does not count, since a
symmetric matrix need not define a self-adjoint operator), and diagonal operators and the library's
shifts carry the identity. For any other operator these routines raise
``MissingResolventControl`` until you supply a control. For example, if :math:`A` is similar to
a normal operator with condition number at most 5:

.. code-block:: python

   from spectralmethods.operators import IdentityControl, LinearControl
   A.resolvent_control = LinearControl(5.0)
   # or, if A is normal (or hyponormal): A.resolvent_control = IdentityControl()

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
