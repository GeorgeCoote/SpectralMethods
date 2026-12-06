r"""
Quick start: spectra with error control
=======================================

The basic routine of the package is :func:`~spectralmethods.sci.comp_spec_ub` (``CompSpecUB``,
Algorithm 1 of the paper). Given an operator :math:`A` on :math:`\ell^2(\mathbb{N})` and a
truncation size :math:`n`, it scans a lattice of points :math:`z` in a search region. At each
point it uses the rectangular truncation :math:`P_{f(n)}(A-zI)P_n` to approximate
:math:`\operatorname{dist}(z,\operatorname{Sp}(A))`. It returns a finite set of points
:math:`\Gamma_n(A)`, each with a bound

.. math:: E(n,z)\ \ge\ \operatorname{dist}(z,\operatorname{Sp}(A)),

so every point it returns is guaranteed to lie within its error bound of the true spectrum.

The usual alternative, *finite section*, takes the eigenvalues of the square truncation
:math:`P_nAP_n`. It carries no such guarantee: it can miss parts of the spectrum and produce
eigenvalues that are nowhere near it (*spectral pollution*). This example uses three operators
whose spectra are known exactly:

* the free Jacobi operator, with :math:`\operatorname{Sp} = [-2, 2]`;
* the unilateral shift, with spectrum the closed unit disc, where finite section predicts
  :math:`\{0\}`;
* a Jacobi operator whose boundary perturbation creates an eigenvalue outside :math:`[-2, 2]`.

The shift shows finite section missing almost all of the spectrum. For pollution, see the
almost Mathieu example (``05_almost_mathieu_fig5.py``).

Run it as a script with ``python examples/01_quickstart.py``.
"""

import matplotlib.pyplot as plt
import numpy as np

from spectralmethods import library, viz
from spectralmethods.operators import BandedOperator
from spectralmethods.sci import comp_spec_ub, refine_spectrum

# %%
# The free Jacobi operator
# ------------------------
# :math:`(Au)_x = u_{x-1} + u_{x+1}` on :math:`\ell^2(\mathbb{N})`, with spectrum
# :math:`[-2, 2]`. It is self-adjoint (the library declares ``hermitian=True``), so the search
# runs along the real line, and :math:`\|(A-zI)^{-1}\|^{-1} = \operatorname{dist}(z,
# \operatorname{Sp}(A))`. That identity is the *resolvent control* which turns the computed
# quantity into an error bound.

J = library.free_jacobi()
res = comp_spec_ub(J, 200, region=(-3, 3), spacing=0.02)
print(f"{len(res)} points in [{res.points.real.min():.3f}, {res.points.real.max():.3f}], "
      f"max error {res.error_bound:.3g}")

with viz.style():
    fig, ax = plt.subplots(figsize=(7, 3))
res.plot(ax=ax, title="free Jacobi: Sp = [-2, 2]")

# %%
# The unilateral shift
# --------------------
# :math:`S e_j = e_{j+1}`. Its spectrum is the closed unit disc. :math:`S` is not normal, but
# it is an isometry and hence hyponormal, so the identity
# :math:`\|(S-zI)^{-1}\|^{-1} = \operatorname{dist}(z, \operatorname{Sp}(S))` still holds and
# the library attaches it as an :class:`~spectralmethods.operators.IdentityControl`.
#
# Finite section fails completely here: :math:`P_nSP_n` is a nilpotent Jordan block, so its
# only eigenvalue is :math:`0` for every :math:`n`. ``comp_spec_ub`` fills the disc (the dotted
# line is the unit circle).

S = library.shift()
res = comp_spec_ub(S, 80, region=(-1.4, 1.4, -1.4, 1.4), spacing=0.04)

with viz.style():
    fig, ax = plt.subplots(figsize=(5.5, 5))
t = np.linspace(0, 2 * np.pi, 400)
ax.plot(np.cos(t), np.sin(t), color=viz.COLORS["exact"], lw=1, ls=":")
res.plot(ax=ax, finite_section=S.finite_section_eigenvalues(80), show_errors=False,
         title="unilateral shift: Sp = closed unit disc")

# %%
# An eigenvalue outside the essential spectrum
# --------------------------------------------
# Setting the corner entry :math:`a_{00} = 3` of the free Jacobi operator leaves the essential
# spectrum :math:`[-2, 2]` unchanged and creates one eigenvalue at :math:`3 + 1/3 = 10/3`.
#
# :func:`~spectralmethods.viz.compare_with_finite_section` overlays the finite-section
# eigenvalues on the ``comp_spec_ub`` output and computes the certified bound
# :math:`E(n,\lambda)` at each one, flagging as pollution any eigenvalue whose bound is large.
# Here none is flagged: finite section finds the eigenvalue near :math:`10/3` correctly. The
# difference is that ``comp_spec_ub`` *certifies* it. Finite section on its own gives no way
# to tell a true eigenvalue from a spurious one.

A = BandedOperator({-1: 1.0, 1: 1.0, 0: lambda i: 3.0 * (i == 0)}, hermitian=True)
res = comp_spec_ub(A, 200, region=(-3, 4), spacing=0.02)

with viz.style():
    fig, ax = plt.subplots(figsize=(7, 3))
viz.compare_with_finite_section(A, 200, res, ax=ax)
ax.set_title("Jacobi + boundary perturbation", loc="left")

# %%
# ``comp_spec_ub`` is local: its output near a point depends only on nearby lattice points. So
# once the eigenvalue is located we can search a small window around it on finer and finer
# lattices with :func:`~spectralmethods.sci.refine_spectrum`. This tightens the error bound
# from the lattice spacing of :math:`10^{-2}` to a few times :math:`10^{-6}`.

coarse = comp_spec_ub(A, 200, region=(3.2, 3.5), spacing=0.01)
fine = refine_spectrum(A, 200, coarse, levels=3)
k = np.argmin(np.abs(fine.points - 10 / 3))
print(f"outlying eigenvalue: {fine.points[k].real:.12f} +/- {fine.errors[k]:.1e} "
      f"(exact 10/3 = {10 / 3:.12f})")

plt.show()
