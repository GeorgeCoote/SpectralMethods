r"""
Finite section converges to the wrong set: the Hatano–Nelson model
==================================================================

The Hatano–Nelson operator on :math:`\ell^2(\mathbb{Z})`,

.. math:: (Hu)_x = e^{g}\,u_{x+1} + e^{-g}\,u_{x-1},

is a bi-infinite Toeplitz operator, hence normal. Its spectrum is the ellipse
:math:`\{e^{g+it} + e^{-g-it} : t \in [0, 2\pi)\}`. Its square truncations, though, are
exponentially far from normal, and finite section goes badly wrong.
:func:`~spectralmethods.sci.pseudo_spec_ub` uses rectangular truncations instead and certifies
the true pseudospectra.

Run it as a script with ``python examples/07_non_normal_hatano_nelson.py``. Add ``--full``
for a lattice twice as fine.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

from spectralmethods import library, viz
from spectralmethods.sci import pseudo_spec_ub

G = 0.5
N = 300
SPACING = 0.05 if "--full" in sys.argv else 0.1

H = library.hatano_nelson(G)

# %%
# Finite section
# --------------
# A square truncation is the tridiagonal matrix with :math:`e^{g}` above the diagonal and
# :math:`e^{-g}` below it. Conjugating by :math:`\operatorname{diag}(e^{gx})` turns it into the
# symmetric matrix with ones on both off-diagonals, whose eigenvalues are
# :math:`2\cos(k\pi/(n+1))`. So in exact arithmetic every finite-section eigenvalue is real and
# lies in :math:`[-2, 2]`, and as :math:`n \to \infty` they fill :math:`[-2, 2]`, not the
# ellipse.
#
# In floating point it is worse. The conjugation has condition number about
# :math:`e^{gn}`, so the computed eigenvalues are dominated by rounding errors and scatter far
# off the real line.

fs = H.finite_section_eigenvalues(N)
print(f"exact eigenvalues of the {N} x {N} truncation: real, in [-2, 2]")
print(f"computed: largest |Im| = {np.abs(fs.imag).max():.2f}, "
      f"condition of the conjugation ~ e^(gn) = {np.exp(G * N):.1e}")

# %%
# Certified pseudospectra
# -----------------------
# :math:`H` is normal, so :math:`\operatorname{Sp}_\epsilon(H)` is exactly the
# :math:`\epsilon`-neighbourhood of the ellipse. ``pseudo_spec_ub`` works with the rectangular
# truncations :math:`P_{f(n)}(H - zI)P_n`, which behave well, and every contour below encloses
# points certified to lie in :math:`\operatorname{Sp}_\epsilon(H)`. The certified
# pseudospectra hug the ellipse, while the finite-section eigenvalues (red) lie well inside it.

res = pseudo_spec_ub(H, N, 1e-1, region=(-3, 3, -1.6, 1.6), spacing=SPACING)

with viz.style():
    fig, ax = plt.subplots(figsize=(8, 5))
res.plot(ax=ax, levels=[1e-3, 1e-2, 1e-1, 3e-1],
         title=r"Hatano–Nelson, $g=0.5$: certified $\epsilon$-pseudospectra")
t = np.linspace(0, 2 * np.pi, 400)
ell = np.exp(G + 1j * t) + np.exp(-G - 1j * t)
ax.plot(ell.real, ell.imag, color=viz.COLORS["exact"], ls=":", lw=1.2, label="Sp(H)")
ax.scatter(fs.real, fs.imag, marker="x", s=12, color=viz.COLORS["pollution"],
           label="finite section (floating point)", zorder=5)
viz.legend(ax)

plt.show()
