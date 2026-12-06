r"""
A two-dimensional Schrödinger operator (Figure 2)
=================================================

Figure 2 of Colbrook & Hansen studies

.. math:: H_1 = -\Delta + x_1^2 x_2^2 \quad \text{on } L^2(\mathbb{R}^2).

Its potential vanishes along both coordinate axes, so it does not grow in every direction.
Even so, :math:`H_1` has compact resolvent, so its spectrum consists of isolated eigenvalues.
They are not known in closed form, so certified error bounds are the only way to know how
accurate a computed eigenvalue is.

:func:`~spectralmethods.library.quartic_product_2d` builds :math:`H_1` in the basis of
two-dimensional Hermite functions, and :math:`n` below is the number of basis functions used.

Run it as a script with ``python examples/03_quartic_2d_fig2.py``. Add ``--full`` for larger
truncations (up to :math:`n = 5000` and :math:`6400`).
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

from spectralmethods import library, viz
from spectralmethods.sci import DistSpec, comp_spec_ub, refine_spectrum

FULL = "--full" in sys.argv
NS = (1000, 2000, 5000) if FULL else (400, 900, 1600)  # DistSpec curves
CONV_NS = [200, 400, 800, 1600] + ([3200, 6400] if FULL else [])  # error bounds

H1 = library.quartic_product_2d()

# %%
# DistSpec and finite section
# ---------------------------
# :class:`~spectralmethods.sci.DistSpec` evaluates :math:`\tilde\gamma_n(z)`, computed from
# the smallest singular values of the rectangular truncation :math:`P_{f(n)}(H_1 - zI)P_n`.
# Adding the dispersion bound :math:`c_n` gives an upper bound on
# :math:`\|(H_1 - zI)^{-1}\|^{-1}`, which for a self-adjoint operator is
# :math:`\operatorname{dist}(z, \operatorname{Sp}(H_1))`. So wherever the curve is small, an
# eigenvalue is certified to lie nearby, and as :math:`n` grows the curve decreases towards the
# true distance function and more of its dips reach zero.
#
# The crosses are the finite-section eigenvalues (those of :math:`P_nH_1P_n`). They come with
# no error bounds: on their own there is no telling which of them are accurate.
#
# All computations here use the ``"sparse"`` singular-value kernel, which is checked against
# the default in the next section.

xs = np.linspace(0, 10, 501 if FULL else 201)

with viz.style():
    fig, axes = plt.subplots(len(NS), 1, figsize=(8, 7), sharex=True, layout="constrained")
    for ax, n in zip(axes, NS, strict=True):
        vals = DistSpec(H1, n, method="sparse")(xs.astype(complex)).numpy()
        fs = np.sort(H1.finite_section_eigenvalues(n).real)
        fs = fs[(fs >= 0) & (fs <= 10)]
        ax.plot(xs, vals, color=viz.COLORS["certified"], label="DistSpec")
        ax.scatter(fs, np.zeros_like(fs), marker="x", s=16, zorder=3,
                   color=viz.COLORS["finite_section"], label="finite section")
        ax.set_ylim(0, 1)
        ax.set_ylabel("DistSpec")
        ax.set_title(f"n = {n}", loc="left")
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("z")

# %%
# Choosing the singular-value kernel
# ----------------------------------
# The default kernel, ``"svd"``, computes dense SVDs of the :math:`f(n)\times n` truncations.
# ``"sparse"`` instead finds an approximate singular vector of the sparse matrix and returns its
# residual, which is always a valid upper bound. It loses accuracy when the truncation is badly
# conditioned (see :mod:`spectralmethods.linalg`). It is not here: at the largest :math:`n`, the
# two kernels agree to about :math:`10^{-12}`, including next to an eigenvalue, and
# ``"sparse"`` is roughly 25 times faster.

n = NS[-1]
z = np.array([0.5, 1.1082, 2.0, 4.0, 7.5, 9.0], dtype=complex)  # 1.1082 is near an eigenvalue
svd = DistSpec(H1, n)(z).numpy()
sparse = DistSpec(H1, n, method="sparse")(z).numpy()
print(f"n = {n}")
print("     z        svd             sparse")
for zi, a, b in zip(z.real, svd, sparse, strict=True):
    print(f"{zi:7.4f}  {a:.12e}  {b:.12e}")
print(f"largest difference: {np.max(np.abs(svd - sparse)):.1e}")

# %%
# Certified error bounds
# ----------------------
# For each of the first four distinct eigenvalues (the symmetry :math:`x_1 \leftrightarrow
# x_2` makes some eigenvalues repeated), run ``comp_spec_ub`` on a small window around the
# finite-section estimate, refine, and record the smallest certified error bound. The bounds
# decrease steadily with :math:`n`. A point is missing where ``comp_spec_ub`` returns nothing
# in the window: it only accepts a lattice point :math:`z` once
# :math:`\tilde\gamma_n(z) \le (|z|^2 + 1)^{-1}`, which for the higher eigenvalues needs a
# larger :math:`n`.

ev = np.sort(H1.finite_section_eigenvalues(1600).real)
first = ev[np.concatenate([[True], np.diff(ev) > 1e-6])][:4]
bounds = {f"λ ≈ {lam:.4f}": [] for lam in first}
for n in CONV_NS:
    for b, lam in zip(bounds.values(), first, strict=True):
        coarse = comp_spec_ub(H1, n, region=(lam - 0.02, lam + 0.02), spacing=0.005,
                              method="sparse")
        fine = refine_spectrum(H1, n, coarse, levels=2, method="sparse")
        b.append(fine.errors.min() if len(fine) else np.nan)

with viz.style():
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
viz.plot_convergence(CONV_NS, bounds, ax=ax, ylabel="certified error bound",
                     title="error bounds for the first eigenvalues")

plt.show()
