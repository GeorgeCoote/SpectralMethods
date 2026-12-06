r"""
Certified pseudospectra of PT-symmetric operators (Figure 3)
============================================================

For a non-normal operator the spectrum alone says little about how the operator behaves: the
resolvent norm :math:`\|(A - zI)^{-1}\|` can be enormous far from the spectrum. The
:math:`\epsilon`-pseudospectrum

.. math:: \operatorname{Sp}_\epsilon(A) = \operatorname{cl}\{z : \|(A - zI)^{-1}\| > 1/\epsilon\}

captures this. :func:`~spectralmethods.sci.pseudo_spec_ub` (``PseudoSpecUB``, Algorithm 2)
returns lattice points :math:`z` at which an upper bound on :math:`\|(A - zI)^{-1}\|^{-1}` is
below :math:`\epsilon`, so every point it returns is guaranteed to lie in
:math:`\operatorname{Sp}_\epsilon(A)`. Unlike ``comp_spec_ub`` it needs no resolvent control,
and it works even when the spectrum is empty.

Figure 3 of Colbrook & Hansen shows two PT-symmetric operators on :math:`L^2(\mathbb{R})`:

* the imaginary cubic oscillator :math:`-d^2/dx^2 + ix^3`, which has compact resolvent and
  real eigenvalues but is strongly non-normal;
* the imaginary Airy operator :math:`-d^2/dx^2 + ix`, whose spectrum is *empty* while its
  pseudospectra are huge.

Run it as a script with ``python examples/04_pseudospectra_fig3.py``. Add ``--full`` for a
lattice twice as fine, and ``--save`` to write the figure to ``docs/images/`` (it is shown in
the README).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from spectralmethods import library, viz
from spectralmethods.sci import DistSpec, pseudo_spec_ub

N = 1000
SPACING = 0.25 if "--full" in sys.argv else 0.5
SAVE = "--save" in sys.argv

# %%
# The imaginary cubic oscillator
# ------------------------------
# Its eigenvalues are real and positive, and known to high precision (Bender & Boettcher):

CUBIC_EIGS = np.array([1.1562671, 4.1092288, 7.5622739, 11.3144218, 15.2915537, 19.4515291,
                       23.7667405, 28.2175249])

# %%
# For any operator, :math:`\|(A - zI)^{-1}\| \ge 1/\operatorname{dist}(z, \operatorname{Sp}(A))`,
# with equality when :math:`A` is normal. :class:`~spectralmethods.sci.DistSpec` plus the
# dispersion bound ``c`` gives a certified upper bound on :math:`\|(A - zI)^{-1}\|^{-1}`.
# Away from the real axis it falls far below the distance to the spectrum: at
# :math:`z = 20 - 10i`, ten units from the nearest eigenvalue,
# :math:`\|(A - zI)^{-1}\| \ge 100`, where a normal operator would have :math:`0.1`.
#
# The sparse singular-value kernel is used throughout for speed. Its values are valid upper
# bounds.

A = library.imaginary_cubic()
ds = DistSpec(A, N, method="sparse")
z = np.array([2.5, 10 + 5j, 20 - 10j])
bound = ds(z).numpy() + ds.c
print("       z     dist(z, Sp)  bound on 1/||R(z)||")
for zi, b in zip(z, bound, strict=True):
    print(f"{zi:>10.3g}  {np.min(np.abs(zi - CUBIC_EIGS)):11.3f}  {b:19.2e}")

# %%
# ``pseudo_spec_ub`` evaluates the same bound on a lattice. The result stores the whole field,
# so one run gives the pseudospectra for every :math:`\epsilon` at once, drawn as contours
# below.

cubic = pseudo_spec_ub(A, N, 1e-2, region=(-5, 30, -15, 15), spacing=SPACING, method="sparse")

# %%
# The imaginary Airy operator
# ---------------------------
# Its spectrum is empty, so every eigenvalue that finite section produces is spurious. At
# :math:`n = 1000` they lie near :math:`\operatorname{Im} z = \pm 40`, hence the tall window.

B = library.imaginary_airy()
airy = pseudo_spec_ub(B, N, 1e-2, region=(0, 5.5, -45, 45), spacing=SPACING, method="sparse")
fs = B.finite_section_eigenvalues(N)
fs = fs[(fs.real < 5.5) & (np.abs(fs.imag) < 45)]
print(f"finite section of the Airy operator: {len(fs)} spurious eigenvalues in view")

# %%
# The figure
# ----------
# Every contour encloses lattice points certified to lie in
# :math:`\operatorname{Sp}_\epsilon` for its :math:`\epsilon`. For the Airy operator the
# resolvent norm depends only on :math:`\operatorname{Re} z`, so the true level sets are
# vertical lines. Near :math:`\operatorname{Im} z = \pm 40` the truncation :math:`n = 1000` is
# not yet large enough and the certified contours bend inwards. They remain valid, because the
# computed values are upper bounds on :math:`\|(B - zI)^{-1}\|^{-1}`: the pseudospectra found
# are smaller than the true ones, never larger.

with viz.style():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
cubic.plot(ax=axes[0], levels=10.0 ** np.arange(-5, 2), eigenvalues=CUBIC_EIGS,
           title=r"$-d^2/dx^2+ix^3$: certified $\epsilon$-pseudospectra")
airy.plot(ax=axes[1], levels=10.0 ** np.arange(-6, 1),
          title=r"$-d^2/dx^2+ix$: empty spectrum", equal_aspect=False)
axes[1].scatter(fs.real, fs.imag, marker="x", s=24, color=viz.COLORS["pollution"],
                label="finite section", zorder=5)
viz.legend(axes[1])

if SAVE:
    path = Path(__file__).resolve().parent.parent / "docs" / "images" / "fig3_pseudospectra.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"saved {path}")

plt.show()
