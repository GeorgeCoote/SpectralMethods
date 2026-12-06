r"""
Anharmonic oscillators with known eigenvalues (Table 2)
=======================================================

Table 2 of Colbrook & Hansen tests ``CompSpecUB`` on four Schrödinger operators
:math:`-d^2/dx^2 + V_k(x)` on :math:`L^2(\mathbb{R})` (Section 10.1.1). Each has one eigenvalue
known exactly:

.. math::

    V_1 &= x^2 - 4x^4 + x^6, & E_0 &= -2, \\
    V_2 &= 4x^2 - 6x^4 + x^6, & E_1 &= -9, \\
    V_3 &= \tfrac{105}{64}x^2 - \tfrac{43}{8}x^4 + x^6 - x^8 + x^{10}, & E_0 &= 3/8, \\
    V_4 &= \tfrac{169}{64}x^2 - \tfrac{59}{8}x^4 + x^6 - x^8 + x^{10}, & E_1 &= 9/8,

where :math:`E_0` is the lowest eigenvalue and :math:`E_1` the next.

In the basis of Hermite functions, multiplication by :math:`x` and :math:`d/dx` are both
tridiagonal, so these operators are banded matrices: a potential of degree :math:`d` gives
bandwidth :math:`d`. :func:`~spectralmethods.library.anharmonic_oscillator` builds them as
:class:`~spectralmethods.pde.HermiteOperator` objects, declared self-adjoint.

Run it as a script with ``python examples/02_anharmonic_table2.py``. Add ``--full`` to use
:math:`n = 500` and :math:`1000` instead of :math:`250` and :math:`500` (several minutes).
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

from spectralmethods import library, viz
from spectralmethods.sci import comp_spec_ub, refine_spectrum

NS = (500, 1000) if "--full" in sys.argv else (250, 500)

# %%
# The potentials
# --------------
# Each potential has two wells, and the known eigenvalues lie above their bottoms. :math:`V_3`
# and :math:`V_4` have degree 10, which matters for the precision of the computation (see the
# end of this example).

POTENTIALS = {  # the coefficients used by library.anharmonic_oscillator
    "V1": {2: 1, 4: -4, 6: 1},
    "V2": {2: 4, 4: -6, 6: 1},
    "V3": {2: 105 / 64, 4: -43 / 8, 6: 1, 8: -1, 10: 1},
    "V4": {2: 169 / 64, 4: -59 / 8, 6: 1, 8: -1, 10: 1},
}
VIEW = {"V1": (2.6, -8, 4), "V2": (2.8, -18, 6), "V3": (1.6, -5, 3), "V4": (1.6, -8, 4)}

with viz.style():
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for ax, (name, coeffs) in zip(axes.flat, POTENTIALS.items(), strict=True):
        level, exact = library.ANHARMONIC_GROUND_STATES[name]
        xmax, ymin, ymax = VIEW[name]
        x = np.linspace(-xmax, xmax, 600)
        ax.plot(x, sum(c * x**p for p, c in coeffs.items()), color=viz.COLORS["certified"])
        ax.axhline(exact, color=viz.COLORS["exact"], lw=1, ls="--")
        ax.text(0, exact, f"$E_{level} = {exact:g}$", ha="center", va="bottom")
        ax.set_ylim(ymin, ymax)
        ax.set_title(f"${name[0]}_{name[1]}(x)$", loc="left")

# %%
# A search in detail
# ------------------
# Suppose we did not know :math:`E_0`. ``CompSpecUB`` is local, so we can search any window,
# here :math:`[-3, -1]` on a lattice of spacing :math:`0.03`, which does not contain
# :math:`-2`. It returns lattice points near two eigenvalues: :math:`E_0 = -2`, and
# :math:`E_1 \approx -1.7727`, which is not known in closed form (:math:`V_1` has two
# symmetric wells, so its two lowest eigenvalues are close together). At first each bound is
# about the distance from the lattice to the eigenvalue.
#
# :func:`~spectralmethods.sci.refine_spectrum` reruns the search on a small window around each
# point, dividing the spacing by 10 at each level. The bounds shrink tenfold per level until,
# at about :math:`10^{-6}`, the truncation size :math:`n = 250` becomes the limit.

A = library.anharmonic_oscillator("V1")
coarse = comp_spec_ub(A, 250, region=(-3, -1), spacing=0.03)

print("level  spacing  near E_0 = -2            near E_1")
for levels in range(5):
    res = refine_spectrum(A, 250, coarse, levels=levels) if levels else coarse
    cells = []
    for near in (res.points.real < -1.9, res.points.real >= -1.9):
        k = np.flatnonzero(near)[np.argmin(res.errors[near])]
        cells.append(f"{res.points[k].real:.8f} +/- {res.errors[k]:.1e}")
    print(f"{levels:5d}  {0.03 / 10**levels:7.0e}  {cells[0]:24s} {cells[1]}")

# %%
# Table 2
# -------
# For the table, the search window is centred on the known eigenvalue with spacing
# :math:`0.01`, followed by four levels of refinement, for every potential and truncation size.
# The exact eigenvalue is then itself a lattice point, which is why :math:`V_1` and :math:`V_2`
# come out as exactly :math:`-2` and :math:`-9`: the information is in the error bound. The
# script checks that the exact value lies within every bound.

rows = []
for name, (level, exact) in library.ANHARMONIC_GROUND_STATES.items():
    A = library.anharmonic_oscillator(name)
    row = [name, f"E_{level} = {exact:g}"]
    for n in NS:
        coarse = comp_spec_ub(A, n, region=(exact - 0.05, exact + 0.05), spacing=0.01)
        fine = refine_spectrum(A, n, coarse, levels=4)
        k = int(np.argmin(np.abs(fine.points - exact)))
        z, e = fine.points[k].real, fine.errors[k]
        assert abs(z - exact) <= e + 1e-14, "error bound violated!"
        row.append(f"{z:.10g} +/- {e:.2g}")
    rows.append(row)

header = ["potential", "exact"] + [f"n = {n}" for n in NS]
widths = [max(len(r[i]) for r in rows + [header]) for i in range(len(header))]
line = " | ".join(h.ljust(w) for h, w in zip(header, widths, strict=True))
print(line + "\n" + "-" * len(line))
for r in rows:
    print(" | ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)))

# %%
# The bounds for :math:`V_1` and :math:`V_2` are as tight as the paper's, or slightly
# tighter. Those for :math:`V_3` and
# :math:`V_4` are looser: the entries of their truncations grow like :math:`n^{d/2}` for a
# potential of degree :math:`d`, which for :math:`d = 10` and :math:`n = 500` is about
# :math:`10^{13}`, so double precision limits the attainable bound. The paper used quadruple
# precision for these two. The bounds here are still valid, and every one contains the exact
# value.

plt.show()
