r"""
Discrete spectrum of a perturbed almost Mathieu operator (Figure 5)
===================================================================

The almost Mathieu operator on :math:`\ell^2(\mathbb{Z})`,

.. math:: (H_\alpha u)_x = u_{x-1} + u_{x+1} + 2\cos(2\pi\alpha x)\,u_x + V(x)\,u_x,

is perturbed here by the random, decaying potential :math:`V(x) = V_x/(|x| + 1)` with
:math:`V_x \sim U[-2, 2]` (equation (10.2) of Colbrook & Hansen). The perturbation is compact,
so it leaves the essential spectrum unchanged: as :math:`\alpha` varies, that traces out the
Hofstadter butterfly. But the perturbation also creates isolated eigenvalues of finite
multiplicity in the gaps, the *discrete spectrum*.

Finite section has a well-known failure here: in the gaps of the essential spectrum it
produces eigenvalues that do not converge to the spectrum (*spectral pollution*). This
example separates the certified spectrum from such pollution, and then uses
:func:`~spectralmethods.sci.discrete_spec` (``DiscreteSpec``, Algorithm 6) to pick out the
discrete eigenvalues.

Run it as a script with ``python examples/05_almost_mathieu_fig5.py``. Add ``--full`` for
the paper's parameters (99 values of :math:`\alpha`, :math:`n = 400`, a finer lattice), and
``--save`` to write the final figure to ``docs/images/`` (it is shown in the README).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from spectralmethods import library, viz
from spectralmethods.sci import DistSpec, comp_spec_ub, discrete_spec, ess_spec

FULL = "--full" in sys.argv
SAVE = "--save" in sys.argv
ALPHAS = np.linspace(0.0, 1.0, 101 if FULL else 26)[1:-1]
N = 400 if FULL else 200
SPACING = 0.005 if FULL else 0.02
N2 = 6
TOL = 0.02  # finite-section eigenvalues with a larger certified bound are flagged

V = library.random_site_potential(2.0, decay=True, seed=1)


def analyse(H):
    """Certified spectrum, essential-spectrum enclosure, discrete spectrum and finite section."""
    res = comp_spec_ub(H, N, region=(-5, 5), spacing=SPACING)
    ess = ess_spec(H, N, N2, region=(-5, 5), threshold=0.05, square_width=2 * SPACING,
                   samples_per_square=2, j_values=range(N // 5, N + 1, N // 10))
    disc = discrete_spec(H, N, N2, spectrum=res, essential=ess, max_k=N2)
    fs = np.sort(H.finite_section_eigenvalues(N).real)
    err = DistSpec(H, N).error_bound(torch.as_tensor(fs.astype(complex))).numpy()
    return res, ess, disc, fs, err


# %%
# One value of :math:`\alpha`
# ---------------------------
# Take :math:`\alpha = 0.2`. ``comp_spec_ub`` computes the spectrum with error bounds. For each
# finite-section eigenvalue :math:`\lambda`, :class:`~spectralmethods.sci.DistSpec` gives a
# certified upper bound :math:`E(n,\lambda)` on its distance to the spectrum. Most are
# confirmed to within the lattice spacing. The ones whose bound exceeds 0.02 are flagged.

H = library.almost_mathieu(0.2, 1.0, perturbation=V)
res, ess, disc, fs, err = analyse(H)
flagged = fs[err > TOL]
print("flagged finite-section eigenvalues:")
for lam, e in zip(flagged, err[err > TOL], strict=True):
    print(f"  {lam:.4f}   E = {e:.3f}")

with viz.style():
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5), sharex=True, layout="constrained")
viz.compare_with_finite_section(H, N, res, ax=top, tol=TOL)
top.set_title(r"$\alpha = 0.2$: certified spectrum and finite section", loc="left")
top.set_xlabel("")
viz.plot_discrete_spectrum(disc, ax=bottom)
bottom.set_title("essential-spectrum enclosure and discrete spectrum", loc="left")

# %%
# Is it pollution?
# ----------------
# A large :math:`E` only fails to confirm an eigenvalue: it bounds the distance to the
# spectrum from above, so it cannot prove that there is no spectrum nearby. But
# :math:`E(n, z)` decreases towards the true distance as :math:`n` grows. At the flagged
# points it does not change at all from :math:`n = 200` to :math:`800`, while finite section
# keeps producing eigenvalues there. So the spectrum is very likely about 0.13 and 0.15 away,
# and these eigenvalues are spurious.

z = torch.as_tensor(flagged.astype(complex))
for n in (200, 400, 800):
    print(f"n = {n}:  E at the flagged points =", np.round(DistSpec(H, n).error_bound(z).numpy(), 4))

# %%
# The discrete spectrum
# ---------------------
# :func:`~spectralmethods.sci.ess_spec` approximates the essential spectrum (the shaded
# intervals in the lower panel above). It is a two-limit computation, so it has no error
# control. ``discrete_spec`` then keeps the points of ``comp_spec_ub`` whose error intervals are
# certified to stay away from it, and returns one point per cluster of overlapping intervals:

for p, e in zip(disc.points.real, disc.errors, strict=True):
    print(f"  {p:.4f} +/- {e:.1e}")

# %%
# The sweep over :math:`\alpha` (Figure 5)
# ----------------------------------------
# The same analysis for every :math:`\alpha`. Top: finite-section eigenvalues, with the flagged
# ones in red. Bottom: the certified spectrum, which traces the butterfly, with the discrete
# eigenvalues found by ``DiscreteSpec`` in blue.

fs_ok, fs_bad, spec, discs = [], [], [], []
print(" alpha  discrete  flagged")
for a in ALPHAS:
    res, ess, disc, fs, err = analyse(library.almost_mathieu(a, 1.0, perturbation=V))
    ok = err <= TOL
    fs_ok.append(fs[ok])
    fs_bad.append(fs[~ok])
    spec.append(res.points.real)
    discs.append(disc.points.real)
    print(f"{a:6.3f}  {len(disc):8d}  {int((~ok).sum()):7d}")

with viz.style():
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 12), sharex=True,
                                      gridspec_kw={"hspace": 0.35})
viz.plot_parameter_sweep(ALPHAS, fs_ok, ax=top, highlight=fs_bad,
                         labels=("finite section (reliable)", "finite section (pollution)"),
                         highlight_color=viz.COLORS["pollution"], title="finite section")
viz.plot_parameter_sweep(ALPHAS, spec, ax=bottom, highlight=discs,
                         labels=("CompSpecUB (spectrum)", "DiscreteSpec"),
                         title="CompSpecUB + DiscreteSpec")

if SAVE:
    path = Path(__file__).resolve().parent.parent / "docs" / "images" / "fig5_almost_mathieu.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"saved {path}")

plt.show()
