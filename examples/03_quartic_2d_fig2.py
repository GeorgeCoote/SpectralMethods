"""Figure 2 of Colbrook & Hansen: H_1 = -Laplacian + x1^2 x2^2 on L^2(R^2).

Left: DistSpec (the certified bound on the reciprocal resolvent norm) on [0, 10] for growing
truncation sizes, compared with finite-section eigenvalues. The local minima of DistSpec
locate eigenvalues, and DistSpec bounds the distance to the spectrum.
Right: certified error bounds for the first eigenvalues as n grows.

Run:  python examples/03_quartic_2d_fig2.py [--full]
"""

import matplotlib.pyplot as plt
import numpy as np
from _common import parser, save, timed

from spectralmethods import library, viz
from spectralmethods.sci import DistSpec, comp_spec_ub, refine_spectrum


def main(full=False, show=False):
    H1 = library.quartic_product_2d()
    ns = (1000, 2000, 5000) if full else (400, 900, 1600)
    xs = np.linspace(0, 10, 501 if full else 201)
    with viz.style():
        fig = plt.figure(figsize=(13, 7))
        gs = fig.add_gridspec(len(ns), 2, hspace=0.45, wspace=0.25)
        left = [fig.add_subplot(gs[i, 0]) for i in range(len(ns))]
        for ax in left[1:]:
            ax.sharex(left[0])
        right = fig.add_subplot(gs[:, 1])
    for ax, n in zip(left, ns, strict=True):
        with timed(f"DistSpec n={n}"):
            vals = DistSpec(H1, n)(xs.astype(complex)).numpy()
        fs = np.sort(H1.finite_section_eigenvalues(n).real)
        fs = fs[(fs >= 0) & (fs <= 10)]
        with viz.style():
            ax.plot(xs, vals, color=viz.COLORS["certified"], label="DistSpec")
            ax.scatter(fs, np.zeros_like(fs), marker="x", s=16, zorder=3,
                       color=viz.COLORS["finite_section"], label="finite section")
            ax.set_ylim(0, 1)
            ax.set_ylabel("DistSpec")
            ax.set_title(f"n = {n}", loc="left")
    left[0].legend(loc="upper right")
    left[-1].set_xlabel("z")

    # error bounds of the first few eigenvalues as n grows
    conv_ns = [200, 400, 800, 1600] + ([3200, 6400] if full else [])
    # distinct eigenvalues (the spectrum has multiplicities by the x1 <-> x2 symmetry)
    ev = np.sort(H1.finite_section_eigenvalues(1600).real)
    first = ev[np.concatenate([[True], np.diff(ev) > 1e-6])][:4]
    bounds = {f"λ ≈ {lam:.4f}": [] for lam in first}
    for n in conv_ns:
        with timed(f"error bounds n={n}"):
            for b, lam in zip(bounds.values(), first, strict=True):
                coarse = comp_spec_ub(H1, n, region=(lam - 0.02, lam + 0.02), spacing=0.005)
                fine = refine_spectrum(H1, n, coarse, levels=2)
                b.append(fine.errors.min() if len(fine) else np.nan)
    viz.plot_convergence(conv_ns, bounds, ax=right, ylabel="certified error bound",
                         title="bounds from DistSpec")
    save(fig, "fig2_quartic_2d", show)


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    main(args.full, args.show)
