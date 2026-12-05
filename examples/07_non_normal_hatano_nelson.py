"""Non-normal operators: the Hatano-Nelson model and the failure of finite section.

    (H u)_x = e^{g} u_{x+1} + e^{-g} u_{x-1},   x in Z.

The operator is normal and its spectrum is the ellipse {e^{g+it} + e^{-g-it}}. Every square
truncation, however, is similar to a symmetric tridiagonal matrix and has *real* eigenvalues in
[-2, 2], so finite section converges to the wrong set. (In floating point the computed
eigenvalues of the truncations even scatter onto a spurious curve, because the truncations are
exponentially non-normal.) PseudoSpecUB uses rectangular truncations and certifies the true
pseudospectra, which are neighbourhoods of the ellipse.

Run:  python examples/07_non_normal_hatano_nelson.py
"""

import matplotlib.pyplot as plt
import numpy as np
from _common import parser, save, timed

from spectralmethods import library, viz
from spectralmethods.sci import pseudo_spec_ub


def main(show=False):
    g = 0.5
    H = library.hatano_nelson(g)
    with timed("pseudospectra"):
        res = pseudo_spec_ub(H, 300, 1e-1, region=(-3, 3, -1.6, 1.6), spacing=0.05)
    with viz.style():
        fig, ax = plt.subplots(figsize=(8, 5))
    res.plot(ax=ax, levels=[1e-3, 1e-2, 1e-1, 3e-1],
             title=r"Hatano–Nelson, $g=0.5$: certified $\epsilon$-pseudospectra")
    t = np.linspace(0, 2 * np.pi, 400)
    ell = np.exp(g + 1j * t) + np.exp(-g - 1j * t)
    ax.plot(ell.real, ell.imag, color=viz.COLORS["exact"], ls=":", lw=1.2, label="Sp(H)")
    fs = H.finite_section_eigenvalues(300)
    ax.scatter(fs.real, fs.imag, marker="x", s=12, color=viz.COLORS["pollution"],
               label="finite section (floating point)", zorder=5)
    viz.legend(ax)
    save(fig, "hatano_nelson", show)


if __name__ == "__main__":
    main(parser(__doc__).parse_args().show)
