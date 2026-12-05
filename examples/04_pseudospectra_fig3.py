"""Figure 3 of Colbrook & Hansen: certified pseudospectra of PT-symmetric operators.

Left: the imaginary cubic oscillator -d^2/dx^2 + i x^3 (compact resolvent, real eigenvalues,
strongly non-normal). Right: the imaginary Airy operator -d^2/dx^2 + i x, whose spectrum is
*empty* while its pseudospectra are huge; every eigenvalue that finite section produces is
spurious (at n = 1000 they lie near Im z = +-40, hence the tall window). The true level sets of
the Airy resolvent norm are vertical lines; near Im z = +-40 the truncation is not yet large
enough and the certified contours bend inwards. They remain valid, because the computed values
are upper bounds on the reciprocal resolvent norm.

Every contour level eps encloses lattice points guaranteed to lie in Sp_eps. We use the
sparse kernel for speed: it returns upper bounds on the reciprocal resolvent norm, so the
pseudospectral inclusions remain valid.

Run:  python examples/04_pseudospectra_fig3.py [--full]
"""

import matplotlib.pyplot as plt
import numpy as np
from _common import parser, save, timed

from spectralmethods import library, viz
from spectralmethods.sci import pseudo_spec_ub

# eigenvalues of the imaginary cubic oscillator (Bender & Boettcher)
CUBIC_EIGS = [1.1562671, 4.1092288, 7.5622739, 11.3144218, 15.2915537, 19.4515291,
              23.7667405, 28.2175249]


def main(full=False, show=False):
    n = 1000
    h = 0.25 if full else 0.5
    with viz.style():
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    A = library.imaginary_cubic()
    with timed("imaginary cubic"):
        res = pseudo_spec_ub(A, n, 1e-2, region=(-5, 30, -15, 15), spacing=h, method="sparse")
    res.plot(ax=axes[0], levels=10.0 ** np.arange(-5, 2), eigenvalues=CUBIC_EIGS,
             title=r"$-d^2/dx^2+ix^3$: certified $\epsilon$-pseudospectra")

    B = library.imaginary_airy()
    with timed("imaginary Airy"):
        res = pseudo_spec_ub(B, n, 1e-2, region=(0, 5.5, -45, 45), spacing=h, method="sparse")
    res.plot(ax=axes[1], levels=10.0 ** np.arange(-6, 1),
             title=r"$-d^2/dx^2+ix$: empty spectrum", equal_aspect=False)
    fs = B.finite_section_eigenvalues(n)
    fs = fs[(fs.real < 5.5) & (np.abs(fs.imag) < 45)]
    axes[1].scatter(fs.real, fs.imag, marker="x", s=24, color=viz.COLORS["pollution"],
                    label="finite section", zorder=5)
    viz.legend(axes[1])
    print(f"finite section of the Airy operator: {len(fs)} spurious eigenvalues in view")
    save(fig, "fig3_pseudospectra", show)


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    main(args.full, args.show)
