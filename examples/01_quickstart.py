"""Quick start: spectra with error control, and why finite section is not enough.

* The free Jacobi operator on l^2(N) (Sp = [-2, 2]).
* The unilateral shift (Sp = closed unit disc): finite section predicts Sp = {0}.
* A Jacobi operator with an eigenvalue outside [-2, 2] created by a boundary perturbation.

Run:  python examples/01_quickstart.py
"""

import matplotlib.pyplot as plt
import numpy as np
from _common import parser, save, timed

import spectralmethods as sm
from spectralmethods import library, viz
from spectralmethods.operators import BandedOperator
from spectralmethods.sci import comp_spec_ub


def main(show=False):
    with viz.style():
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # 1. Free Jacobi operator --------------------------------------------------------------
    J = library.free_jacobi()
    with timed("Jacobi"):
        res = comp_spec_ub(J, 200, region=(-3, 3), spacing=0.02)
    print(f"Jacobi: {len(res)} points in [{res.points.real.min():.3f}, "
          f"{res.points.real.max():.3f}], max error {res.error_bound:.3g}")
    res.plot(ax=axes[0], title="free Jacobi: Sp = [-2, 2]")

    # 2. Unilateral shift ------------------------------------------------------------------
    S = library.shift()
    with timed("shift"):
        res = comp_spec_ub(S, 80, region=(-1.4, 1.4, -1.4, 1.4), spacing=0.04)
    t = np.linspace(0, 2 * np.pi, 400)
    axes[1].plot(np.cos(t), np.sin(t), color=viz.COLORS["exact"], lw=1, ls=":")
    res.plot(ax=axes[1], finite_section=S.finite_section_eigenvalues(80), show_errors=False,
             title="unilateral shift: Sp = closed unit disc")

    # 3. Perturbed Jacobi with an outlying eigenvalue ------------------------------------
    # a_{00} = 3 creates an eigenvalue at 3 + 1/3 outside the essential spectrum [-2, 2]
    A = BandedOperator({-1: 1.0, 1: 1.0, 0: lambda i: 3.0 * (i == 0)}, hermitian=True)
    with timed("perturbed Jacobi"):
        res = comp_spec_ub(A, 200, region=(-3, 4), spacing=0.02)
        fine = sm.sci.refine_spectrum(A, 200, comp_spec_ub(A, 200, region=(3.2, 3.5),
                                                            spacing=0.01), levels=3)
    k = np.argmin(np.abs(fine.points - 10 / 3))
    print(f"outlying eigenvalue: {fine.points[k].real:.12f} +/- {fine.errors[k]:.1e} "
          f"(exact 10/3 = {10 / 3:.12f})")
    viz.compare_with_finite_section(A, 200, res, ax=axes[2])
    axes[2].set_title("Jacobi + boundary perturbation", loc="left")
    save(fig, "quickstart", show)


if __name__ == "__main__":
    main(parser(__doc__).parse_args().show)
