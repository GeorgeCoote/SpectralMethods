"""Figure 5 of Colbrook & Hansen: discrete spectrum of a perturbed almost Mathieu operator.

    (H_alpha u)_x = u_{x-1} + u_{x+1} + 2 cos(2 pi alpha x) u_x + V(x) u_x,   x in Z,

with the compact random perturbation V(x) = V_x / (|x| + 1), V_x ~ U[-2, 2] (eq. (10.2)). The
perturbation leaves the essential spectrum (the Hofstadter butterfly) unchanged but creates
discrete eigenvalues in the gaps. For each alpha we compute

* finite-section eigenvalues (top panel), split into those confirmed by the certified
  spectrum computation and spurious ones ("spectral pollution");
* CompSpecUB (certified spectrum) and DiscreteSpec, which separates the discrete spectrum from
  the essential spectrum (bottom panel).

Run:  python examples/05_almost_mathieu_fig5.py [--full]
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from _common import parser, save, timed

from spectralmethods import library, viz
from spectralmethods.sci import DistSpec, comp_spec_ub, discrete_spec, ess_spec


def main(full=False, show=False):
    alphas = np.linspace(0.0, 1.0, 101 if full else 26)[1:-1]
    n = 400 if full else 200
    h = 0.005 if full else 0.02
    n2 = 6
    V = library.random_site_potential(2.0, decay=True, seed=1)
    fs_ok, fs_bad, spec, disc = [], [], [], []
    for a in alphas:
        H = library.almost_mathieu(a, 1.0, perturbation=V)
        with timed(f"alpha={a:.3f}"):
            res = comp_spec_ub(H, n, region=(-5, 5), spacing=h)
            ess = ess_spec(H, n, n2, region=(-5, 5), threshold=0.05, square_width=2 * h,
                           samples_per_square=2, j_values=range(n // 5, n + 1, n // 10))
            d = discrete_spec(H, n, n2, spectrum=res, essential=ess, max_k=n2)
            fs = np.sort(H.finite_section_eigenvalues(n).real)
            err = DistSpec(H, n).error_bound(torch.as_tensor(fs.astype(complex))).numpy()
        ok = err <= 0.02
        fs_ok.append(fs[ok])
        fs_bad.append(fs[~ok])
        spec.append(res.points.real)
        disc.append(d.points.real)
        print(f"   {len(d)} discrete eigenvalues, {int((~ok).sum())} polluted finite-section "
              "eigenvalues")

    with viz.style():
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 12), sharex=True,
                                          gridspec_kw={"hspace": 0.35})
    viz.plot_parameter_sweep(alphas, fs_ok, ax=top, highlight=fs_bad,
                             labels=("finite section (reliable)", "finite section (pollution)"),
                             highlight_color=viz.COLORS["pollution"], title="finite section")
    viz.plot_parameter_sweep(alphas, spec, ax=bottom, highlight=disc,
                             labels=("CompSpecUB (spectrum)", "DiscreteSpec"),
                             title="CompSpecUB + DiscreteSpec")
    save(fig, "fig5_almost_mathieu", show)


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    main(args.full, args.show)
