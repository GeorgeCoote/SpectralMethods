"""Table 2 of Colbrook & Hansen: anharmonic oscillators with known eigenvalues.

For each potential V_k we run CompSpecUB on a small window around the known eigenvalue and
then refine locally (the algorithm is local), reporting the certified error bound E(n, z).

Notes
-----
For V3 and V4 (degree 10 potentials) the truncated matrices have entries of size ~1e13 at
n = 500, so double precision limits the attainable bound; the paper switched to quadruple
precision for these. The bounds computed here are still valid, just less tight.

Run:  python examples/02_anharmonic_table2.py [--full]
"""

import numpy as np
from _common import parser, timed

from spectralmethods import library
from spectralmethods.sci import comp_spec_ub, refine_spectrum


def run(ns=(250, 500), levels=4):
    rows = []
    for name, (level, exact) in library.ANHARMONIC_GROUND_STATES.items():
        A = library.anharmonic_oscillator(name)
        row = [name, f"E_{level} = {exact:g}"]
        for n in ns:
            with timed(f"{name}, n={n}"):
                coarse = comp_spec_ub(A, n, region=(exact - 0.05, exact + 0.05), spacing=0.01)
                fine = refine_spectrum(A, n, coarse, levels=levels)
            k = int(np.argmin(np.abs(fine.points - exact)))
            z, e = fine.points[k].real, fine.errors[k]
            assert abs(z - exact) <= e + 1e-14, "error bound violated!"
            row.append(f"{z:.10g} ± {e:.2g}")
        rows.append(row)
    header = ["potential", "exact"] + [f"n = {n}" for n in ns]
    widths = [max(len(r[i]) for r in rows + [header]) for i in range(len(header))]
    line = " | ".join(h.ljust(w) for h, w in zip(header, widths, strict=True))
    print("\n" + line + "\n" + "-" * len(line))
    for r in rows:
        print(" | ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)))
    return rows


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    run(ns=(500, 1000) if args.full else (250, 500))
