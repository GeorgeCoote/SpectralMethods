"""Towers of algorithms: decision problems that need two limits.

Theorems 3.10 and 3.13 show that "does the spectrum meet K?", "is the bottom of the spectrum
gapped?" and "classify the bottom of the spectrum" can only be solved with towers of height
two. This script prints the tower Gamma_{n2, n1} as a table: read each row (fixed n2) from
left to right to see the first limit, then down the columns for the second.

Run:  python examples/06_towers_and_decisions.py
"""

import torch
from _common import parser

from spectralmethods import library
from spectralmethods.operators import DiagonalOperator
from spectralmethods.sci import Box, spec_class, spec_gap, spectrum_intersects


def table(title, f, n2s, n1s):
    print(f"\n{title}\n" + "n2 \\ n1 ".ljust(9) + "".join(f"{n1:>6}" for n1 in n1s))
    for n2 in n2s:
        row = [f(n1, n2) for n1 in n1s]
        print(f"{n2:<9}" + "".join(f"{int(v):>6}" for v in row))


def main():
    # 1. TestSpec for A = diag(1, 1/2, 1/3, ...): K = [0.3, 0.32] misses the spectrum
    #    (1/3 = 0.333..., 1/4 = 0.25), while K = [0.24, 0.26] contains 1/4.
    D = DiagonalOperator(lambda i: 1.0 / (i + 1), real=True)
    for K in [Box(0.3, 0.32), Box(0.24, 0.26)]:
        table(f"TestSpec: does Sp(diag(1/(i+1))) meet [{K.xmin}, {K.xmax}]?",
              lambda n1, n2, K=K: spectrum_intersects(D, K, n1, n2).answer,
              range(2, 9), [4, 8, 16, 32, 64])

    # 2. SpecGap for the harmonic oscillator (gapped) and a Jacobi operator (gapless)
    for A, name in [(library.harmonic_oscillator(), "harmonic oscillator"),
                    (library.free_jacobi(), "free Jacobi")]:
        table(f"SpecGap: is the bottom of Sp({name}) an isolated simple eigenvalue?",
              lambda n1, n2, A=A: spec_gap(A, n1, n2).answer, range(1, 7), [2, 8, 32, 128, 512])

    # 3. SpecClass for four diagonal operators, one per class
    ops = {
        1: lambda i: torch.where(i == 0, -1.0, 1.0 / i.clamp(min=1)),
        2: lambda i: torch.where(i < 2, -1.0, 1.0 / i.clamp(min=1)),
        3: lambda i: torch.where(i % 2 == 0, 0.0, 1.0),
        4: lambda i: 1.0 / (i + 1.0),
    }
    print("\nSpecClass (n1 = 40, n2 = 4):")
    for expected, d in ops.items():
        A = DiagonalOperator(d, real=True, norm_bound=1.0)  # bounded => bounded below
        got = spec_class(A, 40, 4, region=(-2, 2), spacing=0.01, k_values=[10, 20, 40]).answer
        print(f"  expected class {expected}: computed {got}")


if __name__ == "__main__":
    parser(__doc__).parse_args()
    main()
