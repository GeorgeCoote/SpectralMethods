r"""
Towers of algorithms: decision problems that need two limits
============================================================

Some spectral problems cannot be solved in one limit. The Solvability Complexity Index
hierarchy makes this precise: Theorems 3.10 and 3.13 of Colbrook & Hansen show that

* "does the spectrum meet a compact set :math:`K`?",
* "is the bottom of the spectrum an isolated simple eigenvalue?" (the spectral gap problem),
* "classify the bottom of the spectrum",

can be solved by a *tower* of algorithms :math:`\Gamma_{n_2, n_1}`, with the answer reached as
:math:`\lim_{n_2\to\infty}\lim_{n_1\to\infty}\Gamma_{n_2,n_1}`, but by nothing simpler. In
particular, no finite computation can tell whether :math:`n_1` and :math:`n_2` are large
enough: these answers come without error control.

The tables below show :math:`\Gamma_{n_2,n_1}` (1 = yes, 0 = no). Read each row (fixed
:math:`n_2`) from left to right to see the first limit, then down the columns for the second.

Run it as a script with ``python examples/06_towers_and_decisions.py``.
"""

import torch

from spectralmethods import library
from spectralmethods.operators import DiagonalOperator
from spectralmethods.sci import Box, spec_class, spec_gap, spectrum_intersects


def table(f, n2s, n1s):
    """Print the tower f(n1, n2) with one row per n2."""
    print("n2 \\ n1 ".ljust(9) + "".join(f"{n1:>6}" for n1 in n1s))
    for n2 in n2s:
        print(f"{n2:<9}" + "".join(f"{int(f(n1, n2)):>6}" for n1 in n1s))


# %%
# Does the spectrum meet :math:`K`?
# ---------------------------------
# Take :math:`A = \operatorname{diag}(1, 1/2, 1/3, \dots)`, whose spectrum is
# :math:`\{1/k\} \cup \{0\}`. :func:`~spectralmethods.sci.spectrum_intersects` (``TestSpec``)
# answers "yes" when the bound on :math:`\operatorname{dist}(z, \operatorname{Sp}(A))` at
# some point :math:`z` of a discretisation of :math:`K` falls below :math:`2^{-n_2}`.
#
# :math:`K = [0.3, 0.32]` misses the spectrum: the nearest points are :math:`1/3`, at
# distance :math:`0.0133`, and :math:`1/4`. Each row converges at once in :math:`n_1`, but for
# :math:`n_2 \le 6` to the wrong answer, because the threshold :math:`2^{-n_2} \ge 0.0156` is
# larger than that distance. Only from :math:`n_2 = 7` is the answer right, and nothing in the
# first six rows warns that it is wrong.

D = DiagonalOperator(lambda i: 1.0 / (i + 1), real=True)
K = Box(0.3, 0.32)
table(lambda n1, n2: spectrum_intersects(D, K, n1, n2).answer, range(2, 9), [4, 8, 16, 32, 64])

# %%
# :math:`K = [0.24, 0.26]` contains :math:`1/4`, and every entry is "yes".

K = Box(0.24, 0.26)
table(lambda n1, n2: spectrum_intersects(D, K, n1, n2).answer, range(2, 9), [4, 8, 16, 32, 64])

# %%
# The spectral gap problem
# ------------------------
# :func:`~spectralmethods.sci.spec_gap` (``SpecGap``, Algorithm 4) works with the gap
# :math:`\mu_2 - \mu_1` between the two lowest eigenvalues of the finite sections
# :math:`P_kAP_k`. It takes the largest :math:`k \le n_1` whose gap is either above
# :math:`1/n_2` (answer "yes") or below :math:`1/(2n_2)` (answer "no"). Gaps in between are
# skipped, which stops the first limit from oscillating.
#
# For the harmonic oscillator :math:`-d^2/dx^2 + x^2` the bottom of the spectrum is the simple
# eigenvalue 1 and the next is 3, so every entry is "yes".

table(lambda n1, n2: spec_gap(library.harmonic_oscillator(), n1, n2).answer, range(1, 7),
      [2, 8, 32, 128, 512])

# %%
# For the free Jacobi operator the bottom of the spectrum, :math:`-2`, lies in the essential
# spectrum :math:`[-2, 2]`, so the answer is "no". Small finite sections still show a gap, so
# every row starts with "yes" and switches to "no" once the gap of the truncations has closed.
# The larger :math:`n_2`, the longer that takes.

table(lambda n1, n2: spec_gap(library.free_jacobi(), n1, n2).answer, range(1, 7),
      [2, 8, 32, 128, 512])

# %%
# Classifying the bottom of the spectrum
# --------------------------------------
# :func:`~spectralmethods.sci.spec_class` (``SpecClass``, Algorithm 5) decides which of four
# cases holds for :math:`a = \inf\operatorname{Sp}(A)`:
#
# 1. :math:`a` is a discrete eigenvalue of multiplicity one;
# 2. :math:`a` is a discrete eigenvalue of multiplicity greater than one;
# 3. :math:`a` is in the essential spectrum but isolated in the spectrum;
# 4. :math:`a` is a cluster point of the spectrum.
#
# One diagonal operator for each case:
#
# 1. :math:`\operatorname{diag}(-1, 1, 1/2, 1/3, \dots)`: :math:`-1` is a simple eigenvalue;
# 2. :math:`\operatorname{diag}(-1, -1, 1/2, 1/3, \dots)`: :math:`-1` has multiplicity two;
# 3. :math:`\operatorname{diag}(0, 1, 0, 1, \dots)`: :math:`0` has infinite multiplicity;
# 4. :math:`\operatorname{diag}(1, 1/2, 1/3, \dots)`: the eigenvalues accumulate at :math:`0`.

ops = {
    1: lambda i: torch.where(i == 0, -1.0, 1.0 / i.clamp(min=1)),
    2: lambda i: torch.where(i < 2, -1.0, 1.0 / i.clamp(min=1)),
    3: lambda i: torch.where(i % 2 == 0, 0.0, 1.0),
    4: lambda i: 1.0 / (i + 1.0),
}
print("n1 = 40, n2 = 4")
for expected, d in ops.items():
    A = DiagonalOperator(d, real=True, norm_bound=1.0)  # bounded, hence bounded below
    got = spec_class(A, 40, 4, region=(-2, 2), spacing=0.01, k_values=[10, 20, 40]).answer
    print(f"  case {expected}: computed {got}")
