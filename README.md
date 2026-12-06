# SpectralMethods

Computing spectra of infinite-dimensional operators **with error control**, in PyTorch.

`spectralmethods` implements every algorithm from

> M. J. Colbrook and A. C. Hansen, *The foundations of spectral computations via the Solvability
> Complexity Index hierarchy*, J. Eur. Math. Soc. (2022). DOI [10.4171/JEMS/1289](https://doi.org/10.4171/JEMS/1289).

These algorithms compute spectra, pseudospectra, spectral gaps, discrete spectra, multiplicities and
eigenvectors of operators on $\ell^2(\mathbb{N})$, on graphs, and of differential operators on
$\mathbb{R}^d$. Each one realises the sharpest possible classification in the SCI hierarchy. In
practice: where error control is possible, every output point comes with a bound on its distance
to the true spectrum, so the output contains no spectral pollution. Where it is provably
impossible (gaps, discrete spectra), the algorithms converge using the minimal number of limits.

![Pseudospectra of the imaginary cubic and Airy operators](docs/images/fig3_pseudospectra.png)

## Installation

```bash
git clone https://github.com/GeorgeCoote/SpectralMethods.git
cd SpectralMethods
pip install -e ".[dev]"        # or: uv pip install -e ".[dev]"
```

Requires Python ≥ 3.11 and PyTorch ≥ 2.4. Install the CUDA build of PyTorch to use a GPU (see
[Devices](#devices-and-precision)).

## Quick start

```python
import spectralmethods as sm
from spectralmethods.sci import comp_spec_ub, refine_spectrum, pseudo_spec_ub

# -d²/dx² + x² - 4x⁴ + x⁶ in the Hermite basis; its ground state is E₀ = -2 exactly
A = sm.library.anharmonic_oscillator("V1")
res = comp_spec_ub(A, 500, region=(-2.05, -1.95), spacing=0.01)
res = refine_spectrum(A, 500, res)            # zoom in locally (the algorithm is local)
print(res.points, res.errors)                 # -2.0 with a certified error bound ~1e-8

# Your own operator: banded infinite matrices, operators on Z, or polynomial PDEs
x, D = sm.pde.hermite_symbols(1)
T = sm.pde.HermiteOperator(-D[0] ** 2 + 1j * x[0] ** 3)     # PT-symmetric, non-normal
ps = pseudo_spec_ub(T, 1000, eps=1e-2, region=(-5, 30, -15, 15), spacing=0.5, method="sparse")
ps.plot()                                                   # built-in visualisation
```

Each result is a plain dataclass of numpy arrays with a `.plot()` method.

## What is implemented

| Paper (Appendix A) | Function | Problem | SCI class |
|---|---|---|---|
| `CompInvg` | `sci.comp_inv_g` | approximate inverse of the resolvent control g | — |
| `DistSpec` | `sci.DistSpec` | upper bound on ‖R(z,A)‖⁻¹ from rectangular truncations | — |
| `CompSpecUB` | `sci.comp_spec_ub` | spectrum with error bounds | Σ₁ |
| `PseudoSpecUB` | `sci.pseudo_spec_ub` | ε-pseudospectrum (guaranteed inclusion) | Σ₁ |
| `TestSpec`, `TestPseudoSpec` | `sci.spectrum_intersects`, `sci.pseudospectrum_intersects` | does Sp(A) / Sp_ε(A) meet a compact K? | Π₂ |
| `SpecGap` | `sci.spec_gap` | is the bottom of the spectrum an isolated simple eigenvalue? | Σ₂ |
| `SpecClass` | `sci.spec_class` | classify the bottom of the spectrum (4 cases) | Π₂ |
| essential spectrum tower | `sci.ess_spec` | Sp_ess(A) of bounded normal operators | height 2 |
| `DiscreteSpec`, `Multiplicity` | `sci.discrete_spec`, `sci.multiplicity` | closure of the discrete spectrum, multiplicities | Σ₂ |
| `DiscSpecEmpty` | `sci.disc_spec_empty` | is the discrete spectrum non-empty? | Σ₂ |
| `ApproxEigenvector` | `sci.approx_eigenvector` | eigenvectors with residual bounds | — |

The paper's CamelCase names are also exported as aliases (`sm.sci.CompSpecUB`, …).

**Supporting pieces**

* `operators`: operators given by their matrix elements together with the extra information the
  algorithms need: the dispersion function f(n) and bound c_n (eq. 3.9), and the resolvent control
  g (eq. 3.10). Includes banded, diagonal and finite matrices, operators on ℤ, and operator
  arithmetic. Each operator also records established *facts* (self-adjoint, normal, bounded,
  bounded below, entry accuracy), declared by you or derived from its structure and components.
  The routines check their hypotheses against them: they warn when a guarantee's assumptions are
  not established, and raise when resolvent control is needed but missing (it is never assumed;
  it is the identity only for operators known to be normal).
* `pde`: differential operators with polynomial coefficients on $L^2(\mathbb{R}^d)$, any $d$,
  expressed exactly in the tensor Hermite basis (§7.1, §10.1), using a small non-commutative
  symbolic algebra (`x[0] * D[0]` is not `D[0] * x[0]`).
* `library`: the paper's §10 examples (anharmonic oscillators V₁–V₄, $-\Delta+x_1^2x_2^2$, imaginary
  cubic and Airy operators, almost Mathieu with random perturbation) and standard models (shifts,
  Jacobi, Anderson, Hatano–Nelson).
* `viz`: plots for spectra with error discs, pseudospectral contours, DistSpec curves,
  essential/discrete spectra, convergence plots, parameter sweeps, and finite-section comparisons
  with pollution flagged.
* `verify`: interval-arithmetic certification of floating-point bounds (needs `mpmath`), in the
  spirit of the INTLAB verification in §10.
* `sci.refine_spectrum`: local zoom refinement for isolated eigenvalues.

## Examples

Each script in [`examples/`](examples) reproduces part of §10 of the paper. Run them with
`python examples/<name>.py`, adding `--full` for the paper's (slower) parameters. The
documentation renders them as a gallery, with their output and figures, each downloadable as a
script or Jupyter notebook. The figures in this README are regenerated with `--save` (examples
04 and 05).

| Script | Reproduces |
|---|---|
| `01_quickstart.py` | Jacobi operator, shift, outlying eigenvalue vs. finite section |
| `02_anharmonic_table2.py` | Table 2: anharmonic oscillators with known eigenvalues |
| `03_quartic_2d_fig2.py` | Figure 2: $-\Delta + x_1^2x_2^2$, DistSpec vs. finite section, error bounds |
| `04_pseudospectra_fig3.py` | Figure 3: pseudospectra of the imaginary cubic and Airy operators |
| `05_almost_mathieu_fig5.py` | Figure 5: discrete spectrum of the perturbed almost Mathieu operator |
| `06_towers_and_decisions.py` | Height-2 towers: TestSpec, SpecGap, SpecClass |
| `07_non_normal_hatano_nelson.py` | Non-normal operators: finite section converges to the wrong set |

Table 2 as reproduced by `02_anharmonic_table2.py`. Each entry is the computed eigenvalue ±
its certified error bound, run on a 6-core laptop CPU in seconds per entry:

| potential | exact | n = 250 | n = 500 | paper, n = 500 |
|---|---|---|---|---|
| V₁ | E₀ = −2 | −2 ± 1.4e−6 | −2 ± 6.2e−9 | −2 ± 2e−8 |
| V₂ | E₁ = −9 | −9 ± 1.6e−5 | −9 ± 1.3e−8 | −9 ± 2e−8 |
| V₃ | E₀ = 3/8 | 0.37515 ± 0.026 | 0.37507 ± 1.3e−3 | 0.375 ± 1.6e−4 |
| V₄ | E₁ = 9/8 | 1.12519 ± 0.055 | 1.12383 ± 2.8e−3 | 1.125 ± 6.0e−4 |

V₃ and V₄ have degree-10 potentials, so their truncations have entries around 10¹³. In double
precision this limits the attainable bound; the paper used quadruple precision for these. Every
bound above still contains the exact value.

![Perturbed almost Mathieu operator](docs/images/fig5_almost_mathieu.png)

**Not yet covered:** Table 3 and Figure 4 use non-polynomial coefficients (e.g. $\cos x$,
$(1+x_2^2)^{-1}$). The general-coefficient constructions of Theorems 3.3 and 3.6 (point samples
with total-variation bounds, Taylor coefficients of entire functions) are planned but not yet
implemented. The Hermite module handles polynomial coefficients exactly.

## Devices and precision

All numerical kernels are written in PyTorch and are device-agnostic:

```python
sm.set_default_device("cuda")         # or pass device="cuda" to any routine
```

The default is **CPU with complex128**. The error bounds rest on smallest singular values, which
need double precision. Consumer GPUs run float64 at 1/32–1/64 of their float32 speed. On an
RTX 3060 Laptop GPU, for example, batched complex128 SVD was 10–100× *slower* than a 6-core CPU.
Data-centre GPUs (A100/H100) have full-rate float64 and benefit from large batches of grid points.

Four singular-value kernels are available through `method=`:

* `"svd"` (default): batched dense SVD, accurate to $O(u\|B\|)$.
* `"gram"`: batched eigensolves of $B^*B$ plus a residual bound. Faster, less accurate near eigenvalues.
* `"sparse"`: CPU shift-invert Lanczos on sparse truncations. About 25× faster for large banded
  matrices, and always a valid upper bound, but loose when $\|B\|/\sigma_{\min}$ is large.
* `"cholesky"`: the paper's literal `DistSpec`, a positive-definiteness bisection with resolution 1/n.

Floating-point results are estimates, as in the paper. For rigorous bounds, pass candidate points
to `spectralmethods.verify`.

## Development

```bash
pytest                      # fast test suite
pytest -m slow              # regression tests against values from the paper
ruff check src tests
sphinx-build docs docs/_build   # documentation (pip install -e ".[docs]")
```

The pre-2026 prototype (exact `Fraction` arithmetic, callables per matrix entry) is preserved at
the git tag [`legacy-v0`](https://github.com/GeorgeCoote/SpectralMethods/tree/legacy-v0).

## Authorship and provenance

The original prototype, preserved at the tag
[`legacy-v0`](https://github.com/GeorgeCoote/SpectralMethods/tree/legacy-v0), was written by
George Coote.

The 2026 rewrite (the `spectralmethods` package, its tests, examples, documentation and figures)
was generated by Claude (Anthropic), under George Coote's direction and design decisions. Please
report any suspected discrepancy with the paper as an issue.

## Related

* [PyResDMD](https://github.com/GeorgeCoote/PyResDMD): residual DMD (Colbrook & Townsend), which
  computes spectral properties of Koopman operators from data. It uses the same PyTorch
  conventions (complex tensors, `device`/`dtype` keywords).

## License

MIT
