r"""Ready-made operators: the examples of Section 10 of Colbrook & Hansen and other standard
test cases.

Each function returns an :class:`~spectralmethods.operators.Operator` with known dispersion
(and correct resolvent control where it is known), ready to pass to the algorithms in
:mod:`spectralmethods.sci`.

=====================================  ====================================================
Function                               Operator
=====================================  ====================================================
:func:`anharmonic_oscillator`          :math:`-d^2/dx^2+V_k(x)`, potentials of Table 2
:func:`quartic_product_2d`             :math:`H_1=-\Delta+x_1^2x_2^2` (Figure 2)
:func:`imaginary_cubic`                :math:`-d^2/dx^2+ix^3` (Figure 3, PT-symmetric)
:func:`imaginary_airy`                 :math:`-d^2/dx^2+ix` (Figure 3, empty spectrum)
:func:`harmonic_oscillator`            :math:`-\Delta+|x|^2` in :math:`d` dimensions
:func:`almost_mathieu`                 :math:`u_{x-1}+u_{x+1}+2\lambda\cos(2\pi\alpha x+\theta)u_x`
                                       (+ decaying random potential, Figure 5)
:func:`free_jacobi`                    discrete Laplacian on :math:`\mathbb{N}` or :math:`\mathbb{Z}`
:func:`shift`                          unilateral / bilateral shift
:func:`hatano_nelson`                  non-Hermitian Anderson model on :math:`\mathbb{Z}`
:func:`anderson`                       Anderson model on :math:`\mathbb{Z}`
=====================================  ====================================================
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .operators import BandedOperator, BiInfiniteBandedOperator
from .operators.base import IdentityControl, Operator
from .pde import HermiteOperator, hermite_symbols, laplacian

__all__ = [
    "ANHARMONIC_GROUND_STATES",
    "anharmonic_oscillator",
    "quartic_product_2d",
    "imaginary_cubic",
    "imaginary_airy",
    "harmonic_oscillator",
    "almost_mathieu",
    "free_jacobi",
    "shift",
    "hatano_nelson",
    "anderson",
    "random_site_potential",
]

#: Exact eigenvalues from Table 2 of the paper: name -> (level index, eigenvalue).
ANHARMONIC_GROUND_STATES = {
    "V1": (0, -2.0),
    "V2": (1, -9.0),
    "V3": (0, 3.0 / 8.0),
    "V4": (1, 9.0 / 8.0),
}


def anharmonic_oscillator(potential: str | dict[int, float]) -> HermiteOperator:
    r"""Anharmonic oscillator :math:`-d^2/dx^2+V(x)` on :math:`L^2(\mathbb{R})`.

    ``potential`` is one of ``"V1"``-``"V4"`` from Section 10.1.1 (exact eigenvalues in
    :data:`ANHARMONIC_GROUND_STATES`)

    * :math:`V_1=x^2-4x^4+x^6` (:math:`E_0=-2`),
    * :math:`V_2=4x^2-6x^4+x^6` (:math:`E_1=-9`),
    * :math:`V_3=\frac{105}{64}x^2-\frac{43}{8}x^4+x^6-x^8+x^{10}` (:math:`E_0=3/8`),
    * :math:`V_4=\frac{169}{64}x^2-\frac{59}{8}x^4+x^6-x^8+x^{10}` (:math:`E_1=9/8`),

    or a dict ``{power: coefficient}`` for a general polynomial potential.

    The operator is declared self-adjoint (Faris-Lavine, Section 10.1.1) and, when the leading
    power of :math:`V` is even with a positive coefficient (so that :math:`V` is bounded
    below), bounded below.
    """
    table = {
        "V1": {2: 1.0, 4: -4.0, 6: 1.0},
        "V2": {2: 4.0, 4: -6.0, 6: 1.0},
        "V3": {2: 105 / 64, 4: -43 / 8, 6: 1.0, 8: -1.0, 10: 1.0},
        "V4": {2: 169 / 64, 4: -59 / 8, 6: 1.0, 8: -1.0, 10: 1.0},
    }
    name = potential if isinstance(potential, str) else None
    coeffs = table[potential] if isinstance(potential, str) else dict(potential)
    x, D = hermite_symbols(1)
    V = 0 * x[0]
    for p, c in coeffs.items():
        V = V + c * x[0] ** int(p)
    powers = {int(p): c for p, c in coeffs.items() if c != 0}
    top = max(powers, default=0)
    bounded_below = top == 0 or (top % 2 == 0 and powers[top] > 0)
    return HermiteOperator(-D[0] ** 2 + V, hermitian=True, bounded_below=bounded_below,
                           name=name or "anharmonic")


def quartic_product_2d() -> HermiteOperator:
    r""":math:`H_1=-\Delta+x_1^2x_2^2` on :math:`L^2(\mathbb{R}^2)` (Figure 2): the potential
    does not blow up in every direction, yet the resolvent is compact."""
    x, _ = hermite_symbols(2)
    return HermiteOperator(-laplacian(2) + x[0] ** 2 * x[1] ** 2, hermitian=True,
                           lower_bound=0.0, name="-Δ + x1²x2²")


def imaginary_cubic() -> HermiteOperator:
    r"""The imaginary cubic oscillator :math:`-d^2/dx^2+ix^3` (Figure 3, left).

    Non-normal with compact resolvent and simple real positive eigenvalues; no resolvent control
    is known, so none is attached: use :func:`~spectralmethods.sci.pseudo_spec_ub`
    (``comp_spec_ub`` raises unless a valid ``resolvent_control`` is set).
    """
    x, D = hermite_symbols(1)
    return HermiteOperator(-D[0] ** 2 + 1j * x[0] ** 3, hermitian=False, name="-d²/dx² + ix³")


def imaginary_airy() -> HermiteOperator:
    r"""The imaginary Airy operator :math:`-d^2/dx^2+ix` (Figure 3, right): empty spectrum,
    resolvent norm depending only on :math:`\operatorname{Re}z` and growing exponentially."""
    x, D = hermite_symbols(1)
    return HermiteOperator(-D[0] ** 2 + 1j * x[0], hermitian=False, name="-d²/dx² + ix")


def harmonic_oscillator(dim: int = 1) -> HermiteOperator:
    r""":math:`-\Delta+|x|^2` on :math:`L^2(\mathbb{R}^d)`: eigenvalues :math:`2k+d`, so it is
    bounded below by :math:`d`."""
    x, _ = hermite_symbols(dim)
    V = x[0] ** 2
    for i in range(1, dim):
        V = V + x[i] ** 2
    return HermiteOperator(-laplacian(dim) + V, hermitian=True, lower_bound=float(dim),
                           name=f"harmonic ({dim}d)")


def random_site_potential(
    amplitude: float = 2.0, decay: bool = True, seed: int | None = 0, size: int = 1 << 16
):
    r"""A random potential :math:`V(x)=V_x/(|x|+1)` (eq. (10.2)) with :math:`V_x` i.i.d.
    uniform on :math:`[-\mathrm{amplitude},\mathrm{amplitude}]`, as a vectorised function of
    the site :math:`x\in\mathbb{Z}` (sites with :math:`|x|\ge` ``size/2`` get :math:`V=0`).
    With ``decay=False`` the potential is :math:`V_x` itself (Anderson-type).

    The returned function has an attribute ``sup`` (:math:`\ge\sup_x|V(x)|`), used by
    :func:`almost_mathieu` to derive a norm bound."""
    rng = np.random.default_rng(seed)
    vals = torch.as_tensor(rng.uniform(-amplitude, amplitude, size))
    half = size // 2

    def V(x: torch.Tensor) -> torch.Tensor:
        x = torch.as_tensor(x)
        idx = (x + half).clamp(0, size - 1)
        v = vals.to(x.device)[idx]
        v = torch.where(x.abs() < half, v, torch.zeros_like(v))
        return v / (x.abs() + 1) if decay else v

    V.sup = float(abs(amplitude))
    return V


def almost_mathieu(
    alpha: float,
    lam: float = 1.0,
    theta: float = 0.0,
    perturbation=None,
) -> BiInfiniteBandedOperator:
    r"""Almost Mathieu operator on :math:`\ell^2(\mathbb{Z})` (Section 10.3),

    .. math:: (H_\alpha u)_x = u_{x-1}+u_{x+1}+2\lambda\cos(2\pi\alpha x+\theta)u_x + V(x)u_x.

    ``perturbation`` is an optional real potential ``V(x)`` (vectorised in the site ``x``), e.g.
    :func:`random_site_potential` which reproduces eq. (10.2) and creates discrete spectrum
    in the gaps without changing the essential spectrum.

    The operator is declared self-adjoint, with norm bound :math:`2+2|\lambda|+\sup|V|` when
    the perturbation is absent or has a ``sup`` attribute (as :func:`random_site_potential`
    does); otherwise boundedness is not established.
    """

    def diag(x: torch.Tensor) -> torch.Tensor:
        v = 2 * lam * torch.cos(2 * math.pi * alpha * x.double() + theta)
        if perturbation is not None:
            v = v + perturbation(x)
        return v

    sup_v = 0.0 if perturbation is None else getattr(perturbation, "sup", None)
    norm = None if sup_v is None else 2.0 + 2.0 * abs(lam) + sup_v
    return BiInfiniteBandedOperator(
        {-1: 1.0, 1: 1.0, 0: diag}, hermitian=True, norm_bound=norm,
        name=f"almost Mathieu α={alpha:g}",
    )


def free_jacobi(bilateral: bool = False) -> Operator:
    r"""Free Jacobi operator :math:`u_{x-1}+u_{x+1}` with spectrum :math:`[-2,2]`, on
    :math:`\ell^2(\mathbb{N})` (default) or :math:`\ell^2(\mathbb{Z})`."""
    if bilateral:
        return BiInfiniteBandedOperator({-1: 1.0, 1: 1.0}, hermitian=True, name="free Jacobi (Z)")
    return BandedOperator({-1: 1.0, 1: 1.0}, hermitian=True, name="free Jacobi (N)")


def shift(bilateral: bool = False) -> Operator:
    r"""Shift :math:`e_j\mapsto e_{j+1}`. Unilateral (on :math:`\mathbb{N}`): non-normal,
    spectrum the closed unit disc. Bilateral (on :math:`\mathbb{Z}`): unitary, spectrum the unit
    circle.

    The bilateral shift is declared normal. The unilateral shift is not normal, but
    :math:`\|R(z,S)\|^{-1}=\operatorname{dist}(z,\operatorname{Sp}(S))` still holds (it is
    an isometry, hence hyponormal), so it carries the identity resolvent control explicitly.
    Both have norm 1 (derived).
    """
    if bilateral:
        return BiInfiniteBandedOperator({-1: 1.0}, normal=True, name="bilateral shift")
    return BandedOperator({-1: 1.0}, resolvent_control=IdentityControl(), name="unilateral shift")


def hatano_nelson(
    g: float = 0.5, disorder: float = 0.0, seed: int | None = 0
) -> BiInfiniteBandedOperator:
    r"""Hatano-Nelson (non-Hermitian Anderson) model on :math:`\ell^2(\mathbb{Z})`,

    .. math:: (Hu)_x = e^{g}u_{x+1} + e^{-g}u_{x-1} + V_xu_x,

    with :math:`V_x` uniform on :math:`[-\text{disorder}/2,\text{disorder}/2]`. Without
    disorder the operator is normal (a function of the bilateral shift) with spectrum the
    ellipse :math:`\{e^{g+i\theta}+e^{-g-i\theta}\}`, while its square truncations are
    extremely non-normal and have real spectra: finite section converges to the wrong set.
    Without disorder it is therefore declared normal (which implies the identity resolvent
    control). With disorder the operator is non-normal and no control is attached: use
    pseudospectra, or set ``resolvent_control`` yourself for spectral error bounds. The norm
    bound :math:`e^g+e^{-g}+\text{disorder}/2` holds in both cases.
    """
    diags: dict = {1: math.exp(g), -1: math.exp(-g)}
    if disorder:
        diags[0] = random_site_potential(disorder / 2, decay=False, seed=seed)
    return BiInfiniteBandedOperator(
        diags, normal=not disorder, norm_bound=math.exp(g) + math.exp(-g) + abs(disorder) / 2,
        name=f"Hatano-Nelson g={g:g}",
    )


def anderson(disorder: float = 1.0, seed: int | None = 0) -> BiInfiniteBandedOperator:
    r"""Anderson model :math:`u_{x-1}+u_{x+1}+V_xu_x` on :math:`\ell^2(\mathbb{Z})` with
    :math:`V_x` uniform on :math:`[-\text{disorder}/2,\text{disorder}/2]` (self-adjoint, norm
    at most :math:`2+\text{disorder}/2`)."""
    return BiInfiniteBandedOperator(
        {-1: 1.0, 1: 1.0, 0: random_site_potential(disorder / 2, decay=False, seed=seed)},
        hermitian=True,
        norm_bound=2.0 + abs(disorder) / 2,
        name=f"Anderson W={disorder:g}",
    )
