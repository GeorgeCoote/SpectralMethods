r"""Algorithms from M. J. Colbrook & A. C. Hansen, *The foundations of spectral computations via
the Solvability Complexity Index hierarchy*, J. Eur. Math. Soc. (2022), DOI 10.4171/JEMS/1289.

=========================  ====================================  ===========  ===================
Paper routine              Function                              SCI class    Theorem
=========================  ====================================  ===========  ===================
``CompInvg``               :func:`comp_inv_g`                    --           eq. (6.3)
``DistSpec``               :class:`DistSpec`                     --           Thm 6.7
``CompSpecUB``             :func:`comp_spec_ub`                  Sigma_1      Thm 3.8 (3.3, 3.6)
``PseudoSpecUB``           :func:`pseudo_spec_ub`                Sigma_1      Thm 3.8
``TestSpec``               :func:`spectrum_intersects`           Pi_2         Thm 3.10
``TestPseudoSpec``         :func:`pseudospectrum_intersects`     Pi_2         Thm 3.10
``SpecGap``                :func:`spec_gap`                      Sigma_2      Thm 3.13
``SpecClass``              :func:`spec_class`                    Pi_2         Thm 3.13
(ess. spectrum tower)      :func:`ess_spec`                      height 2     proof of Thm 3.15
``DiscreteSpec``           :func:`discrete_spec`                 Sigma_2      Thm 3.15
``Multiplicity``           :func:`multiplicity`                  height 2     Thm 3.15
``DiscSpecEmpty``          :func:`disc_spec_empty`               Sigma_2      Thm 3.15
``ApproxEigenvector``      :func:`approx_eigenvector`            --           Thm 3.16
=========================  ====================================  ===========  ===================

The paper's CamelCase names are also exported as aliases (``CompSpecUB is comp_spec_ub``).
"""

from .bottom import FiniteSectionEigenvalues, spec_class, spec_gap
from .decision import (
    Box,
    Disc,
    PointSet,
    discretise_compact_set,
    pseudospectrum_intersects,
    spectrum_intersects,
)
from .discrete import (
    approx_eigenvector,
    cluster_points,
    disc_spec_empty,
    discrete_spec,
    multiplicity,
)
from .distspec import DistSpec, comp_inv_g, dist_spec, dist_spec_reference
from .essential import ess_spec, mu_restricted
from .spectrum import (
    comp_spec_ub,
    evaluate_field,
    make_lattice,
    pseudo_spec_ub,
    refine_spectrum,
)

# Aliases with the names used in the paper's pseudocode (Appendix A).
CompInvg = comp_inv_g
CompSpecUB = comp_spec_ub
PseudoSpecUB = pseudo_spec_ub
TestSpec = spectrum_intersects
TestPseudoSpec = pseudospectrum_intersects
SpecGap = spec_gap
SpecClass = spec_class
DiscreteSpec = discrete_spec
Multiplicity = multiplicity
DiscSpecEmpty = disc_spec_empty
ApproxEigenvector = approx_eigenvector

__all__ = [
    "DistSpec",
    "dist_spec",
    "dist_spec_reference",
    "comp_inv_g",
    "comp_spec_ub",
    "pseudo_spec_ub",
    "refine_spectrum",
    "make_lattice",
    "evaluate_field",
    "Box",
    "Disc",
    "PointSet",
    "discretise_compact_set",
    "spectrum_intersects",
    "pseudospectrum_intersects",
    "FiniteSectionEigenvalues",
    "spec_gap",
    "spec_class",
    "ess_spec",
    "mu_restricted",
    "cluster_points",
    "discrete_spec",
    "multiplicity",
    "disc_spec_empty",
    "approx_eigenvector",
    "CompInvg",
    "CompSpecUB",
    "PseudoSpecUB",
    "TestSpec",
    "TestPseudoSpec",
    "SpecGap",
    "SpecClass",
    "DiscreteSpec",
    "Multiplicity",
    "DiscSpecEmpty",
    "ApproxEigenvector",
]
