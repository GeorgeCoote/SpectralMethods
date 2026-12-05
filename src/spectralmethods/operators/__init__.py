"""Operators on l^2(N) described by matrix elements, dispersion and resolvent control."""

from .banded import (
    BandedOperator,
    BiInfiniteBandedOperator,
    DiagonalOperator,
    MatrixOperator,
    n_to_z,
    z_to_n,
)
from .base import (
    AdjointOperator,
    FunctionControl,
    FunctionOperator,
    IdentityControl,
    IdentityOperator,
    LinearControl,
    MissingResolventControl,
    Operator,
    ResolventControl,
    ScaledOperator,
    SumOperator,
)

__all__ = [
    "Operator",
    "FunctionOperator",
    "AdjointOperator",
    "SumOperator",
    "ScaledOperator",
    "IdentityOperator",
    "BandedOperator",
    "DiagonalOperator",
    "MatrixOperator",
    "BiInfiniteBandedOperator",
    "n_to_z",
    "z_to_n",
    "ResolventControl",
    "MissingResolventControl",
    "IdentityControl",
    "LinearControl",
    "FunctionControl",
]
