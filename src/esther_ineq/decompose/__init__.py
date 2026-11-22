"""Health inequality regression-based and counterfactual decomposition modules."""

from esther_ineq.decompose.rif_oaxaca import decompose_oaxaca_rif, decompose_rif
from esther_ineq.decompose.wagstaff import decompose_wagstaff

__all__ = [
    "decompose_wagstaff",
    "decompose_rif",
    "decompose_oaxaca_rif",
]
