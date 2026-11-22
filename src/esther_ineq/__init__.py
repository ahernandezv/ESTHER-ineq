"""`ESTHER-ineq`: Epidemiological Statistics Toolkit for Health Inequality Estimation and Reporting in Python.

License: GNU General Public License v3.0 or later (GPL-3.0-or-later).
"""

from __future__ import annotations

__version__ = "0.1.0"

from esther_ineq import core, datasets, decompose, measures, plots, report, standardize
from esther_ineq.core.containers import GroupedHealthData, SurveyHealthData
from esther_ineq.core.ranks import compute_fractional_ranks, xtile
from esther_ineq.core.results import CurveResult, DecompositionResult, InequalityResult
from esther_ineq.decompose.rif_oaxaca import decompose_oaxaca_rif, decompose_rif
from esther_ineq.decompose.wagstaff import decompose_wagstaff
from esther_ineq.measures.classical import classical_inequality, decompose_subgroup_ge
from esther_ineq.measures.concentration import (
    concentration_curve,
    concentration_index,
    survey_mean,
)
from esther_ineq.measures.sii_rii import sii_rii
from esther_ineq.measures.who_heat import who_summary
from esther_ineq.plots.curves import plot_curve
from esther_ineq.plots.equiplot import classify_inequality_pattern, equiplot
from esther_ineq.plots.funnel import funnel_plot
from esther_ineq.plots.gradients import plot_decomposition, plot_sii_gradient
from esther_ineq.standardize.epi_rates import (
    direct_standardize,
    get_standard_population,
    indirect_standardize,
)
from esther_ineq.standardize.need_hi import horizontal_inequity, standardize_health_need

__all__ = [
    "__version__",
    # Subpackages
    "core",
    "measures",
    "standardize",
    "decompose",
    "plots",
    "report",
    "datasets",
    # Containers & Results
    "SurveyHealthData",
    "GroupedHealthData",
    "InequalityResult",
    "DecompositionResult",
    "CurveResult",
    # High-level Functional API
    "compute_fractional_ranks",
    "xtile",
    "survey_mean",
    "concentration_index",
    "concentration_curve",
    "classical_inequality",
    "decompose_subgroup_ge",
    "who_summary",
    "sii_rii",
    "direct_standardize",
    "indirect_standardize",
    "get_standard_population",
    "standardize_health_need",
    "horizontal_inequity",
    "decompose_wagstaff",
    "decompose_rif",
    "decompose_oaxaca_rif",
    # Plotting API
    "equiplot",
    "classify_inequality_pattern",
    "plot_curve",
    "plot_sii_gradient",
    "plot_decomposition",
    "funnel_plot",
]
