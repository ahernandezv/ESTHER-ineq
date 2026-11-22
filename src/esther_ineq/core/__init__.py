"""Core containers, rank engines, influence functions, GLM, and survey variance kernels."""

from esther_ineq.core.containers import GroupedHealthData, SurveyHealthData
from esther_ineq.core.formula import DesignMatrixResult, build_design_matrix
from esther_ineq.core.glm import SurveyGLMResult, fit_survey_glm
from esther_ineq.core.influence import (
    compute_rif,
    influence_atkinson,
    influence_concentration_index,
    influence_curve_ordinates,
    influence_generalized_entropy,
)
from esther_ineq.core.ranks import FractionalRankResult, compute_fractional_ranks
from esther_ineq.core.results import CurveResult, DecompositionResult, InequalityResult
from esther_ineq.core.variance import (
    VarianceSummary,
    convenient_regression_se,
    grouped_monte_carlo_ci,
    rao_wu_survey_bootstrap,
    replicate_weights_variance,
    ultimate_cluster_variance,
)

__all__ = [
    "SurveyHealthData",
    "GroupedHealthData",
    "InequalityResult",
    "DecompositionResult",
    "CurveResult",
    "DesignMatrixResult",
    "build_design_matrix",
    "SurveyGLMResult",
    "fit_survey_glm",
    "FractionalRankResult",
    "compute_fractional_ranks",
    "influence_concentration_index",
    "influence_generalized_entropy",
    "influence_atkinson",
    "influence_curve_ordinates",
    "compute_rif",
    "VarianceSummary",
    "ultimate_cluster_variance",
    "convenient_regression_se",
    "replicate_weights_variance",
    "rao_wu_survey_bootstrap",
    "grouped_monte_carlo_ci",
]
