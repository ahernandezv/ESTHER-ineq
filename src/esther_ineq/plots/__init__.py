"""Publication-grade epidemiological & health inequality visualization suite."""

from esther_ineq.plots.curves import plot_curve
from esther_ineq.plots.equiplot import classify_inequality_pattern, equiplot
from esther_ineq.plots.funnel import funnel_plot
from esther_ineq.plots.gradients import plot_decomposition, plot_sii_gradient
from esther_ineq.plots.palettes import PALETTES, apply_editorial_style, get_palette

__all__ = [
    "PALETTES",
    "get_palette",
    "apply_editorial_style",
    "equiplot",
    "classify_inequality_pattern",
    "plot_curve",
    "plot_sii_gradient",
    "plot_decomposition",
    "funnel_plot",
]
