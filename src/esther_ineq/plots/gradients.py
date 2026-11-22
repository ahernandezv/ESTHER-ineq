"""SII/RII socioeconomic gradient plots & decomposition plots with sentence-case labels."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import special

from esther_ineq._dataframe import to_clean_float_array
from esther_ineq.core.containers import GroupedHealthData, SurveyHealthData
from esther_ineq.core.glm import fit_survey_glm
from esther_ineq.core.ranks import compute_fractional_ranks
from esther_ineq.core.results import DecompositionResult
from esther_ineq.measures.concentration import _coerce_survey_container
from esther_ineq.plots.palettes import apply_editorial_style, get_palette
from esther_ineq.report.i18n import tr


def plot_sii_gradient(
    data: Any,
    outcome: str | None = None,
    subgroup: str | None = None,
    method: str = "auto",
    scale: float = 1.0,
    rank_order: str = "asc",
    palette: str = "who",
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    lang: str = "en",
    figsize: tuple[float, float] = (7.2, 5.0),
    ax: Any | None = None,
    weights: str | None = None,
) -> Any:
    """Plot subgroup estimates against fractional rank of `subgroup` with fitted gradient."""
    if isinstance(data, GroupedHealthData):
        df = data.df
        sg_var = subgroup or data.subgroup
        out_var = outcome or (data.estimate if not data.estimate.startswith("__") else "estimate")
        if "indicator" in df.columns and df["indicator"].nunique() == 1 and outcome is None:
            out_var = str(df["indicator"].iloc[0])
        sg_labels = df[data.subgroup].astype(str).tolist()
        y_j = to_clean_float_array(df[data.estimate], name=data.estimate)
        pop_j = (
            to_clean_float_array(df[data.population], name=data.population)
            if data.population is not None
            else np.ones(len(df), dtype=np.float64)
        )
        se_j = (
            to_clean_float_array(df[data.se], name=data.se)
            if data.se is not None
            else np.zeros(len(df), dtype=np.float64)
        )
        eff_scale = data.scale
    else:
        if outcome is None or subgroup is None:
            raise ValueError("`outcome` and `subgroup` required for microdata `plot_sii_gradient`.")
        out_var = outcome
        sg_var = subgroup
        svy = data if isinstance(data, SurveyHealthData) else _coerce_survey_container(data, weights=weights)
        mask = svy.df[[outcome, subgroup]].notna().all(axis=1).to_numpy()
        df_m = svy.df.loc[mask].copy()
        w_m = svy.get_weights_array(mask=mask)
        y_m = df_m[outcome].astype(float).to_numpy() * scale
        sg_series = df_m[subgroup]
        sg_vals = (
            [c for c in sg_series.cat.categories if (sg_series == c).any()]
            if isinstance(sg_series.dtype, pd.CategoricalDtype)
            else sorted(
                sg_series.unique().tolist(),
                key=lambda v: (float(v) if isinstance(v, (int, float, np.number)) else str(v)),
            )
        )
        sg_labels = [str(s) for s in sg_vals]
        y_j = np.zeros(len(sg_vals))
        pop_j = np.zeros(len(sg_vals))
        se_j = np.zeros(len(sg_vals))
        for j, s in enumerate(sg_vals):
            mask_j = (sg_series == s).to_numpy()
            pop_j[j] = float(np.sum(w_m[mask_j]))
            y_j[j] = float(np.average(y_m[mask_j], weights=w_m[mask_j]))
            n_j = max(int(np.sum(mask_j)), 1)
            se_j[j] = float(np.sqrt(np.average((y_m[mask_j] - y_j[j]) ** 2, weights=w_m[mask_j]) / n_j))
        eff_scale = scale

    p_j = pop_j / np.sum(pop_j)
    r_j = compute_fractional_ranks(
        np.arange(len(y_j), dtype=np.float64), weights=p_j, rank_order=rank_order
    ).ridit

    m_norm = method.lower().strip()
    is_prop = bool(np.all((y_j / eff_scale > 0.0) & (y_j / eff_scale < 1.0)))
    if m_norm == "auto":
        m_norm = "logit_marginal" if is_prop else "linear"

    r_grid = np.linspace(0.0, 1.0, 200)
    X_j = np.column_stack([np.ones(len(r_j)), r_j])
    X_grid = np.column_stack([np.ones(len(r_grid)), r_grid])
    if m_norm == "logit_marginal":
        prop_j = np.clip(y_j / eff_scale, 1e-6, 1.0 - 1e-6)
        fit_g = fit_survey_glm(
            special.logit(prop_j), X_j, weights=p_j * prop_j * (1.0 - prop_j), family="gaussian", link="identity"
        )
        y_curve = special.expit(X_grid @ fit_g.params) * eff_scale
    else:
        fit_g = fit_survey_glm(y_j, X_j, weights=p_j, family="gaussian", link="identity")
        y_curve = X_grid @ fit_g.params

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, dpi=130)
    else:
        fig = ax.figure

    cols = get_palette(palette, n=2)
    bubble_sizes = 120.0 + 750.0 * p_j

    ax.plot(r_grid, y_curve, color=cols[1], linewidth=2.3, label=tr("fitted_gradient", lang), zorder=2)
    ax.scatter(
        r_j,
        y_j,
        s=bubble_sizes,
        color=cols[0],
        alpha=0.82,
        edgecolors="#FFFFFF",
        linewidths=1.2,
        zorder=3,
        label=tr("observed_mean", lang),
    )
    if np.any(se_j > 0):
        ax.errorbar(r_j, y_j, yerr=1.96 * se_j, fmt="none", ecolor="#334155", elinewidth=1.2, capsize=3, zorder=4)

    for rx, ry, lbl in zip(r_j, y_j, sg_labels):
        ax.annotate(lbl, (rx, ry), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5, color="#0F172A")

    ax.set_xlim(-0.04, 1.04)
    x_lbl = xlabel if xlabel is not None else tr("fractional_rank_of", lang, subgroup=sg_var)
    y_lbl = ylabel if ylabel is not None else out_var
    plot_title = title if title is not None else tr("gradient_title", lang, outcome=out_var, subgroup=sg_var)

    ax.set_xlabel(x_lbl, fontsize=9.5)
    ax.set_ylabel(y_lbl, fontsize=9.5)
    if plot_title:
        ax.set_title(plot_title, fontsize=11, fontweight="bold", pad=10)
    apply_editorial_style(ax)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig, ax


def plot_decomposition(
    decomp: DecompositionResult,
    metric: str = "contribution",
    palette: str = "who",
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    lang: str = "en",
    backend: str = "matplotlib",
    figsize: tuple[float, float] | None = None,
    ax: Any | None = None,
) -> Any:
    """Plot explanatory variable contributions from a `DecompositionResult`."""
    df = decomp.contributions.copy()
    val_col = metric if metric in df.columns else "contribution"
    factors = df["factor"].astype(str).tolist()
    vals = df[val_col].to_numpy(dtype=np.float64)

    colors_pos_neg = get_palette(palette, n=2)
    bar_colors = [colors_pos_neg[0] if v >= 0 else colors_pos_neg[1] for v in vals]

    out_var = str(decomp.metadata.get("outcome") or "outcome")
    rank_var = str(decomp.metadata.get("rank") or decomp.metadata.get("dimension") or "rank")
    plot_title = title if title is not None else tr("decomp_title", lang, outcome=out_var, rank=rank_var)
    x_lbl = xlabel if xlabel is not None else tr(val_col, lang)

    if backend.lower().strip() == "plotly":
        import plotly.graph_objects as go

        fig_p = go.Figure(
            go.Bar(
                x=vals,
                y=factors,
                orientation="h",
                marker_color=bar_colors,
            )
        )
        fig_p.update_layout(
            title=plot_title, xaxis_title=x_lbl, yaxis_title=ylabel or "", template="plotly_white"
        )
        return fig_p

    if ax is None:
        height = max(3.2, 0.55 * len(factors) + 1.5)
        fig, ax = plt.subplots(figsize=figsize or (8.0, height), dpi=130)
    else:
        fig = ax.figure

    y_pos = np.arange(len(factors))[::-1]
    ax.barh(y_pos, vals, color=bar_colors, height=0.62, alpha=0.88, edgecolor="none", zorder=2)
    ax.axvline(0.0, color="#0F172A", linewidth=1.1, zorder=3)

    if val_col == "contribution" and "ci_low" in df.columns and "ci_high" in df.columns:
        ci_l = df["ci_low"].to_numpy(dtype=np.float64)
        ci_h = df["ci_high"].to_numpy(dtype=np.float64)
        valid_ci = np.isfinite(ci_l) & np.isfinite(ci_h)
        if np.any(valid_ci):
            xerr = np.vstack([vals[valid_ci] - ci_l[valid_ci], ci_h[valid_ci] - vals[valid_ci]])
            ax.errorbar(
                vals[valid_ci],
                y_pos[valid_ci],
                xerr=np.maximum(xerr, 0.0),
                fmt="none",
                ecolor="#1E293B",
                elinewidth=1.2,
                capsize=3,
                zorder=4,
            )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(factors, fontsize=9.5)
    ax.set_xlabel(x_lbl, fontsize=9.5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5)
    if plot_title:
        ax.set_title(plot_title, fontsize=11, fontweight="bold", pad=10)
    apply_editorial_style(ax)
    fig.tight_layout()
    return fig, ax
