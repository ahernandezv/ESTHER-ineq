"""Epidemiological funnel plots with sentence-case labels and dynamic variable axes."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from esther_ineq._dataframe import ensure_pandas_df, to_clean_float_array
from esther_ineq.core.results import InequalityResult
from esther_ineq.plots.palettes import apply_editorial_style, get_palette
from esther_ineq.report.i18n import tr


def funnel_plot(
    data: Any,
    estimate: str = "estimate",
    denominator: str = "population",
    se: str | None = "se",
    label: str | None = "domain",
    target: float | None = None,
    data_type: str = "rate",
    overdispersion: bool = False,
    palette: str = "who",
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    lang: str = "en",
    backend: str = "matplotlib",
    figsize: tuple[float, float] = (7.8, 5.2),
    ax: Any | None = None,
) -> Any:
    """Create an epidemiological funnel plot using dynamic variable names on axes."""
    if isinstance(data, InequalityResult):
        df = data.table.copy()
        if denominator not in df.columns and "expected" in df.columns:
            denominator = "expected"
            if data_type == "rate":
                data_type = "ratio"
        est_label = str(data.metadata.get("outcome") or estimate)
    else:
        df_in, _ = ensure_pandas_df(data)
        df = df_in.copy()
        est_label = estimate

    y = to_clean_float_array(df[estimate], name=estimate)
    n_den = to_clean_float_array(df[denominator], name=denominator)
    if np.any(n_den <= 0):
        raise ValueError("Funnel plot precision `denominator` must be strictly positive.")

    theta_0 = (
        float(target)
        if target is not None
        else float(np.sum(y * n_den) / np.sum(n_den))
    )

    if se is not None and se in df.columns:
        se_obs = to_clean_float_array(df[se], name=se)
        s_0 = float(np.median(se_obs * np.sqrt(n_den)))
    else:
        dtype = data_type.lower().strip()
        if dtype == "proportion":
            p0 = np.clip(theta_0, 1e-6, 1.0 - 1e-6)
            s_0 = float(np.sqrt(p0 * (1.0 - p0)))
        elif dtype == "ratio":
            s_0 = 1.0
        else:
            s_0 = float(np.sqrt(max(theta_0, 1e-6)))
        se_obs = s_0 / np.sqrt(n_den)

    tau2 = 0.0
    if overdispersion and len(y) >= 5:
        z_raw = (y - theta_0) / np.maximum(se_obs, 1e-12)
        q10, q90 = np.quantile(z_raw, [0.10, 0.90])
        z_win = np.clip(z_raw, q10, q90)
        phi_hat = float(np.sum(z_win**2) / len(y))
        if phi_hat > 1.0 + 2.0 * np.sqrt(2.0 / len(y)):
            w_prec = 1.0 / np.maximum(se_obs**2, 1e-18)
            denom_tau = float(np.sum(w_prec) - np.sum(w_prec**2) / np.sum(w_prec))
            if denom_tau > 0:
                tau2 = max(0.0, (len(y) * phi_hat - (len(y) - 1.0)) / denom_tau)

    n_grid = np.linspace(float(np.min(n_den)) * 0.92, float(np.max(n_den)) * 1.05, 250)
    se_grid = np.sqrt((s_0**2) / n_grid + tau2)

    low_95, high_95 = theta_0 - 1.96 * se_grid, theta_0 + 1.96 * se_grid
    low_998, high_998 = theta_0 - 3.09 * se_grid, theta_0 + 3.09 * se_grid
    if data_type.lower().strip() in {"rate", "proportion", "ratio"} and theta_0 >= 0:
        low_95 = np.maximum(low_95, 0.0)
        low_998 = np.maximum(low_998, 0.0)

    se_at_obs = np.sqrt((s_0**2) / n_den + tau2)
    is_out_998 = np.abs(y - theta_0) > 3.09 * se_at_obs
    colors = get_palette(palette, n=3)

    x_lbl = xlabel if xlabel is not None else denominator
    y_lbl = ylabel if ylabel is not None else est_label
    plot_title = title if title is not None else tr("funnel_title", lang, estimate=est_label, denominator=denominator)

    if backend.lower().strip() == "plotly":
        import plotly.graph_objects as go

        fig_p = go.Figure()
        fig_p.add_trace(go.Scatter(x=n_grid, y=high_998, mode="lines", line={"dash": "dot", "color": "#64748B"}, name=tr("limit_998", lang)))
        fig_p.add_trace(go.Scatter(x=n_grid, y=low_998, mode="lines", line={"dash": "dot", "color": "#64748B"}, showlegend=False))
        fig_p.add_trace(go.Scatter(x=n_grid, y=high_95, mode="lines", line={"dash": "dash", "color": "#334155"}, name=tr("limit_95", lang)))
        fig_p.add_trace(go.Scatter(x=n_grid, y=low_95, mode="lines", line={"dash": "dash", "color": "#334155"}, showlegend=False))
        fig_p.add_hline(y=theta_0, line_color="#0F172A")
        lbl_text = df[label].astype(str) if (label and label in df.columns) else None
        fig_p.add_trace(
            go.Scatter(
                x=n_den,
                y=y,
                mode="markers",
                text=lbl_text,
                marker={"size": 9, "color": np.where(is_out_998, colors[1], colors[0])},
                name=est_label,
            )
        )
        fig_p.update_layout(
            title=plot_title, xaxis_title=x_lbl, yaxis_title=y_lbl, template="plotly_white"
        )
        return fig_p

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, dpi=130)
    else:
        fig = ax.figure

    ax.axhline(
        theta_0,
        color="#0F172A",
        linewidth=1.4,
        label=tr("benchmark", lang, val=f"{theta_0:.2f}"),
        zorder=2,
    )
    ax.plot(n_grid, high_95, linestyle="--", color="#334155", linewidth=1.2, label=tr("limit_95", lang), zorder=2)
    ax.plot(n_grid, low_95, linestyle="--", color="#334155", linewidth=1.2, zorder=2)
    ax.plot(n_grid, high_998, linestyle=":", color="#64748B", linewidth=1.3, label=tr("limit_998", lang), zorder=2)
    ax.plot(n_grid, low_998, linestyle=":", color="#64748B", linewidth=1.3, zorder=2)

    ax.scatter(
        n_den[~is_out_998],
        y[~is_out_998],
        s=55,
        color=colors[0],
        alpha=0.82,
        edgecolors="#FFFFFF",
        linewidths=0.8,
        zorder=3,
        label=tr("within_limits", lang),
    )
    if np.any(is_out_998):
        ax.scatter(
            n_den[is_out_998],
            y[is_out_998],
            s=72,
            color="#DC2626",
            edgecolors="#FFFFFF",
            linewidths=0.9,
            zorder=4,
            label=tr("outside_limits", lang),
        )
        if label and label in df.columns:
            lbl_arr = df[label].astype(str).to_numpy()
            for x_o, y_o, txt in zip(n_den[is_out_998], y[is_out_998], lbl_arr[is_out_998]):
                ax.annotate(txt, (x_o, y_o), xytext=(5, 4), textcoords="offset points", fontsize=8, color="#991B1B")

    ax.set_xlabel(x_lbl, fontsize=9.5)
    ax.set_ylabel(y_lbl, fontsize=9.5)
    if plot_title:
        ax.set_title(plot_title, fontsize=11, fontweight="bold", pad=10)
    apply_editorial_style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="best")
    fig.tight_layout()
    return fig, ax
