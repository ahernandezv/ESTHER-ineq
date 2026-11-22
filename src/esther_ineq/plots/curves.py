"""Concentration & Lorenz curve plotting (`matplotlib` & `plotly`) with dynamic variable axes."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt

from esther_ineq.core.results import CurveResult
from esther_ineq.measures.concentration import concentration_curve
from esther_ineq.plots.palettes import apply_editorial_style, get_palette
from esther_ineq.report.i18n import tr


def plot_curve(
    curve_or_data: CurveResult | Any,
    outcome: str | None = None,
    rank: str | None = None,
    show_ci: bool = True,
    shade_area: bool = True,
    palette: str = "who",
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    lang: str = "en",
    backend: str = "matplotlib",
    figsize: tuple[float, float] = (6.4, 6.0),
    ax: Any | None = None,
    **curve_kwargs: Any,
) -> Any:
    """Plot a Concentration or Lorenz curve with sentence-case labels and variable names."""
    if isinstance(curve_or_data, CurveResult):
        cres = curve_or_data
    else:
        if outcome is None:
            raise ValueError("Provide `outcome` when passing raw data to `plot_curve`.")
        cres = concentration_curve(curve_or_data, outcome=outcome, rank=rank, **curve_kwargs)

    df = cres.ordinates
    has_domain = "domain" in df.columns
    domains = df["domain"].unique().tolist() if has_domain else ["Overall"]
    colors = get_palette(palette, n=len(domains))

    out_var = str(cres.metadata.get("outcome") or outcome or "outcome")
    rank_var = str(cres.metadata.get("rank") or rank or out_var)

    x_lbl = xlabel if xlabel is not None else tr("cum_pop_ranked_by", lang, rank=rank_var)
    if ylabel is not None:
        y_lbl = ylabel
    elif cres.curve_type == "relative":
        y_lbl = tr("cum_share_of", lang, outcome=out_var)
    elif cres.curve_type == "generalized":
        y_lbl = tr("gen_ordinate_of", lang, outcome=out_var)
    else:
        y_lbl = tr("abs_gap_of", lang, outcome=out_var)

    if title is not None:
        plot_title = title
    elif cres.curve_kind == "concentration":
        plot_title = tr("conc_curve_title", lang, outcome=out_var, rank=rank_var)
    else:
        plot_title = tr("lorenz_curve_title", lang, outcome=out_var)

    if backend.lower().strip() == "plotly":
        try:
            import plotly.graph_objects as go
        except ImportError as exc:
            raise ImportError(
                "Plotly backend requires `plotly`. Install via `pip install \"esther-ineq[interactive]\"`."
            ) from exc

        fig_p = go.Figure()
        first_sub = df[df["domain"] == domains[0]] if has_domain else df
        fig_p.add_trace(
            go.Scatter(
                x=first_sub["p"],
                y=first_sub["equality_line"],
                mode="lines",
                line={"color": "#64748B", "dash": "dash", "width": 1.5},
                name=tr("line_of_equality", lang),
            )
        )
        for idx, dom in enumerate(domains):
            sub = df[df["domain"] == dom] if has_domain else df
            col = colors[idx]
            fig_p.add_trace(
                go.Scatter(
                    x=sub["p"],
                    y=sub["ordinate"],
                    mode="lines",
                    line={"color": col, "width": 2.5},
                    name=str(dom) if has_domain else out_var,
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

    first_sub = df[df["domain"] == domains[0]] if has_domain else df
    ax.plot(
        first_sub["p"],
        first_sub["equality_line"],
        linestyle="--",
        color="#475569",
        linewidth=1.4,
        label=tr("line_of_equality", lang),
        zorder=2,
    )

    for idx, dom in enumerate(domains):
        sub = df[df["domain"] == dom] if has_domain else df
        col = colors[idx]
        lbl = str(dom) if has_domain else out_var
        ax.plot(sub["p"], sub["ordinate"], color=col, linewidth=2.3, label=lbl, zorder=3)
        if show_ci:
            ax.fill_between(
                sub["p"], sub["ci_low"], sub["ci_high"], color=col, alpha=0.18, zorder=1
            )
        if shade_area and len(domains) == 1:
            ax.fill_between(
                sub["p"], sub["ordinate"], sub["equality_line"], color=col, alpha=0.07, zorder=0
            )

    if cres.curve_type == "relative":
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel(x_lbl, fontsize=9.5, fontweight="medium")
    ax.set_ylabel(y_lbl, fontsize=9.5, fontweight="medium")
    if plot_title:
        ax.set_title(plot_title, fontsize=11, fontweight="bold", pad=10)
    apply_editorial_style(ax)
    ax.legend(
        title=str(cres.metadata.get("by")) if has_domain and cres.metadata.get("by") else None,
        frameon=False,
        fontsize=9,
        title_fontsize=9,
    )
    fig.tight_layout()
    return fig, ax
