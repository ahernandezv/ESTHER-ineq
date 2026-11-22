"""ICEH Pelotas Equiplot generator (`equiplot`) with clean sentence-case typography."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from esther_ineq._dataframe import ensure_pandas_df, to_clean_float_array
from esther_ineq.core.containers import GroupedHealthData, SurveyHealthData
from esther_ineq.measures.concentration import _coerce_survey_container
from esther_ineq.plots.palettes import apply_editorial_style, get_palette
from esther_ineq.report.i18n import tr


def classify_inequality_pattern(values: np.ndarray, favorable: bool = True, lang: str = "en") -> str:
    """Classify an ordered quintile/group profile into Top, Bottom, or Linear inequality."""
    if len(values) < 3:
        return tr("linear_inequality", lang)
    span = float(abs(values[-1] - values[0]))
    if span < 1e-8:
        return tr("near_equality", lang)

    gap_bottom = float(abs(values[1] - values[0]))
    gap_top = float(abs(values[-1] - values[-2]))

    if gap_top >= 0.42 * span and gap_top >= 1.6 * max(gap_bottom, 1e-9):
        return tr("top_inequality", lang)
    if gap_bottom >= 0.42 * span and gap_bottom >= 1.6 * max(gap_top, 1e-9):
        return tr("bottom_inequality", lang)
    return tr("linear_inequality", lang)


def equiplot(
    data: Any,
    outcome: str | None = None,
    subgroup: str | None = None,
    by: str | None = None,
    columns: list[str] | None = None,
    scale: float = 1.0,
    favorable: bool = True,
    diagnose_pattern: bool = False,
    sort_by: str | None = None,
    ascending: bool = True,
    palette: str = "pelotas",
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    lang: str = "en",
    backend: str = "matplotlib",
    figsize: tuple[float, float] | None = None,
    ax: Any | None = None,
    weights: str | None = None,
) -> Any:
    """Create a publication-grade horizontal Equiplot (`matplotlib` or `plotly`).

    Supports three input formats seamlessly:
    1. Complex survey microdata (`SurveyHealthData` or `DataFrame` with `outcome` and `subgroup`),
    2. Pre-aggregated long tables (`GroupedHealthData`), and
    3. Wide subgroup tables matching Stata's `equiplot q1 q2 q3 q4 q5, over(by)` (`columns=[...]`).
    """
    summary_df, sub_levels, out_var, sub_var, by_var = _prepare_equiplot_table(
        data=data,
        outcome=outcome,
        subgroup=subgroup,
        by=by,
        columns=columns,
        scale=scale,
        weights=weights,
    )

    rows_labels = summary_df["__row__"].unique().tolist()
    if sort_by is not None and len(rows_labels) > 1:
        sb = sort_by.lower().strip()

        def _row_sort_key(r_name: str) -> float:
            vals = summary_df.loc[summary_df["__row__"] == r_name, "__val__"].to_numpy(dtype=np.float64)
            if len(vals) == 0:
                return 0.0
            if sb == "gap":
                return float(np.max(vals) - np.min(vals))
            if sb == "min":
                return float(np.min(vals))
            if sb == "max":
                return float(np.max(vals))
            if sb == "mean":
                return float(np.mean(vals))
            if sb == "first":
                return float(vals[0])
            if sb == "last":
                return float(vals[-1])
            raise ValueError(
                "`sort_by` must be one of `'gap'`, `'min'`, `'max'`, `'mean'`, `'first'`, `'last'`, or `None`."
            )

        rows_labels = sorted(rows_labels, key=_row_sort_key, reverse=not ascending)
    colors = get_palette(palette, n=len(sub_levels))
    plot_title = (
        title
        if title is not None
        else tr("equiplot_title", lang, outcome=out_var, subgroup=sub_var)
    )
    x_title = xlabel if xlabel is not None else out_var
    y_title = ylabel if ylabel is not None else (by_var or "")

    if backend.lower().strip() == "plotly":
        try:
            import plotly.graph_objects as go
        except ImportError as exc:
            raise ImportError(
                "Plotly backend requires `plotly`. Install via `pip install \"esther-ineq[interactive]\"`."
            ) from exc

        fig_p = go.Figure()
        for r_lbl in rows_labels:
            r_sub = summary_df[summary_df["__row__"] == r_lbl]
            fig_p.add_trace(
                go.Scatter(
                    x=[float(r_sub["__val__"].min()), float(r_sub["__val__"].max())],
                    y=[r_lbl, r_lbl],
                    mode="lines",
                    line={"color": "#CBD5E1", "width": 3.5},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        for c_idx, sg in enumerate(sub_levels):
            sg_df = summary_df[summary_df["__sub__"] == sg]
            fig_p.add_trace(
                go.Scatter(
                    x=sg_df["__val__"],
                    y=sg_df["__row__"],
                    mode="markers",
                    name=str(sg),
                    marker={"size": 12, "color": colors[c_idx], "line": {"width": 1, "color": "#FFFFFF"}},
                )
            )
        fig_p.update_layout(
            title=plot_title,
            xaxis_title=x_title,
            yaxis_title=y_title,
            template="plotly_white",
            legend_title_text=sub_var,
        )
        return fig_p

    if ax is None:
        height = max(2.8, 0.72 * len(rows_labels) + 1.6)
        fig, ax = plt.subplots(figsize=figsize or (8.2, height), dpi=130)
    else:
        fig = ax.figure

    y_positions = np.arange(len(rows_labels))[::-1]
    row_to_y = dict(zip(rows_labels, y_positions))

    for r_lbl in rows_labels:
        r_sub = summary_df[summary_df["__row__"] == r_lbl]
        vals = r_sub["__val__"].to_numpy(dtype=np.float64)
        y_pos = row_to_y[r_lbl]
        ax.plot(
            [float(np.min(vals)), float(np.max(vals))],
            [y_pos, y_pos],
            color="#94A3B8",
            linewidth=2.8,
            zorder=1,
            solid_capstyle="round",
        )
        if diagnose_pattern:
            diag_txt = classify_inequality_pattern(vals, favorable=favorable, lang=lang)
            ax.annotate(
                diag_txt,
                xy=(float(np.max(vals)), y_pos),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
                color="#475569",
                style="italic",
            )

    for c_idx, sg in enumerate(sub_levels):
        sg_df = summary_df[summary_df["__sub__"] == sg]
        ys = [row_to_y[r] for r in sg_df["__row__"]]
        ax.scatter(
            sg_df["__val__"],
            ys,
            s=95,
            color=colors[c_idx],
            edgecolors="#FFFFFF",
            linewidths=1.1,
            label=str(sg),
            zorder=3,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(rows_labels, fontweight="medium")
    ax.set_xlabel(x_title, fontsize=10, fontweight="medium", color="#0F172A")
    if y_title:
        ax.set_ylabel(y_title, fontsize=10, fontweight="medium", color="#0F172A")
    if plot_title:
        ax.set_title(plot_title, fontsize=11, fontweight="bold", color="#0F172A", pad=44)
    apply_editorial_style(ax)
    ax.legend(
        title=sub_var,
        bbox_to_anchor=(0.5, 1.01),
        loc="lower center",
        ncol=min(len(sub_levels), 6),
        frameon=False,
        fontsize=9,
        title_fontsize=9,
    )
    if diagnose_pattern:
        x_min, x_max = ax.get_xlim()
        ax.set_xlim(x_min, x_max + 0.32 * max(x_max - x_min, 1.0))

    if len(rows_labels) > 1:
        ax.set_ylim(-0.45, len(rows_labels) - 0.55)
    fig.tight_layout()
    return fig, ax


def _prepare_equiplot_table(
    data: Any,
    outcome: str | None,
    subgroup: str | None,
    by: str | None,
    columns: list[str] | None,
    scale: float,
    weights: str | None,
) -> tuple[pd.DataFrame, list[Any], str, str, str | None]:
    if columns is not None:
        if len(columns) < 2:
            raise ValueError("`columns` for wide-format `equiplot` must include at least 2 subgroup columns.")
        df_w_raw, _ = ensure_pandas_df(data)
        df_w = df_w_raw.copy()
        for col in columns:
            if col not in df_w.columns:
                raise KeyError(f"Wide column `{col}` not found in data columns: {list(df_w.columns)}.")
        if by is not None and by not in df_w.columns:
            raise KeyError(f"`by={by!r}` not found in data columns.")
        out_label = outcome or "estimate"
        sub_label = subgroup or "subgroup"
        rows_wide: list[dict[str, Any]] = []
        for idx, row in df_w.iterrows():
            r_name = str(row[by]) if by is not None else str(idx)
            for col in columns:
                val = float(row[col]) * scale if pd.notna(row[col]) else float("nan")
                if np.isfinite(val):
                    rows_wide.append({"__row__": r_name, "__sub__": col, "__val__": val})
        return pd.DataFrame(rows_wide), list(columns), out_label, sub_label, by

    if isinstance(data, GroupedHealthData):
        df = data.df.copy()
        sg_col = subgroup or data.subgroup
        est_col = outcome or data.estimate
        out_label = est_col if not est_col.startswith("__") else "estimate"
        vals = to_clean_float_array(df[est_col], name=est_col)
        if scale != 1.0 and scale != data.scale:
            vals = vals * (scale / data.scale)
        df["__val__"] = vals
        df["__sub__"] = df[sg_col]
        has_by = bool(by and by in df.columns)
        df["__row__"] = df[by].astype(str) if has_by else out_label
        sub_levels = df["__sub__"].drop_duplicates().tolist()
        return df[["__row__", "__sub__", "__val__"]], sub_levels, out_label, sg_col, (by if has_by else None)

    if outcome is None or subgroup is None:
        raise ValueError("`outcome` and `subgroup` are required for microdata `equiplot`.")

    svy = (
        data
        if isinstance(data, SurveyHealthData)
        else _coerce_survey_container(data, weights=weights)
    )
    df = svy.df
    req = [outcome, subgroup] + ([by] if by else [])
    mask = df[req].notna().all(axis=1).to_numpy()
    sub_df = df.loc[mask].copy()
    sub_df["__w__"] = svy.get_weights_array(mask=mask)
    sub_df["__y__"] = pd.to_numeric(sub_df[outcome], errors="coerce") * scale

    if isinstance(sub_df[subgroup].dtype, pd.CategoricalDtype):
        sub_levels = [c for c in sub_df[subgroup].cat.categories if (sub_df[subgroup] == c).any()]
    else:
        sub_levels = sorted(
            sub_df[subgroup].unique().tolist(),
            key=lambda x: (float(x) if isinstance(x, (int, float, np.number)) else str(x)),
        )

    rows_out: list[dict[str, Any]] = []
    if by is None:
        for sg in sub_levels:
            m = sub_df[subgroup] == sg
            if m.any():
                val = float(np.average(sub_df.loc[m, "__y__"], weights=sub_df.loc[m, "__w__"]))
                rows_out.append({"__row__": outcome, "__sub__": sg, "__val__": val})
    else:
        by_levels = sub_df[by].drop_duplicates().tolist()
        for b_val in by_levels:
            for sg in sub_levels:
                m = (sub_df[by] == b_val) & (sub_df[subgroup] == sg)
                if m.any():
                    val = float(np.average(sub_df.loc[m, "__y__"], weights=sub_df.loc[m, "__w__"]))
                    rows_out.append({"__row__": str(b_val), "__sub__": sg, "__val__": val})

    return pd.DataFrame(rows_out), sub_levels, outcome, subgroup, by
