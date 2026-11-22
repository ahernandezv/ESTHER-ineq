"""Self-documenting result containers with STROBE-Equity & multilingual export support."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from esther_ineq._dataframe import convert_output_df
from esther_ineq.report.exporters import (
    dataframe_to_excel,
    dataframe_to_html,
    dataframe_to_latex,
    dataframe_to_markdown,
    dataframe_to_word,
)
from esther_ineq.report.i18n import tr
from esther_ineq.report.strobe_equity import generate_strobe_equity_note


def interpret_gradient_sign(
    estimate: float,
    ci_low: float,
    ci_high: float,
    null_value: float = 0.0,
    rank_order: str = "asc",
    lang: str = "en",
) -> str:
    """Return an epidemiological interpretation of a signed or ratio inequality index."""
    if not np.isfinite(estimate):
        return "—"
    if np.isfinite(ci_low) and np.isfinite(ci_high):
        if ci_low <= null_value <= ci_high:
            return tr("near_equality", lang)
    elif abs(estimate - null_value) < 1e-8:
        return tr("near_equality", lang)

    above_null = estimate > null_value
    # Under rank_order == "asc" (0=disadvantaged -> 1=advantaged), positive CI/SII or RII > 1
    # means higher outcome among socioeconomically advantaged groups.
    if rank_order == "asc":
        return tr("pro_advantaged" if above_null else "pro_disadvantaged", lang)
    return tr("pro_disadvantaged" if above_null else "pro_advantaged", lang)


@dataclass
class InequalityResult:
    """Result container for one or multiple inequality / health equity summary measures."""

    table: pd.DataFrame
    title: str = "Health Inequality Summary"
    metadata: dict[str, Any] = field(default_factory=dict)
    comparison_test: dict[str, Any] | None = None
    vcov: np.ndarray | None = None

    @property
    def estimate(self) -> float:
        """Convenience scalar accessor when result has a single row."""
        return float(self.table["estimate"].iloc[0])

    @property
    def se(self) -> float:
        return float(self.table["se"].iloc[0])

    @property
    def ci(self) -> tuple[float, float]:
        return (float(self.table["ci_low"].iloc[0]), float(self.table["ci_high"].iloc[0]))

    @property
    def p_value(self) -> float:
        if "p_value" in self.table.columns:
            return float(self.table["p_value"].iloc[0])
        return float("nan")

    def to_dataframe(self, lang: str | None = None, output: str = "pandas") -> Any:
        """Return result table as a `pandas.DataFrame` or `polars.DataFrame`."""
        df = self.table.copy()
        if lang is not None:
            col_map = {
                "measure": tr("measure", lang),
                "domain": tr("domain", lang),
                "estimate": tr("estimate", lang),
                "se": tr("se", lang),
                "ci_low": tr("ci_low", lang),
                "ci_high": tr("ci_high", lang),
                "cv_pct": tr("cv_pct", lang),
                "p_value": tr("p_value", lang),
                "n_obs": tr("n_obs", lang),
                "sum_weights": tr("sum_weights", lang),
                "deff": tr("deff", lang),
                "interpretation": tr("interpretation", lang),
            }
            if "interpretation" in df.columns and "null_value" in self.metadata:
                null_map = self.metadata.get("null_value_map", {})
                rank_order = self.metadata.get("rank_order", "asc")
                new_interps = []
                for row in self.table.itertuples(index=False):
                    m_name = getattr(row, "measure", "")
                    nv = null_map.get(m_name, self.metadata.get("null_value", 0.0))
                    if nv is None:
                        new_interps.append("—")
                    else:
                        new_interps.append(
                            interpret_gradient_sign(
                                float(row.estimate),
                                float(row.ci_low),
                                float(row.ci_high),
                                null_value=float(nv),
                                rank_order=rank_order,
                                lang=lang,
                            )
                        )
                df["interpretation"] = new_interps
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        return convert_output_df(df, backend=output)

    def strobe_equity_note(self, lang: str = "en") -> str:
        """Generate a STROBE-Equity (2025) statistical transparency & methods note."""
        return generate_strobe_equity_note(self.metadata, lang=lang)

    def _build_footnote(self, lang: str = "en", include_strobe: bool = True) -> str:
        parts: list[str] = []
        if self.comparison_test is not None:
            ct = self.comparison_test
            stat_name = ct.get("stat_name", "Wald F")
            stat_val = ct.get("statistic", float("nan"))
            pval = ct.get("p_value", float("nan"))
            parts.append(
                f"{tr('omnibus_test', lang)}: {stat_name} = {stat_val:.4f} (p = {pval:.4g})."
            )
        if include_strobe:
            parts.append(self.strobe_equity_note(lang=lang))
        return "\n".join(parts)

    def summary(self, lang: str = "en", digits: int = 4) -> str:
        """Return a formatted text/Markdown summary table + STROBE-Equity methodological note."""
        df_loc = self.to_dataframe(lang=lang, output="pandas")
        return dataframe_to_markdown(
            df_loc,
            title=self.title,
            footnote=self._build_footnote(lang=lang, include_strobe=True),
            digits=digits,
        )

    def to_markdown(self, lang: str = "en", digits: int = 4, include_strobe: bool = True) -> str:
        df_loc = self.to_dataframe(lang=lang, output="pandas")
        fn = self._build_footnote(lang=lang, include_strobe=include_strobe)
        return dataframe_to_markdown(df_loc, title=self.title, footnote=fn or None, digits=digits)

    def to_latex(
        self,
        lang: str = "en",
        caption: str | None = None,
        label: str | None = None,
        digits: int = 4,
        include_strobe: bool = False,
    ) -> str:
        df_loc = self.to_dataframe(lang=lang, output="pandas")
        fn = self._build_footnote(lang=lang, include_strobe=include_strobe) or None
        return dataframe_to_latex(
            df_loc, caption=caption or self.title, label=label, footnote=fn, digits=digits
        )

    def to_html(self, lang: str = "en", digits: int = 4, include_strobe: bool = True) -> str:
        df_loc = self.to_dataframe(lang=lang, output="pandas")
        fn = self._build_footnote(lang=lang, include_strobe=include_strobe) or None
        return dataframe_to_html(df_loc, title=self.title, footnote=fn, digits=digits)

    def to_excel(
        self, path: str | Path, lang: str = "en", include_strobe: bool = True
    ) -> Path:
        df_loc = self.to_dataframe(lang=lang, output="pandas")
        fn = self._build_footnote(lang=lang, include_strobe=include_strobe) or None
        return dataframe_to_excel(df_loc, path=path, title=self.title, footnote=fn)

    def to_word(
        self, path: str | Path, lang: str = "en", digits: int = 4, include_strobe: bool = True
    ) -> Path:
        df_loc = self.to_dataframe(lang=lang, output="pandas")
        fn = self._build_footnote(lang=lang, include_strobe=include_strobe) or None
        return dataframe_to_word(df_loc, path=path, title=self.title, footnote=fn, digits=digits)

    def _repr_html_(self) -> str:
        return self.to_html(lang="en", include_strobe=True)

    def __repr__(self) -> str:
        return self.summary(lang="en")


@dataclass
class DecompositionResult:
    """Result container for Wagstaff, RIF-I-OLS, RIF-Oaxaca, and Subgroup decompositions."""

    contributions: pd.DataFrame
    overall_summary: pd.DataFrame
    title: str = "Health Inequality Decomposition"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dataframe(self, lang: str | None = None, output: str = "pandas") -> Any:
        df = self.contributions.copy()
        if lang is not None:
            col_map = {
                "factor": tr("factor", lang),
                "elasticity": tr("elasticity", lang),
                "factor_ci": tr("factor_ci", lang),
                "contribution": tr("contribution", lang),
                "pct_share": tr("pct_share", lang),
                "se": tr("se", lang),
                "ci_low": tr("ci_low", lang),
                "ci_high": tr("ci_high", lang),
                "p_value": tr("p_value", lang),
                "explained": tr("explained", lang),
                "unexplained": tr("unexplained", lang),
            }
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        return convert_output_df(df, backend=output)

    def strobe_equity_note(self, lang: str = "en") -> str:
        return generate_strobe_equity_note(self.metadata, lang=lang)

    def summary(self, lang: str = "en", digits: int = 4) -> str:
        ov_col_map = {
            "component": tr("measure", lang),
            "metric": tr("measure", lang),
            "estimate": tr("estimate", lang),
            "pct_share": tr("pct_share", lang),
            "se": tr("se", lang),
        }
        ov_disp = self.overall_summary.rename(
            columns={k: v for k, v in ov_col_map.items() if k in self.overall_summary.columns}
        )
        top_md = dataframe_to_markdown(ov_disp, title=f"{self.title} — overview", digits=digits)
        fac_md = dataframe_to_markdown(
            self.to_dataframe(lang=lang, output="pandas"),
            title=f"{self.title} — variables",
            footnote=self.strobe_equity_note(lang=lang),
            digits=digits,
        )
        return f"{top_md}\n\n{fac_md}"

    def to_markdown(self, lang: str = "en", digits: int = 4) -> str:
        return self.summary(lang=lang, digits=digits)

    def to_latex(self, lang: str = "en", caption: str | None = None, digits: int = 4) -> str:
        return dataframe_to_latex(
            self.to_dataframe(lang=lang, output="pandas"),
            caption=caption or self.title,
            digits=digits,
        )

    def to_html(self, lang: str = "en", digits: int = 4) -> str:
        return dataframe_to_html(
            self.to_dataframe(lang=lang, output="pandas"),
            title=self.title,
            footnote=self.strobe_equity_note(lang=lang),
            digits=digits,
        )

    def to_excel(self, path: str | Path, lang: str = "en") -> Path:
        return dataframe_to_excel(
            self.to_dataframe(lang=lang, output="pandas"),
            path=path,
            title=self.title,
            footnote=self.strobe_equity_note(lang=lang),
        )

    def to_word(self, path: str | Path, lang: str = "en", digits: int = 4) -> Path:
        return dataframe_to_word(
            self.to_dataframe(lang=lang, output="pandas"),
            path=path,
            title=self.title,
            footnote=self.strobe_equity_note(lang=lang),
            digits=digits,
        )

    def plot(self, **kwargs: Any) -> Any:
        from esther_ineq.plots.gradients import plot_decomposition

        return plot_decomposition(self, **kwargs)

    def _repr_html_(self) -> str:
        return self.to_html(lang="en")

    def __repr__(self) -> str:
        return self.summary(lang="en")


@dataclass
class CurveResult:
    """Result container for Concentration and Lorenz curves with simultaneous/pointwise CIs."""

    ordinates: pd.DataFrame
    curve_kind: str  # "concentration" | "lorenz"
    curve_type: str  # "relative" | "generalized" | "absolute"
    title: str = "Concentration Curve"
    metadata: dict[str, Any] = field(default_factory=dict)
    vcov: dict[str, np.ndarray] = field(default_factory=dict)

    def to_dataframe(self, output: str = "pandas") -> Any:
        return convert_output_df(self.ordinates.copy(), backend=output)

    def plot(self, **kwargs: Any) -> Any:
        from esther_ineq.plots.curves import plot_curve

        return plot_curve(self, **kwargs)

    def to_markdown(self, digits: int = 4) -> str:
        return dataframe_to_markdown(self.ordinates, title=self.title, digits=digits)

    def to_latex(self, caption: str | None = None, digits: int = 4) -> str:
        return dataframe_to_latex(self.ordinates, caption=caption or self.title, digits=digits)

    def to_html(self, digits: int = 4) -> str:
        return dataframe_to_html(self.ordinates, title=self.title, digits=digits)

    def _repr_html_(self) -> str:
        return self.to_html()

    def __repr__(self) -> str:
        return self.to_markdown()
