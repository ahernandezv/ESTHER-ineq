"""Reusable first-class data & survey design containers (`SurveyHealthData` & `GroupedHealthData`)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from esther_ineq._dataframe import (
    ensure_pandas_df,
    extract_from_svy_sample,
    is_svy_sample,
    to_clean_float_array,
)
from esther_ineq.core.results import CurveResult, DecompositionResult, InequalityResult


class SurveyHealthData:
    """Complex survey microdata container (similar to Stata `svyset` / R `svydesign`).

    Binds a dataset (`pandas.DataFrame`, `polars.DataFrame`, `dict`, or `svy.Sample`)
    once to its sampling design (`weights`, `strata`, `psu`, `fpc`, `rep_weights`),
    preserving full-population PSU and stratum degrees of freedom during unconditional
    subpopulation/domain analyses (`by` / `subpop`).
    """

    def __init__(
        self,
        data: Any,
        weights: str | None = None,
        strata: str | None = None,
        psu: str | None = None,
        fpc: str | None = None,
        rep_weights: list[str] | None = None,
        rep_type: str = "brr",
        fay_rho: float = 0.0,
        lonely_psu: str = "remove",
    ) -> None:
        if is_svy_sample(data):
            spec = extract_from_svy_sample(data)
            df = spec.df.copy()
            weights = weights or spec.weights
            strata = strata or spec.strata
            psu = psu or spec.psu
            fpc = fpc or spec.fpc
            rep_weights = rep_weights or spec.rep_weights
            if spec.rep_type and rep_type == "brr":
                rep_type = spec.rep_type
            self.source_backend = "svy"
        else:
            df_raw, backend = ensure_pandas_df(data)
            df = df_raw.copy()
            self.source_backend = backend

        for col_label, col_name in [
            ("weights", weights),
            ("strata", strata),
            ("psu", psu),
            ("fpc", fpc),
        ]:
            if col_name is not None and col_name not in df.columns:
                raise KeyError(
                    f"Specified `{col_label}={col_name!r}` not found in columns: {list(df.columns)}."
                )

        if weights is not None:
            w_vals = to_clean_float_array(df[weights], name=weights)
            if np.any(np.isnan(w_vals)) or np.any(w_vals < 0) or np.sum(w_vals) <= 0:
                raise ValueError(f"Weight column `{weights}` must be non-missing, non-negative, and sum > 0.")

        if rep_weights is not None:
            missing_rep = [c for c in rep_weights if c not in df.columns]
            if missing_rep:
                raise KeyError(f"Replicate weight columns missing from data: {missing_rep}")

        self.df: pd.DataFrame = df.reset_index(drop=True)
        self.weights: str | None = weights
        self.strata: str | None = strata
        self.psu: str | None = psu
        self.fpc: str | None = fpc
        self.rep_weights: list[str] | None = list(rep_weights) if rep_weights else None
        self.rep_type: str = rep_type
        self.fay_rho: float = fay_rho
        self.lonely_psu: str = lonely_psu

    @property
    def n_obs(self) -> int:
        return len(self.df)

    def get_weights_array(self, mask: np.ndarray | None = None) -> np.ndarray:
        df_sub = self.df if mask is None else self.df.loc[mask]
        if self.weights is None:
            return np.ones(len(df_sub), dtype=np.float64)
        return to_clean_float_array(df_sub[self.weights], name=self.weights)

    def get_design_arrays(
        self, mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        df_sub = self.df if mask is None else self.df.loc[mask]
        w = self.get_weights_array(mask=mask)
        st = df_sub[self.strata].to_numpy() if self.strata is not None else None
        ps = df_sub[self.psu].to_numpy() if self.psu is not None else None
        fp = (
            to_clean_float_array(df_sub[self.fpc], name=self.fpc)
            if self.fpc is not None
            else None
        )
        return w, st, ps, fp

    def design_columns(self) -> list[str]:
        cols: list[str] = []
        for c in (self.weights, self.strata, self.psu, self.fpc):
            if c is not None:
                cols.append(c)
        if self.rep_weights:
            cols.extend(self.rep_weights)
        return cols

    # --- High-level estimation methods ---

    def xtile(
        self, column: str, n_quantiles: int = 5, labels: list[Any] | None = None
    ) -> pd.Series:
        """Compute survey-weighted quantile categories matching Stata `xtile ... [pw=w], nq(K)`."""
        from esther_ineq.core.ranks import xtile

        if column not in self.df.columns:
            raise KeyError(f"`{column}` not found in dataset.")
        w = self.get_weights_array()
        return xtile(self.df[column], weights=w, n_quantiles=n_quantiles, labels=labels)

    def mean(self, outcome: str, by: str | None = None, **kwargs: Any) -> InequalityResult:
        """Design-based survey mean / prevalence (`svy: mean` / `svy: tab ..., percent ci cv`)."""
        from esther_ineq.measures.concentration import survey_mean

        return survey_mean(self, outcome=outcome, by=by, **kwargs)

    def concentration_index(self, outcome: str, rank: str, **kwargs: Any) -> InequalityResult:
        from esther_ineq.measures.concentration import concentration_index

        return concentration_index(self, outcome=outcome, rank=rank, **kwargs)

    def classical_inequality(self, outcome: str, **kwargs: Any) -> InequalityResult:
        from esther_ineq.measures.classical import classical_inequality

        return classical_inequality(self, outcome=outcome, **kwargs)

    def who_summary(self, outcome: str, dimension: str, **kwargs: Any) -> InequalityResult:
        from esther_ineq.measures.who_heat import who_summary

        return who_summary(self, outcome=outcome, dimension=dimension, **kwargs)

    def sii_rii(self, outcome: str, rank: str, **kwargs: Any) -> InequalityResult:
        from esther_ineq.measures.sii_rii import sii_rii

        return sii_rii(self, outcome=outcome, rank=rank, **kwargs)

    def curve(self, outcome: str, rank: str | None = None, **kwargs: Any) -> CurveResult:
        from esther_ineq.measures.concentration import concentration_curve

        return concentration_curve(self, outcome=outcome, rank=rank, **kwargs)

    def horizontal_inequity(
        self,
        outcome: str,
        rank: str,
        need_vars: list[str] | None = None,
        non_need_vars: list[str] | None = None,
        **kwargs: Any,
    ) -> InequalityResult:
        from esther_ineq.standardize.need_hi import horizontal_inequity

        return horizontal_inequity(
            self,
            outcome=outcome,
            rank=rank,
            need_vars=need_vars,
            non_need_vars=non_need_vars,
            **kwargs,
        )

    def decompose_wagstaff(
        self,
        rank: str,
        formula: str | None = None,
        outcome: str | None = None,
        covariates: list[str] | None = None,
        **kwargs: Any,
    ) -> DecompositionResult:
        from esther_ineq.decompose.wagstaff import decompose_wagstaff

        return decompose_wagstaff(
            self,
            rank=rank,
            formula=formula,
            outcome=outcome,
            covariates=covariates,
            **kwargs,
        )

    def decompose_rif(
        self,
        rank: str,
        formula: str | None = None,
        outcome: str | None = None,
        covariates: list[str] | None = None,
        **kwargs: Any,
    ) -> DecompositionResult:
        from esther_ineq.decompose.rif_oaxaca import decompose_rif

        return decompose_rif(
            self,
            rank=rank,
            formula=formula,
            outcome=outcome,
            covariates=covariates,
            **kwargs,
        )

    def decompose_oaxaca_rif(
        self,
        rank: str,
        group: str,
        formula: str | None = None,
        outcome: str | None = None,
        covariates: list[str] | None = None,
        **kwargs: Any,
    ) -> DecompositionResult:
        from esther_ineq.decompose.rif_oaxaca import decompose_oaxaca_rif

        return decompose_oaxaca_rif(
            self,
            rank=rank,
            group=group,
            formula=formula,
            outcome=outcome,
            covariates=covariates,
            **kwargs,
        )

    def equiplot(self, outcome: str, subgroup: str, **kwargs: Any) -> Any:
        from esther_ineq.plots.equiplot import equiplot

        return equiplot(self, outcome=outcome, subgroup=subgroup, **kwargs)


class GroupedHealthData:
    """Disaggregated / routine surveillance subgroup container (WHO `healthequal` & UKHSA style).

    Accepts pre-aggregated subgroup estimates (`estimate` + optional `se`), or raw event counts
    (`events` + `population`), along with subgroup population weights (`population`),
    dimension ordering (`ordered`), indicator polarity (`favorable`), and scale (`scale`,
    e.g., `1.0` for proportions, `100.0` for percentages, `1000.0` per 1,000 live births).
    """

    def __init__(
        self,
        data: Any,
        subgroup: str,
        estimate: str | None = None,
        se: str | None = None,
        population: str | None = None,
        events: str | None = None,
        subgroup_order: str | list[Any] | None = None,
        ordered: bool = True,
        favorable: bool | None = None,
        reference_group: Any | None = None,
        scale: float = 1.0,
        sample_size: str | None = None,
    ) -> None:
        df_raw, backend = ensure_pandas_df(data)
        df = df_raw.copy().reset_index(drop=True)
        self.source_backend = backend

        if subgroup not in df.columns:
            raise KeyError(f"`subgroup={subgroup!r}` not found in columns: {list(df.columns)}.")

        if estimate is None and (events is None or population is None):
            raise ValueError(
                "Provide either `estimate` (pre-computed subgroup rates/means) "
                "or both `events` and `population`."
            )

        if estimate is None and events is not None and population is not None:
            ev = to_clean_float_array(df[events], name=events)
            pop_arr = to_clean_float_array(df[population], name=population)
            if np.any(pop_arr <= 0):
                raise ValueError("`population` denominators must be strictly positive.")
            rate = (ev / pop_arr) * scale
            df["__computed_estimate__"] = rate
            estimate_col = "__computed_estimate__"
            if se is None:
                # Exact binomial / Poisson standard error scaled by `scale`
                p_raw = ev / pop_arr
                if np.all((p_raw >= 0.0) & (p_raw <= 1.0)):
                    se_vals = np.sqrt(np.maximum(p_raw * (1.0 - p_raw), 1e-12) / pop_arr) * scale
                else:
                    se_vals = (np.sqrt(np.maximum(ev, 0.5)) / pop_arr) * scale
                df["__computed_se__"] = se_vals
                se_col: str | None = "__computed_se__"
            else:
                se_col = se
        else:
            assert estimate is not None
            if estimate not in df.columns:
                raise KeyError(f"`estimate={estimate!r}` not found in DataFrame.")
            estimate_col = estimate
            se_col = se
            if se_col is not None and se_col not in df.columns:
                raise KeyError(f"`se={se_col!r}` not found in DataFrame.")

        if population is not None and population not in df.columns:
            raise KeyError(f"`population={population!r}` not found in DataFrame.")

        # Apply explicit subgroup ordering if provided
        if isinstance(subgroup_order, str):
            if subgroup_order not in df.columns:
                raise KeyError(f"`subgroup_order={subgroup_order!r}` not found in DataFrame.")
            df = df.sort_values(by=subgroup_order, kind="mergesort").reset_index(drop=True)
        elif isinstance(subgroup_order, list):
            cat_type = pd.CategoricalDtype(categories=subgroup_order, ordered=True)
            df["__order_key__"] = df[subgroup].astype(cat_type)
            df = df.sort_values(by="__order_key__", kind="mergesort").drop(columns=["__order_key__"]).reset_index(drop=True)

        self.df: pd.DataFrame = df
        self.subgroup: str = subgroup
        self.estimate: str = estimate_col
        self.se: str | None = se_col
        self.population: str | None = population
        self.events: str | None = events
        self.ordered: bool = ordered
        self.favorable: bool | None = favorable
        self.reference_group: Any | None = reference_group
        self.scale: float = float(scale)
        self.sample_size: str | None = sample_size

    def who_summary(self, **kwargs: Any) -> InequalityResult:
        from esther_ineq.measures.who_heat import who_summary

        return who_summary(self, **kwargs)

    def sii_rii(self, **kwargs: Any) -> InequalityResult:
        from esther_ineq.measures.sii_rii import sii_rii

        return sii_rii(self, **kwargs)

    def concentration_index(self, **kwargs: Any) -> InequalityResult:
        from esther_ineq.measures.concentration import concentration_index

        return concentration_index(self, **kwargs)

    def equiplot(self, **kwargs: Any) -> Any:
        from esther_ineq.plots.equiplot import equiplot

        return equiplot(self, **kwargs)
