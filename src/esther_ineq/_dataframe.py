"""Transparent DataFrame & Survey object adapter for Pandas, Polars, dicts, and svy.Sample."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ExtractedSurveySpec:
    """Metadata automatically extracted when a user passes an `svy.Sample` object."""

    df: pd.DataFrame
    weights: str | None = None
    strata: str | None = None
    psu: str | None = None
    fpc: str | None = None
    rep_weights: list[str] | None = None
    rep_type: str | None = None


def is_polars_dataframe(obj: Any) -> bool:
    """Return True if `obj` is a Polars DataFrame or LazyFrame without importing polars eagerly."""
    cls_mod = getattr(type(obj), "__module__", "")
    cls_name = type(obj).__name__
    return cls_mod.startswith("polars") and cls_name in {"DataFrame", "LazyFrame"}


def is_svy_sample(obj: Any) -> bool:
    """Return True if `obj` is an `svy.Sample` instance from `samplics-org/svy`."""
    cls_mod = getattr(type(obj), "__module__", "")
    cls_name = type(obj).__name__
    return (cls_mod.startswith("svy") and cls_name == "Sample") or (
        hasattr(obj, "design") and hasattr(obj, "data")
    )


def ensure_pandas_df(data: Any) -> tuple[pd.DataFrame, str]:
    """Convert supported tabular inputs into a `pandas.DataFrame` and record source backend.

    Parameters
    ----------
    data : pandas.DataFrame | polars.DataFrame | dict | svy.Sample
        Tabular input dataset.

    Returns
    -------
    df : pandas.DataFrame
        Standardized copy/view as a pandas DataFrame.
    backend : str
        One of `"pandas"`, `"polars"`, `"svy"`, or `"dict"`.
    """
    if isinstance(data, pd.DataFrame):
        return data, "pandas"

    if is_polars_dataframe(data):
        if type(data).__name__ == "LazyFrame":
            data = data.collect()
        # Convert Polars to Pandas without requiring pyarrow if unavailable
        try:
            return data.to_pandas(), "polars"
        except Exception:
            return pd.DataFrame(data.to_dict(as_series=False)), "polars"

    if is_svy_sample(data):
        spec = extract_from_svy_sample(data)
        return spec.df, "svy"

    if isinstance(data, dict):
        return pd.DataFrame(data), "dict"

    raise TypeError(
        f"Unsupported data type `{type(data).__name__}`. "
        "Expected a pandas.DataFrame, polars.DataFrame, svy.Sample, or dict."
    )


def extract_from_svy_sample(sample: Any) -> ExtractedSurveySpec:
    """Extract underlying DataFrame and complex design metadata from an `svy.Sample` object."""
    raw_data = getattr(sample, "data", None)
    if raw_data is None and hasattr(sample, "_data"):
        raw_data = sample._data
    if raw_data is None:
        raise ValueError("Could not extract tabular `.data` from the provided `svy.Sample` object.")

    df, _ = ensure_pandas_df(raw_data)
    design = getattr(sample, "design", None)

    weights = None
    strata = None
    psu = None
    fpc = None
    rep_weights = None
    rep_type = None

    if design is not None:
        for attr in ("wgt", "weight", "weights"):
            val = getattr(design, attr, None)
            if isinstance(val, str) and val in df.columns:
                weights = val
                break
        for attr in ("stratum", "strata"):
            val = getattr(design, attr, None)
            if isinstance(val, str) and val in df.columns:
                strata = val
                break
            if isinstance(val, (list, tuple)) and val:
                strata = list(val)[0] if len(val) == 1 else "__combined_stratum__"
                if strata == "__combined_stratum__":
                    df = df.copy()
                    df[strata] = df[list(val)].astype(str).agg("::".join, axis=1)
                break
        for attr in ("psu", "cluster", "ssu"):
            val = getattr(design, attr, None)
            if isinstance(val, str) and val in df.columns:
                psu = val
                break
            if isinstance(val, (list, tuple)) and val:
                psu = list(val)[0]
                break
        for attr in ("fpc",):
            val = getattr(design, attr, None)
            if isinstance(val, str) and val in df.columns:
                fpc = val
                break
        rep_spec = getattr(design, "rep_wgts", None) or getattr(design, "rep_weights", None)
        if rep_spec is not None:
            if isinstance(rep_spec, (list, tuple)):
                rep_weights = [str(c) for c in rep_spec if str(c) in df.columns]
            elif hasattr(rep_spec, "columns"):
                cols = getattr(rep_spec, "columns")
                if isinstance(cols, (list, tuple)):
                    rep_weights = [str(c) for c in cols if str(c) in df.columns]
            method_val = getattr(rep_spec, "method", None) or getattr(rep_spec, "type", None)
            if method_val is not None:
                rep_type = str(method_val).lower()

    return ExtractedSurveySpec(
        df=df,
        weights=weights,
        strata=strata,
        psu=psu,
        fpc=fpc,
        rep_weights=rep_weights,
        rep_type=rep_type,
    )


def convert_output_df(df: pd.DataFrame, backend: str = "pandas") -> Any:
    """Convert an output `pandas.DataFrame` to `"pandas"` or `"polars"` on request."""
    backend_norm = backend.lower().strip()
    if backend_norm == "pandas":
        return df
    if backend_norm == "polars":
        try:
            import polars as pl
        except ImportError as exc:
            raise ImportError(
                "Polars output requested (`output='polars'`), but `polars` is not installed. "
                "Install via `pip install \"esther-ineq[polars]\"`."
            ) from exc
        return pl.from_pandas(df)
    raise ValueError(f"Unknown DataFrame backend `{backend}`. Choose `'pandas'` or `'polars'`.")


def to_clean_float_array(series: pd.Series | np.ndarray, name: str = "variable") -> np.ndarray:
    """Convert a Series or array to 1D float64 numpy array, raising clear errors if non-numeric."""
    try:
        arr = np.asarray(series, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Column/array `{name}` must be numeric; conversion failed: {exc}") from exc
    if arr.ndim != 1:
        raise ValueError(f"`{name}` must be 1-dimensional, got shape {arr.shape}.")
    return arr


def to_rank_float_array(series: pd.Series, name: str = "rank") -> np.ndarray:
    """Extract float64 ranking values from numeric or ordered `pd.Categorical` Series.

    Preserves `NaN`s and prevents silent coercion of string labels (like `'Q1'..'Q5'`) to `NaN`.
    """
    if isinstance(series.dtype, pd.CategoricalDtype):
        codes = series.cat.codes.to_numpy(dtype=np.float64)
        return np.where(codes < 0, np.nan, codes + 1.0)
    if pd.api.types.is_numeric_dtype(series.dtype) or pd.api.types.is_bool_dtype(series.dtype):
        return series.to_numpy(dtype=np.float64, na_value=np.nan)
    try:
        return pd.to_numeric(series, errors="raise").to_numpy(dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise TypeError(
            f"Ranking column `{name}` contains non-numeric strings without an explicit order. "
            "Use numeric values or an ordered `pd.Categorical` (e.g., via `esther_ineq.xtile(..., labels=[...])`)."
        ) from exc
