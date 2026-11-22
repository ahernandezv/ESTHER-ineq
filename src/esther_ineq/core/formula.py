"""R/Stata-style formula parser & stateful design matrix builder with factor grouping."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class FactorEncodingSpec:
    """Stored encoding metadata for stateful prediction / counterfactual transformation."""

    term_raw: str
    factor_name: str
    kind: str  # "intercept" | "numeric" | "categorical" | "expr" | "interaction"
    col_names: list[str]
    col_indices: list[int]
    categories: list[Any] | None = None
    base_category: Any | None = None
    sub_specs: list[FactorEncodingSpec] = field(default_factory=list)


@dataclass
class DesignMatrixResult:
    """Constructed response vector, design matrix, column names, and factor-group mappings."""

    y: np.ndarray | None
    outcome_name: str | None
    X: np.ndarray
    col_names: list[str]
    factor_groups: dict[str, list[int]]
    specs: list[FactorEncodingSpec]
    has_intercept: bool
    valid_mask: np.ndarray

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform a new/counterfactual DataFrame using the exact fitted factor levels."""
        n = len(df)
        cols: list[np.ndarray] = []
        for spec in self.specs:
            cols.extend(_evaluate_spec_on_df(spec, df, n))
        if not cols:
            return np.empty((n, 0), dtype=np.float64)
        return np.column_stack(cols).astype(np.float64, copy=False)


_CAT_PATTERN = re.compile(
    r"^C\(\s*([A-Za-z_][A-Za-z0-9_.]*)\s*(?:,\s*(?:base|reference|Treatment)\s*=\s*['\"]?([^'\")]+)['\"]?\s*)?\)$"
)
_I_PATTERN = re.compile(r"^I\((.+)\)$")


def _is_categorical_series(s: pd.Series) -> bool:
    """Detect string, object, categorical, or boolean columns safely across Pandas 2.x and 3.x."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        return True
    if pd.api.types.is_bool_dtype(s.dtype):
        return True
    if pd.api.types.is_string_dtype(s.dtype) or pd.api.types.is_object_dtype(s.dtype):
        return True
    return False


def _split_top_level_plus(rhs: str) -> tuple[list[str], bool]:
    """Split RHS formula on top-level `+` or `-` tokens while respecting parentheses."""
    terms: list[str] = []
    has_intercept = True
    depth = 0
    buf: list[str] = []
    sign = "+"

    def flush(cur_sign: str, token_str: str) -> None:
        nonlocal has_intercept
        tok = token_str.strip()
        if not tok:
            return
        if tok == "1":
            has_intercept = cur_sign != "-"
            return
        if tok == "0" and cur_sign == "+":
            has_intercept = False
            return
        if cur_sign == "-":
            raise ValueError(
                f"Unsupported `- {tok}` in formula; only `- 1` or `+ 0` is supported to drop intercept."
            )
        terms.append(tok)

    for ch in rhs:
        if ch in "([":
            depth += 1
            buf.append(ch)
        elif ch in ")]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif depth == 0 and ch in "+-":
            flush(sign, "".join(buf))
            buf = []
            sign = ch
        else:
            buf.append(ch)
    flush(sign, "".join(buf))

    # Expand `a * b` shorthand into `a + b + a:b`
    expanded: list[str] = []
    for t in terms:
        if "*" in t and not t.startswith("I("):
            parts = [p.strip() for p in _split_outside_parens(t, "*")]
            if len(parts) == 2:
                expanded.extend([parts[0], parts[1], f"{parts[0]}:{parts[1]}"])
            else:
                expanded.append(t)
        else:
            expanded.append(t)

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique_terms: list[str] = []
    for t in expanded:
        if t not in seen:
            seen.add(t)
            unique_terms.append(t)
    return unique_terms, has_intercept


def _split_outside_parens(text: str, sep: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in text:
        if ch in "([":
            depth += 1
            buf.append(ch)
        elif ch in ")]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif depth == 0 and ch == sep:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def _safe_eval_expr(expr: str, df: pd.DataFrame) -> np.ndarray:
    """Safely evaluate arithmetic expressions inside `I(...)` over DataFrame columns."""
    allowed_funcs: dict[str, Any] = {
        "np": np,
        "log": np.log,
        "log1p": np.log1p,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "abs": np.abs,
    }
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if isinstance(
            node,
            (
                ast.Expression,
                ast.BinOp,
                ast.UnaryOp,
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Div,
                ast.Pow,
                ast.Mod,
                ast.USub,
                ast.UAdd,
                ast.Compare,
                ast.Gt,
                ast.GtE,
                ast.Lt,
                ast.LtE,
                ast.Eq,
                ast.NotEq,
                ast.Constant,
                ast.Name,
                ast.Call,
                ast.Load,
            ),
        ):
            continue
        raise ValueError(f"Disallowed syntax `{type(node).__name__}` in expression `{expr}`.")

    env: dict[str, Any] = dict(allowed_funcs)
    for col in df.columns:
        if col.isidentifier():
            try:
                env[col] = np.asarray(df[col], dtype=np.float64)
            except (ValueError, TypeError):
                env[col] = df[col].to_numpy()
    val = eval(compile(tree, "<formula_expr>", "eval"), {"__builtins__": {}}, env)
    return np.asarray(val, dtype=np.float64)


def _fit_single_term(
    term: str, df: pd.DataFrame, drop_first: bool = True
) -> tuple[FactorEncodingSpec, list[np.ndarray]]:
    """Build columns and encoding spec for one RHS term."""
    cat_match = _CAT_PATTERN.match(term)
    if cat_match:
        col_name = cat_match.group(1)
        base_raw = cat_match.group(2)
        if col_name not in df.columns:
            raise KeyError(f"Categorical variable `{col_name}` not found in DataFrame.")
        return _encode_categorical_col(term, col_name, df[col_name], base_raw, drop_first)

    i_match = _I_PATTERN.match(term)
    if i_match:
        inner = i_match.group(1).strip()
        arr = _safe_eval_expr(inner, df)
        spec = FactorEncodingSpec(
            term_raw=term,
            factor_name=term,
            kind="expr",
            col_names=[term],
            col_indices=[],
            base_category=inner,
        )
        return spec, [arr]

    if ":" in term:
        sub_terms = [s.strip() for s in _split_outside_parens(term, ":")]
        sub_specs: list[FactorEncodingSpec] = []
        sub_mats: list[list[np.ndarray]] = []
        for st in sub_terms:
            sp, cols = _fit_single_term(st, df, drop_first=True)
            sub_specs.append(sp)
            sub_mats.append(cols)
        # Pairwise / multiway Kronecker column product
        prod_cols = sub_mats[0]
        prod_names = sub_specs[0].col_names
        for sp_next, cols_next in zip(sub_specs[1:], sub_mats[1:]):
            new_cols: list[np.ndarray] = []
            new_names: list[str] = []
            for c1, n1 in zip(prod_cols, prod_names):
                for c2, n2 in zip(cols_next, sp_next.col_names):
                    new_cols.append(c1 * c2)
                    new_names.append(f"{n1}:{n2}")
            prod_cols = new_cols
            prod_names = new_names
        factor_label = ":".join(sp.factor_name for sp in sub_specs)
        spec = FactorEncodingSpec(
            term_raw=term,
            factor_name=factor_label,
            kind="interaction",
            col_names=prod_names,
            col_indices=[],
            sub_specs=sub_specs,
        )
        return spec, prod_cols

    if term not in df.columns:
        raise KeyError(f"Variable `{term}` not found in DataFrame columns: {list(df.columns)}")

    s = df[term]
    if _is_categorical_series(s) and not pd.api.types.is_bool_dtype(s.dtype):
        return _encode_categorical_col(term, term, s, None, drop_first)
    if pd.api.types.is_bool_dtype(s.dtype):
        arr = s.astype(np.float64).to_numpy()
    else:
        arr = np.asarray(s, dtype=np.float64)
    spec = FactorEncodingSpec(
        term_raw=term,
        factor_name=term,
        kind="numeric",
        col_names=[term],
        col_indices=[],
    )
    return spec, [arr]


def _encode_categorical_col(
    term_raw: str,
    col_name: str,
    s: pd.Series,
    base_raw: Any | None,
    drop_first: bool,
) -> tuple[FactorEncodingSpec, list[np.ndarray]]:
    if isinstance(s.dtype, pd.CategoricalDtype):
        cats = [c for c in s.cat.categories if (s == c).any()]
    else:
        non_null = s.dropna().unique().tolist()
        try:
            cats = sorted(non_null)
        except TypeError:
            cats = sorted(non_null, key=str)

    if len(cats) == 0:
        raise ValueError(f"Categorical column `{col_name}` has no non-missing levels.")

    base_cat = cats[0]
    if base_raw is not None:
        matched = None
        for c in cats:
            if c == base_raw or str(c) == str(base_raw).strip():
                matched = c
                break
        if matched is None:
            raise ValueError(
                f"Requested reference level `{base_raw}` not found in `{col_name}` levels {cats}."
            )
        base_cat = matched

    active_cats = [c for c in cats if c != base_cat] if drop_first else list(cats)
    cols: list[np.ndarray] = []
    col_names: list[str] = []
    vals = s.to_numpy()
    for c in active_cats:
        cols.append((vals == c).astype(np.float64))
        col_names.append(f"{col_name}[T.{c}]")

    spec = FactorEncodingSpec(
        term_raw=term_raw,
        factor_name=col_name,
        kind="categorical",
        col_names=col_names,
        col_indices=[],
        categories=active_cats,
        base_category=base_cat,
    )
    return spec, cols


def _evaluate_spec_on_df(spec: FactorEncodingSpec, df: pd.DataFrame, n: int) -> list[np.ndarray]:
    if spec.kind == "intercept":
        return [np.ones(n, dtype=np.float64)]
    if spec.kind == "numeric":
        s = df[spec.factor_name]
        if pd.api.types.is_bool_dtype(s.dtype):
            return [s.astype(np.float64).to_numpy()]
        return [np.asarray(s, dtype=np.float64)]
    if spec.kind == "expr":
        return [_safe_eval_expr(str(spec.base_category), df)]
    if spec.kind == "categorical":
        vals = df[spec.factor_name].to_numpy()
        return [(vals == c).astype(np.float64) for c in (spec.categories or [])]
    if spec.kind == "interaction":
        sub_mats = [_evaluate_spec_on_df(sp, df, n) for sp in spec.sub_specs]
        prod_cols = sub_mats[0]
        for cols_next in sub_mats[1:]:
            prod_cols = [c1 * c2 for c1 in prod_cols for c2 in cols_next]
        return prod_cols
    raise ValueError(f"Unknown spec kind `{spec.kind}`.")


def build_design_matrix(
    df: pd.DataFrame,
    formula: str | None = None,
    outcome: str | None = None,
    covariates: list[str] | None = None,
    categorical: list[str] | None = None,
    add_intercept: bool = True,
    extra_cols_for_na: list[str] | None = None,
) -> DesignMatrixResult:
    """Construct response vector `y`, design matrix `X`, and factor-group mappings.

    Supports both R/Stata formulas (`"stunting ~ C(mother_edu) + C(area) + age"`)
    and explicit column lists (`outcome="stunting", covariates=["mother_edu", "area", "age"]`).
    Automatically tracks all dummy columns generated by each categorical factor so
    Wagstaff and RIF-Oaxaca decompositions report reference-invariant total factor shares.
    """
    cat_set = set(categorical or [])
    if formula is not None:
        if "~" in formula:
            lhs_raw, rhs_raw = formula.split("~", 1)
            lhs = lhs_raw.strip() or None
        else:
            lhs = outcome
            rhs_raw = formula
        rhs_terms, has_intercept = _split_top_level_plus(rhs_raw)
    else:
        lhs = outcome
        has_intercept = add_intercept
        if not covariates:
            raise ValueError("Provide either `formula` or non-empty `covariates`.")
        rhs_terms = [f"C({c})" if c in cat_set else c for c in covariates]

    # Determine complete-case mask across outcome, referenced columns, and extra survey cols
    referenced_cols: list[str] = []
    if lhs is not None and lhs in df.columns:
        referenced_cols.append(lhs)
    for col in df.columns:
        for t in rhs_terms:
            if re.search(rf"\b{re.escape(col)}\b", t):
                referenced_cols.append(col)
                break
    if extra_cols_for_na:
        for c in extra_cols_for_na:
            if c in df.columns:
                referenced_cols.append(c)

    referenced_cols = list(dict.fromkeys(referenced_cols))
    if referenced_cols:
        valid_mask = df[referenced_cols].notna().all(axis=1).to_numpy()
    else:
        valid_mask = np.ones(len(df), dtype=bool)

    df_clean = df.loc[valid_mask].reset_index(drop=True)
    n_clean = len(df_clean)
    if n_clean == 0:
        raise ValueError("No complete observations remain after dropping missing values.")

    y_arr: np.ndarray | None = None
    if lhs is not None:
        if lhs not in df_clean.columns:
            y_arr = _safe_eval_expr(lhs, df_clean)
        else:
            s_y = df_clean[lhs]
            y_arr = (
                s_y.astype(np.float64).to_numpy()
                if pd.api.types.is_bool_dtype(s_y.dtype)
                else np.asarray(s_y, dtype=np.float64)
            )

    specs: list[FactorEncodingSpec] = []
    all_cols: list[np.ndarray] = []
    col_names: list[str] = []
    factor_groups: dict[str, list[int]] = {}
    cursor = 0

    if has_intercept:
        int_spec = FactorEncodingSpec(
            term_raw="1",
            factor_name="Intercept",
            kind="intercept",
            col_names=["Intercept"],
            col_indices=[0],
        )
        specs.append(int_spec)
        all_cols.append(np.ones(n_clean, dtype=np.float64))
        col_names.append("Intercept")
        cursor = 1

    for t in rhs_terms:
        sp, t_cols = _fit_single_term(t, df_clean, drop_first=True if has_intercept else False)
        if not t_cols:
            continue
        idxs = list(range(cursor, cursor + len(t_cols)))
        sp.col_indices = idxs
        specs.append(sp)
        all_cols.extend(t_cols)
        col_names.extend(sp.col_names)
        factor_groups.setdefault(sp.factor_name, []).extend(idxs)
        cursor += len(t_cols)

    X_mat = (
        np.column_stack(all_cols).astype(np.float64, copy=False)
        if all_cols
        else np.empty((n_clean, 0), dtype=np.float64)
    )

    return DesignMatrixResult(
        y=y_arr,
        outcome_name=lhs,
        X=X_mat,
        col_names=col_names,
        factor_groups=factor_groups,
        specs=specs,
        has_intercept=has_intercept,
        valid_mask=valid_mask,
    )
