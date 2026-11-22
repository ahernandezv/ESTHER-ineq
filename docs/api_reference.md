# API Reference — `ESTHER-ineq` (`v0.1.0`)

---

## 1. Data Containers (`esther_ineq.core`)

### `SurveyHealthData`
```python
esther_ineq.SurveyHealthData(
    data,
    weights=None,
    strata=None,
    psu=None,
    fpc=None,
    rep_weights=None,
    rep_type="brr",
    fay_rho=0.0,
    lonely_psu="remove",
)
```
Reusable complex survey microdata container accepting `pandas.DataFrame`, `polars.DataFrame`, `dict`, or `svy.Sample`.
- **Methods:** `.xtile(...)`, `.mean(...)`, `.concentration_index(...)`, `.classical_inequality(...)`, `.who_summary(...)`, `.sii_rii(...)`, `.curve(...)`, `.horizontal_inequity(...)`, `.decompose_wagstaff(...)`, `.decompose_rif(...)`, `.decompose_oaxaca_rif(...)`, `.equiplot(...)`.

### `GroupedHealthData`
```python
esther_ineq.GroupedHealthData(
    data,
    subgroup,
    estimate=None,
    se=None,
    population=None,
    events=None,
    subgroup_order=None,
    ordered=True,
    favorable=None,
    reference_group=None,
    scale=1.0,
    sample_size=None,
)
```
Disaggregated subgroup summary container for WHO HEAT or routine surveillance tables.
- **Methods:** `.who_summary(...)`, `.sii_rii(...)`, `.concentration_index(...)`, `.equiplot(...)`.

---

## 2. Estimation Functions (`esther_ineq.measures`)

- **`xtile(values, weights=None, n_quantiles=5, labels=None)`**: Survey-weighted quantile groups matching Stata `xtile ... [pw=w], nq(K)`.
- **`survey_mean(data, outcome, by=None, scale=1.0, logit_ci_for_proportions=True, ...)`**: Design-based survey mean / proportion with logit confidence intervals, `CV (%)`, and `DEFF`.
- **`concentration_index(data, outcome=None, rank=None, method="standard", bounds=None, v=2.0, beta=2.0, rank_order="asc", strata_for_ridit=None, by=None, rank_scope="within", vce="if", favorable=None, ...)`**
  - `method`: `"standard"`, `"generalized"`, `"modified"`, `"wagstaff"`, `"erreygers"`, `"extended"`, `"extended_erreygers"`, `"extended_wagstaff"`, `"symmetric"`, `"symmetric_relative"`, or a list of methods.
  - `vce`: `"if"` (default exact Influence Function), `"convenient"`, `"newey"`, `"replicate"`, `"bootstrap"`.
- **`concentration_curve(data, outcome, rank=None, curve_type="relative", n_grid=21, by=None, simultaneous_bands=False, ...)`**
- **`classical_inequality(data, outcome, indices=None, atkinson_eps=1.0, ge_alpha=(0.0, 1.0), sgini_v=2.0, ...)`**
- **`decompose_subgroup_ge(data, outcome, by, alpha=1.0, bootstrap_reps=200, ...)`**
- **`who_summary(data, outcome=None, dimension=None, measures="all", ordered=None, favorable=None, reference_group=None, scale=None, ...)`**
  - Supports all 21 WHO summary codes: `d`, `r`, `par`, `paf`, `aci`, `rci`, `sii`, `rii`, `bgv`, `bgsd`, `covar`, `mdmw`, `mdmu`, `mdbw`, `mdbu`, `mdrw`, `mdru`, `idisw`, `idisu`, `ti`, `mld`.
- **`sii_rii(data, outcome=None, rank=None, method="auto", covariates=None, categorical=None, rank_order="asc", strata_for_ridit=None, favorable=None, scale=1.0, ...)`**
  - `method`: `"auto"`, `"logit_marginal"`, `"probit_marginal"`, `"moreno_betancur"`, `"linear"`.

---

## 3. Standardization (`esther_ineq.standardize`) & Decomposition (`esther_ineq.decompose`)

- **`direct_standardize(data, events, population, stratum, group=None, standard_pop="who_2000_2025", multiplier=100_000.0, ci_method="dobson", ...)`**
- **`indirect_standardize(data, events, population, stratum, group, ref_rates=None, multiplier=100_000.0, output_type="both", ...)`**
- **`get_standard_population(name="who_2000_2025")`** (`"who_2000_2025"`, `"segi_1960"`, `"european_2013"`, `"who_broad_5"`).
- **`standardize_health_need(data, outcome, need_vars, non_need_vars=None, categorical=None, family="auto", link=None, ...)`**
- **`horizontal_inequity(data, outcome, rank, need_vars, non_need_vars=None, categorical=None, method="standard", bootstrap_reps=200, ...)`**
- **`decompose_wagstaff(data, rank, formula=None, outcome=None, covariates=None, method="standard", family="gaussian", link=None, marginal_effects="ame", bootstrap_reps=200, ...)`**
- **`decompose_rif(data, rank, formula=None, outcome=None, covariates=None, method="erreygers", vce="if", ...)`**
- **`decompose_oaxaca_rif(data, rank, group, formula=None, outcome=None, covariates=None, group_levels=None, method="erreygers", reweight=False, bootstrap_reps=200, ...)`**

---

## 4. Visualization (`esther_ineq.plots`) & Reporting (`InequalityResult` / `DecompositionResult`)

- **Plotting (`backend="matplotlib" | "plotly"`, `lang="en" | "es" | "pt"`):**
  - `equiplot(...)`
  - `plot_curve(...)`
  - `plot_sii_gradient(...)`
  - `plot_decomposition(...)`
  - `funnel_plot(...)`
- **Export and `STROBE-Equity` methods on result objects (`lang="en"` default):**
  - `.summary(lang="en")`
  - `.to_dataframe(lang="en", output="pandas" | "polars")`
  - `.to_markdown(lang="en")`
  - `.to_latex(lang="en", caption=..., label=...)`
  - `.to_html(lang="en")`
  - `.to_excel("table.xlsx", lang="en")`
  - `.to_word("table.docx", lang="en")`
  - `.strobe_equity_note(lang="en")`
