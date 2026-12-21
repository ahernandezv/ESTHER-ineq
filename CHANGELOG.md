# Changelog

All notable changes to `esther-ineq` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-21

### Changed
- Updated official package title and acronym expansion to **ESTHER-ineq: Epidemiologic Statistics for Transparent Health Equity Reporting** across PyPI package metadata (`pyproject.toml`), `esther_ineq` module docstring, `README.md`, `CITATION.cff`, and MkDocs documentation.

## [0.1.0] - 2026-11-22

### Added
- **Core survey & surveillance architecture (`esther_ineq.core`):**
  - `SurveyHealthData` for stratified multistage cluster surveys (`weights`, `strata`, `psu`, `fpc`, `lonely_psu`, replicate weights, and unconditional subpopulation comparisons) with `pandas`, `polars`, and optional `svy.Sample` support.
  - `GroupedHealthData` for disaggregated WHO/routine surveillance tables (`estimate` + `se` or `events` + `population`).
  - Tie-exact midpoint fractional ranks (`compute_fractional_ranks`), weighted quantiles (`xtile`), and analytical $O(N \log N)$ Gâteaux influence functions (`IF` / `RIF`) with Jann (2016) local smoothing for continuous concentration curves.
  - Self-contained survey IRLS generalized linear model (`GLM`) engine and R/Stata-style `C(...)` formula parser.
- **Health inequality measures (`esther_ineq.measures`):**
  - Rank-dependent concentration indices (`standard`, `generalized`, `modified`, `wagstaff`, `erreygers`, `extended`, `symmetric`), concentration/Lorenz curves with simultaneous confidence bands, and `survey_mean` with logit CIs, `CV (%)`, and `DEFF`.
  - Classical univariate indices (`Gini`, `S-Gini`, `Atkinson` + `EDE`, `Generalized Entropy` / `Theil` / `MLD` with Shorrocks between/within subgroup decomposition, `Palma`, `S80/S20`).
  - All 21 WHO Health Inequality Monitor (`healthequal` / HEAT) summary measures (`who_summary`).
  - Epidemiological `SII` and `RII` (`logit_marginal` G-computation, `moreno_betancur` identity/modified-Poisson GLM, and `linear` WLS).
- **Standardization & horizontal inequity (`esther_ineq.standardize`):**
  - Direct (`direct_standardize`) and indirect (`indirect_standardize`) age/sex standardization with Dobson and Byar Poisson-Gamma confidence intervals and built-in WHO (2000–2025), Segi (1960), and European (2013) standard populations.
  - Gravelle-consistent indirect health-need standardization (`standardize_health_need`) and Horizontal Inequity (`horizontal_inequity`).
- **Regression & counterfactual decompositions (`esther_ineq.decompose`):**
  - Wagstaff, van Doorslaer & Watanabe (2003) linear and nonlinear GLM decomposition (`decompose_wagstaff`) with automatic reference-category-invariant factor grouping.
  - Bivariate `RIF-I-OLS` (`decompose_rif`) and counterfactual Blinder–Oaxaca RIF decomposition (`decompose_oaxaca_rif`) with optional IPW reweighting and Rao–Wu–Yue PSU survey bootstrap inference.
- **Editorial visualizations & `STROBE-Equity` reporting (`esther_ineq.plots`, `esther_ineq.report`, `esther_ineq.datasets`):**
  - Five publication-ready plot families in `matplotlib` and optional `plotly`: `equiplot` (microdata, grouped, and Stata-style wide columns with pattern classification and row sorting), `plot_curve`, `plot_sii_gradient`, `plot_decomposition`, and Spiegelhalter `funnel_plot`.
  - Sentence-case international English defaults (`lang="en"`) with optional Spanish (`lang="es"`) and Portuguese (`lang="pt"`) exports to `DataFrame`, `Markdown`, `LaTeX` (`booktabs`), `HTML`, `Excel (.xlsx)`, and `Word (.docx)`, accompanied by automated **STROBE-Equity (2025)** methodological notes.
  - Three built-in benchmark datasets (`load_survey_mch`, `load_who_disaggregated`, `load_district_mortality`).
