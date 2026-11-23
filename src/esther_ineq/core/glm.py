"""Survey-weighted Generalized Linear Model (IRLS + Step-Halving) & Sandwich/IF Engine.

Supports Gaussian (`identity`, `log`), Binomial (`logit`, `probit`, `identity`, `log`),
Poisson (`log`, `identity`), and Negative Binomial (`log`) with exact observation-level
parameter Influence Functions matching R `survey::svyglm` and Stata `svy: glm`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import linalg, special, stats


@dataclass
class SurveyGLMResult:
    """Fitted survey-weighted GLM result with observation-level influence functions."""

    params: np.ndarray
    cov_params: np.ndarray
    se: np.ndarray
    linear_predictor: np.ndarray
    fitted_values: np.ndarray
    dmu_deta: np.ndarray
    param_if: np.ndarray  # shape (n, p): observation-level IF so Var_svy(beta) = Var_svy(mean(IF))
    bread: np.ndarray  # (X' diag(w * W) X)^{-1} * W_sum
    family: str
    link: str
    converged: bool
    iterations: int
    n_obs: int
    sum_weights: float

    def predict_mean(self, X_new: np.ndarray) -> np.ndarray:
        eta = X_new @ self.params
        mu, _, _ = _inv_link_and_derivs(eta, self.link)
        return mu

    def predict_dmu_deta(self, X_new: np.ndarray) -> np.ndarray:
        eta = X_new @ self.params
        _, dmu_deta, _ = _inv_link_and_derivs(eta, self.link)
        return dmu_deta


def _inv_link_and_derivs(eta: np.ndarray, link: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(mu, dmu_deta, deta_dmu)` safely clipped for numerical stability."""
    eps = 1e-10
    if link == "identity":
        mu = eta.copy()
        dmu = np.ones_like(eta)
        return mu, dmu, dmu
    if link == "log":
        eta_c = np.clip(eta, -35.0, 35.0)
        mu = np.exp(eta_c)
        dmu = mu
        deta = 1.0 / np.maximum(mu, eps)
        return mu, dmu, deta
    if link == "logit":
        eta_c = np.clip(eta, -35.0, 35.0)
        mu = special.expit(eta_c)
        mu_c = np.clip(mu, eps, 1.0 - eps)
        dmu = mu_c * (1.0 - mu_c)
        deta = 1.0 / dmu
        return mu, dmu, deta
    if link == "probit":
        eta_c = np.clip(eta, -8.0, 8.0)
        mu = special.ndtr(eta_c)
        dmu = np.maximum(stats.norm.pdf(eta_c), eps)
        deta = 1.0 / dmu
        return mu, dmu, deta
    raise ValueError(f"Unsupported GLM link `{link}`.")


def _link_from_mu(mu: np.ndarray, link: str) -> np.ndarray:
    eps = 1e-6
    if link == "identity":
        return mu.copy()
    if link == "log":
        return np.log(np.maximum(mu, eps))
    if link == "logit":
        m = np.clip(mu, eps, 1.0 - eps)
        return special.logit(m)
    if link == "probit":
        m = np.clip(mu, eps, 1.0 - eps)
        return special.ndtri(m)
    raise ValueError(f"Unsupported GLM link `{link}`.")


def _variance_fn(mu: np.ndarray, family: str, alpha: float = 1.0) -> np.ndarray:
    eps = 1e-8
    if family == "gaussian":
        return np.ones_like(mu)
    if family == "binomial":
        m = np.clip(mu, eps, 1.0 - eps)
        return m * (1.0 - m)
    if family == "poisson":
        return np.maximum(mu, eps)
    if family == "negbin":
        m = np.maximum(mu, eps)
        return m + alpha * (m**2)
    raise ValueError(f"Unsupported GLM family `{family}`.")


def _deviance(y: np.ndarray, mu: np.ndarray, w: np.ndarray, family: str, alpha: float = 1.0) -> float:
    eps = 1e-10
    if family == "gaussian":
        return float(np.sum(w * (y - mu) ** 2))
    if family == "binomial":
        m = np.clip(mu, eps, 1.0 - eps)
        y_c = np.clip(y, 0.0, 1.0)
        t1 = np.where(y_c > 0, y_c * np.log(np.maximum(y_c, eps) / m), 0.0)
        t2 = np.where(y_c < 1, (1.0 - y_c) * np.log(np.maximum(1.0 - y_c, eps) / (1.0 - m)), 0.0)
        return float(2.0 * np.sum(w * (t1 + t2)))
    if family == "poisson":
        m = np.maximum(mu, eps)
        t1 = np.where(y > 0, y * np.log(np.maximum(y, eps) / m), 0.0)
        return float(2.0 * np.sum(w * (t1 - (y - m))))
    if family == "negbin":
        m = np.maximum(mu, eps)
        inv_a = 1.0 / max(alpha, eps)
        t1 = np.where(y > 0, y * np.log(np.maximum(y, eps) / m), 0.0)
        t2 = (y + inv_a) * np.log((y + inv_a) / (m + inv_a))
        return float(2.0 * np.sum(w * (t1 - t2)))
    raise ValueError(f"Unsupported GLM family `{family}`.")


def _check_domain_valid(mu: np.ndarray, family: str) -> bool:
    if not np.all(np.isfinite(mu)):
        return False
    if family == "binomial":
        return bool(np.all((mu > 1e-9) & (mu < 1.0 - 1e-9)))
    if family in {"poisson", "negbin"}:
        return bool(np.all(mu > 1e-10))
    return True


def fit_survey_glm(
    y: np.ndarray,
    X: np.ndarray,
    weights: np.ndarray | None = None,
    family: str = "gaussian",
    link: str | None = None,
    alpha: float = 1.0,
    max_iter: int = 100,
    tol: float = 1e-9,
    vcov_fn: Any | None = None,
) -> SurveyGLMResult:
    """Fit a weighted GLM via IRLS with domain step-halving and compute parameter IFs.

    Parameters
    ----------
    y : np.ndarray, shape (n,)
        Outcome vector.
    X : np.ndarray, shape (n, p)
        Design matrix.
    weights : np.ndarray, optional
        Sampling / analytical weights (normalized internally to preserve exact invariance).
    family : {"gaussian", "binomial", "poisson", "negbin"}
        Exponential dispersion family.
    link : {"identity", "logit", "probit", "log"}, optional
        Link function; defaults to canonical link (`identity` for gaussian, `logit` for binomial,
        `log` for poisson/negbin).
    vcov_fn : callable, optional
        Survey variance kernel accepting observation-level IF matrix `(n, p)` and returning `(p, p)`
        covariance matrix. If None, uses weighted Huber-White HC1 sandwich covariance.
    """
    fam = family.lower().strip()
    default_links = {
        "gaussian": "identity",
        "binomial": "logit",
        "poisson": "log",
        "negbin": "log",
    }
    if fam not in default_links:
        raise ValueError(f"Unknown GLM family `{family}`.")
    lnk = (link or default_links[fam]).lower().strip()

    y_arr = np.asarray(y, dtype=np.float64)
    X_mat = np.asarray(X, dtype=np.float64)
    n, p = X_mat.shape
    if weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if np.any(w < 0) or np.sum(w) <= 0:
            raise ValueError("Weights must be non-negative with positive sum.")

    w_sum = float(np.sum(w))
    w_norm = w / w_sum  # sums to 1

    # Fast exact path for Gaussian + Identity (WLS)
    if fam == "gaussian" and lnk == "identity":
        sqrt_w = np.sqrt(w_norm)
        Xw = X_mat * sqrt_w[:, None]
        yw = y_arr * sqrt_w
        beta, _, _, _ = linalg.lstsq(Xw, yw)
        eta = X_mat @ beta
        mu = eta.copy()
        dmu_deta = np.ones(n, dtype=np.float64)
        xtwx = X_mat.T @ (X_mat * w_norm[:, None])
        bread = linalg.pinvh(xtwx)
        resid = y_arr - mu
        # IF_i for WLS: (X' w_norm X)^{-1} x_i resid_i
        param_if = (X_mat * resid[:, None]) @ bread.T
        cov_params = _compute_glm_vcov(param_if, w, n, p, vcov_fn)
        return SurveyGLMResult(
            params=beta,
            cov_params=cov_params,
            se=np.sqrt(np.maximum(np.diag(cov_params), 0.0)),
            linear_predictor=eta,
            fitted_values=mu,
            dmu_deta=dmu_deta,
            param_if=param_if,
            bread=bread,
            family=fam,
            link=lnk,
            converged=True,
            iterations=1,
            n_obs=n,
            sum_weights=w_sum,
        )

    # Starting values
    y_mean = float(np.sum(w_norm * y_arr))
    if fam == "binomial":
        mu = np.clip(0.5 * (y_arr + np.clip(y_mean, 0.05, 0.95)), 0.02, 0.98)
        if lnk in {"identity", "log"}:
            # Start safely at constant weighted mean so non-canonical links begin strictly feasible
            mu = np.full(n, np.clip(y_mean, 0.01, 0.99), dtype=np.float64)
    elif fam in {"poisson", "negbin"}:
        mu = np.maximum(0.5 * (y_arr + max(y_mean, 0.1)), 0.05)
        if lnk == "identity":
            mu = np.full(n, max(y_mean, 0.05), dtype=np.float64)
    else:
        mu = np.where(y_arr > 0, y_arr, max(y_mean, 0.1))

    eta = _link_from_mu(mu, lnk)
    # Initial WLS projection to get starting beta0
    _, dmu_deta, deta_dmu = _inv_link_and_derivs(eta, lnk)
    var_mu = _variance_fn(mu, fam, alpha)
    irl_w = w_norm * (dmu_deta**2) / np.maximum(var_mu, 1e-10)
    z = eta + (y_arr - mu) * deta_dmu
    sqrt_iw = np.sqrt(np.maximum(irl_w, 1e-14))
    beta, _, _, _ = linalg.lstsq(X_mat * sqrt_iw[:, None], z * sqrt_iw)

    # Ensure initial beta yields valid domain (critical for binomial identity / log!)
    eta = X_mat @ beta
    mu, dmu_deta, deta_dmu = _inv_link_and_derivs(eta, lnk)
    if not _check_domain_valid(mu, fam):
        beta = np.zeros(p, dtype=np.float64)
        beta[0] = float(_link_from_mu(np.array([max(min(y_mean, 0.99), 0.01) if fam == "binomial" else max(y_mean, 0.05)]), lnk)[0])
        eta = X_mat @ beta
        mu, dmu_deta, deta_dmu = _inv_link_and_derivs(eta, lnk)

    dev_old = _deviance(y_arr, mu, w_norm, fam, alpha)
    converged = False
    it = 0

    for it in range(1, max_iter + 1):
        var_mu = _variance_fn(mu, fam, alpha)
        irl_w = w_norm * (dmu_deta**2) / np.maximum(var_mu, 1e-12)
        z = eta + (y_arr - mu) * deta_dmu
        sqrt_iw = np.sqrt(np.maximum(irl_w, 1e-15))
        beta_cand, _, _, _ = linalg.lstsq(X_mat * sqrt_iw[:, None], z * sqrt_iw)

        step = 1.0
        delta = beta_cand - beta
        accepted = False
        for _ in range(25):
            beta_try = beta + step * delta
            eta_try = X_mat @ beta_try
            mu_try, dmu_try, deta_try = _inv_link_and_derivs(eta_try, lnk)
            if _check_domain_valid(mu_try, fam):
                dev_try = _deviance(y_arr, mu_try, w_norm, fam, alpha)
                if np.isfinite(dev_try) and (dev_try <= dev_old + 1e-7 * (abs(dev_old) + 1.0) or step < 1e-4):
                    beta = beta_try
                    eta = eta_try
                    mu = mu_try
                    dmu_deta = dmu_try
                    deta_dmu = deta_try
                    accepted = True
                    break
            step *= 0.5

        if not accepted:
            break

        rel_change = abs(dev_try - dev_old) / (0.1 + abs(dev_old))
        param_change = float(np.max(np.abs(step * delta) / (1.0 + np.abs(beta))))
        dev_old = dev_try
        if rel_change < tol and param_change < np.sqrt(tol):
            converged = True
            break

    var_mu = _variance_fn(mu, fam, alpha)
    working_w = (dmu_deta**2) / np.maximum(var_mu, 1e-12)
    xtwx = X_mat.T @ (X_mat * (w_norm * working_w)[:, None])
    bread = linalg.pinvh(xtwx)

    # Unweighted score per unit weight: u_i = (y_i - mu_i) * (dmu/deta_i) / V(mu_i) * x_i
    score_factor = (y_arr - mu) * dmu_deta / np.maximum(var_mu, 1e-12)
    param_if = (X_mat * score_factor[:, None]) @ bread.T

    cov_params = _compute_glm_vcov(param_if, w, n, p, vcov_fn)

    return SurveyGLMResult(
        params=beta,
        cov_params=cov_params,
        se=np.sqrt(np.maximum(np.diag(cov_params), 0.0)),
        linear_predictor=eta,
        fitted_values=mu,
        dmu_deta=dmu_deta,
        param_if=param_if,
        bread=bread,
        family=fam,
        link=lnk,
        converged=converged,
        iterations=it,
        n_obs=n,
        sum_weights=w_sum,
    )


def _compute_glm_vcov(
    param_if: np.ndarray,
    w: np.ndarray,
    n: int,
    p: int,
    vcov_fn: Any | None,
) -> np.ndarray:
    """Compute covariance matrix of GLM parameters via survey IF kernel or HC1 sandwich."""
    if vcov_fn is not None:
        return np.asarray(vcov_fn(param_if), dtype=np.float64)

    # Default weighted Huber-White HC1 sandwich (matches Stata `glm ... [pw=w], vce(robust)`)
    w_norm = w / np.sum(w)
    df_scale = n / max(n - p, 1)
    weighted_if = param_if * w_norm[:, None]
    return df_scale * (weighted_if.T @ weighted_if)
