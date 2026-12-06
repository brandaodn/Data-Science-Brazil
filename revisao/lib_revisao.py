"""Additional analyses requested in the referee report (items 1, 3, 4, 6, 7).

Loads the notebook's own functions (via base.py) and adds:
- interval regression with analytic gradient and UF-clustered sandwich SEs
- year-by-year and pooled tests of the region x arrangement interaction
- region x year fixed effects (robustness to regional price differences)
- detailed composition/returns decomposition, with UF cluster bootstrap
- RTO logit restricted to non-on-site workers
- minimum detectable effects for the two-proportion tests
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Interval regression with analytic score
# ---------------------------------------------------------------------------
def _bounds(lo, hi):
    loglo = np.where(lo <= 0, -np.inf, np.log(np.maximum(lo, 1e-9)))
    loghi = np.where(np.isinf(hi), np.inf, np.log(hi))
    return loglo, loghi


def _obs_terms(params, X, loglo, loghi):
    k = X.shape[1]
    beta, s = params[:k], np.exp(params[k])
    mu = X @ beta
    zh = np.where(np.isinf(loghi), np.inf, (loghi - mu) / s)
    zl = np.where(np.isneginf(loglo), -np.inf, (loglo - mu) / s)
    P = np.clip(norm.cdf(zh) - norm.cdf(zl), 1e-300, 1.0)
    ph = np.where(np.isinf(zh), 0.0, norm.pdf(np.where(np.isinf(zh), 0, zh)))
    pl = np.where(np.isinf(zl), 0.0, norm.pdf(np.where(np.isinf(zl), 0, zl)))
    zhph = np.where(np.isinf(zh), 0.0, np.where(np.isinf(zh), 0, zh) * ph)
    zlpl = np.where(np.isinf(zl), 0.0, np.where(np.isinf(zl), 0, zl) * pl)
    # d logP / d beta = -(ph - pl)/(s P) * x ;  d logP / d log s = -(zh ph - zl pl)/P
    g_mu = -(ph - pl) / (s * P)
    g_ls = -(zhph - zlpl) / P
    return P, g_mu, g_ls


def negll_and_grad(params, X, loglo, loghi):
    P, g_mu, g_ls = _obs_terms(params, X, loglo, loghi)
    f = -np.sum(np.log(P))
    g = -np.concatenate([X.T @ g_mu, [g_ls.sum()]])
    return f, g


def scores(params, X, loglo, loghi):
    _, g_mu, g_ls = _obs_terms(params, X, loglo, loghi)
    return np.column_stack([X * g_mu[:, None], g_ls])


def fit_interval(X, lo, hi, p0=None, hessian=True):
    Xv = np.asarray(X, float)
    loglo, loghi = _bounds(np.asarray(lo, float), np.asarray(hi, float))
    if p0 is None:
        p0 = np.zeros(Xv.shape[1] + 1)
        mid = np.where(np.isinf(hi), lo, (lo + hi) / 2)
        p0[0] = np.log(np.median(mid[mid > 0]))
        p0[-1] = np.log(0.5)
    res = minimize(negll_and_grad, p0, args=(Xv, loglo, loghi), jac=True,
                   method="L-BFGS-B", options={"maxiter": 10000, "maxfun": 50000})
    out = {"params": res.x, "beta": res.x[:-1], "sigma": float(np.exp(res.x[-1])),
           "loglik": -res.fun, "converged": bool(res.success), "n": len(Xv),
           "names": list(X.columns)}
    if hessian:
        k = len(res.x)
        H = np.zeros((k, k))
        eps = 1e-6
        for j in range(k):
            e = np.zeros(k); e[j] = eps
            H[:, j] = (negll_and_grad(res.x + e, Xv, loglo, loghi)[1]
                       - negll_and_grad(res.x - e, Xv, loglo, loghi)[1]) / (2 * eps)
        H = (H + H.T) / 2
        out["H"] = H
        out["Hinv"] = np.linalg.inv(H)
        out["X"], out["loglo"], out["loghi"] = Xv, loglo, loghi
    return out


def cluster_vcov(fit, groups):
    S = scores(fit["params"], fit["X"], fit["loglo"], fit["loghi"])
    g = pd.Series(np.asarray(groups)).astype(str).to_numpy()
    G = len(np.unique(g))
    Sg = pd.DataFrame(S).groupby(g).sum().to_numpy()
    meat = Sg.T @ Sg
    n, k = fit["X"].shape[0], len(fit["params"])
    c = G / (G - 1) * (n - 1) / (n - k)
    return c * fit["Hinv"] @ meat @ fit["Hinv"], G


def coef_table(fit, groups=None, terms=None):
    se_mle = np.sqrt(np.diag(fit["Hinv"]))[:-1]
    tab = pd.DataFrame({"term": fit["names"], "coef": fit["beta"], "se_mle": se_mle})
    if groups is not None:
        V, G = cluster_vcov(fit, groups)
        tab["se_cl"] = np.sqrt(np.diag(V))[:-1]
        tab["p_cl"] = 2 * (1 - norm.cdf(np.abs(tab.coef / tab.se_cl)))
        tab.attrs["G"] = G
    tab["p_mle"] = 2 * (1 - norm.cdf(np.abs(tab.coef / tab.se_mle)))
    tab["effect_pct"] = (np.exp(tab.coef) - 1) * 100
    if terms is not None:
        tab = tab[tab.term.isin(terms)]
    return tab


def lincom(fit, V, weights: dict):
    """Linear combination of coefficients with variance V (params incl. log sigma)."""
    w = np.zeros(len(fit["params"]))
    for name, val in weights.items():
        w[fit["names"].index(name)] = val
    est = float(w @ fit["params"])
    se = float(np.sqrt(w @ V @ w))
    return est, se


# ---------------------------------------------------------------------------
# Minimum detectable effect for a two-proportion test
# ---------------------------------------------------------------------------
def mde_two_prop(p, n1, n2, alpha=0.05, power=0.80):
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return (norm.ppf(1 - alpha / 2) + norm.ppf(power)) * se
