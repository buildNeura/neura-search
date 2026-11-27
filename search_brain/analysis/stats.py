"""
Analysis Workbench — statistics & inference primitives in pure numpy (no scipy/sklearn in the image).

Three layers, kept deliberately separate:

  • Layer 1 — distribution tail functions (the ONLY numerically fussy code). Hand-rolled to ~1e-7
    relative accuracy, which is ample for p-values and confidence intervals at Workbench N
    (tens–low-thousands). Every signature is kept identical to its scipy analogue so that, IF an
    extreme-tail case ever forces it, one can `pip install scipy>=1.11`, re-implement ONLY this layer
    as thin wrappers over scipy.special (betainc/gammainc/erf) + scipy.stats, and NO caller changes.
    Do not sprinkle scipy anywhere else.

  • Layer 2 — hypothesis tests. Each returns a plain, self-annotating dict (statistic, df, p, effect
    size, CI). Degenerate / underpowered inputs return {"available": False, "reason": ...}.

  • Layer 3 — models (OLS / logistic / causal / trend / forecast). All linear algebra via numpy
    (lstsq / pinv / svd), matching ml.py's house style. Same degeneracy contract.

Used by analysis/dataset.py's inference widgets. Off the retrieval hot path by construction.
"""
from __future__ import annotations

import math

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Layer 1 — distribution tail functions (the isolated scipy-swap surface)
# ─────────────────────────────────────────────────────────────────────────────

_LANCZOS = [
    676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012,
    9.9843695780195716e-6, 1.5056327351493116e-7,
]


def _gammaln(x: float) -> float:
    """log Γ(x) via Lanczos (g=7). Reflection handles x < 0.5."""
    x = float(x)
    if x < 0.5:
        return math.log(math.pi / math.sin(math.pi * x)) - _gammaln(1.0 - x)
    x -= 1.0
    a = 0.99999999999980993
    t = x + 7.0 + 0.5
    for i, c in enumerate(_LANCZOS):
        a += c / (x + i + 1.0)
    return 0.5 * math.log(2.0 * math.pi) + (x + 0.5) * math.log(t) - t + math.log(a)


def _erf(x: float) -> float:
    """Abramowitz & Stegun 7.1.26 rational approximation (|err| < 1.5e-7)."""
    t = 1.0 / (1.0 + 0.3275911 * abs(x))
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
               - 0.284496736) * t + 0.254829592) * t * math.exp(-x * x)
    return math.copysign(y, x)


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + _erf(float(z) / math.sqrt(2.0)))


def norm_sf(z: float) -> float:
    return 1.0 - norm_cdf(z)


def norm_ppf(p: float) -> float:
    """Inverse standard-normal CDF (Acklam's rational approximation)."""
    p = float(p)
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)


def _betacf(a: float, b: float, x: float, itmax: int = 300, eps: float = 3e-12) -> float:
    """Continued fraction for the incomplete beta (Lentz's method, Numerical Recipes)."""
    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b) ∈ [0, 1]."""
    x = float(x)
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = _gammaln(a + b) - _gammaln(a) - _gammaln(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def gammainc(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x) ∈ [0, 1] (series + continued fraction)."""
    a = float(a)
    x = float(x)
    if x <= 0.0:
        return 0.0
    if x < a + 1.0:
        ap = a
        s = 1.0 / a
        term = s
        for _ in range(300):
            ap += 1.0
            term *= x / ap
            s += term
            if abs(term) < abs(s) * 1e-14:
                break
        return s * math.exp(-x + a * math.log(x) - _gammaln(a))
    b = x + 1.0 - a
    c = 1e30
    d = 1.0 / b
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-14:
            break
    q = math.exp(-x + a * math.log(x) - _gammaln(a)) * h
    return 1.0 - q


def t_sf(t: float, df: float) -> float:
    """One-sided survival P(T > t) for Student-t with df degrees of freedom."""
    t = float(t)
    df = float(df)
    if df <= 0:
        return float("nan")
    x = df / (df + t * t)
    half = 0.5 * betainc(df / 2.0, 0.5, x)   # = 0.5 * P(|T| > |t|)
    return half if t > 0 else 1.0 - half


def t_two_p(t: float, df: float) -> float:
    """Two-tailed p-value P(|T| >= |t|)."""
    if df <= 0:
        return float("nan")
    x = df / (df + float(t) * float(t))
    return float(betainc(df / 2.0, 0.5, x))


def f_sf(f: float, d1: float, d2: float) -> float:
    """Upper tail P(F > f) for an F distribution with (d1, d2) df."""
    f = float(f)
    if f <= 0 or d1 <= 0 or d2 <= 0:
        return 1.0 if f <= 0 else float("nan")
    x = d2 / (d2 + d1 * f)
    return float(betainc(d2 / 2.0, d1 / 2.0, x))


def chi2_sf(x: float, df: float) -> float:
    """Upper tail P(X > x) for chi-square with df degrees of freedom."""
    x = float(x)
    if x <= 0:
        return 1.0
    return 1.0 - gammainc(df / 2.0, x / 2.0)


def t_ppf(p: float, df: float) -> float:
    """Inverse Student-t CDF via bisection on the CDF (for CI half-widths)."""
    p = float(p)
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    if abs(p - 0.5) < 1e-12:
        return 0.0
    lo, hi = -1000.0, 1000.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        cdf = 1.0 - t_sf(mid, df)
        if cdf < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-10:
            break
    return 0.5 * (lo + hi)


# ─────────────────────────────────────────────────────────────────────────────
# Layer 2 — hypothesis tests
# ─────────────────────────────────────────────────────────────────────────────

def _r(x, nd=4):
    try:
        v = float(x)
        return round(v, nd) if math.isfinite(v) else None
    except Exception:
        return None


def _mag_d(d: float) -> str:
    d = abs(d)
    return "large" if d >= 0.8 else "medium" if d >= 0.5 else "small" if d >= 0.2 else "negligible"


def _mag_eta(e: float) -> str:
    return "large" if e >= 0.14 else "medium" if e >= 0.06 else "small" if e >= 0.01 else "negligible"


def _mag_v(v: float) -> str:
    return "large" if v >= 0.5 else "medium" if v >= 0.3 else "small" if v >= 0.1 else "negligible"


def ttest_welch(a, b) -> dict:
    """Welch's two-sample t-test (unequal variances) + Cohen's d + 95% CI of the mean difference."""
    a = np.asarray([v for v in a if v is not None], dtype=float)
    b = np.asarray([v for v in b if v is not None], dtype=float)
    na, nb = a.size, b.size
    if na < 2 or nb < 2:
        return {"available": False, "reason": "need ≥2 observations per group"}
    ma, mb = float(a.mean()), float(b.mean())
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    se = math.sqrt(va / na + vb / nb)
    if se == 0:
        return {"available": False, "reason": "zero variance in both groups"}
    t = (ma - mb) / se
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    p = t_two_p(t, df)
    sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2)) if na + nb > 2 else 0.0
    d = (ma - mb) / sp if sp > 0 else 0.0
    tc = t_ppf(0.975, df)
    return {
        "available": True, "n_a": na, "n_b": nb, "mean_a": _r(ma), "mean_b": _r(mb),
        "diff": _r(ma - mb), "se": _r(se), "t": _r(t), "df": _r(df), "p": _r(p, 6),
        "cohens_d": _r(d), "ci_lo": _r((ma - mb) - tc * se), "ci_hi": _r((ma - mb) + tc * se),
    }


def anova_oneway(groups: dict) -> dict:
    """One-way ANOVA F-test with p-value, η² and ω² effect sizes. `groups`: name -> sequence."""
    clean = {k: np.asarray([v for v in vals if v is not None], dtype=float)
             for k, vals in groups.items()}
    clean = {k: v for k, v in clean.items() if v.size >= 1}
    names = list(clean.keys())
    k = len(names)
    N = int(sum(v.size for v in clean.values()))
    if k < 2 or N <= k:
        return {"available": False, "reason": "need ≥2 groups and N > groups"}
    grand = float(np.concatenate(list(clean.values())).mean())
    ssb = sum(v.size * (float(v.mean()) - grand) ** 2 for v in clean.values())
    ssw = sum(float(((v - v.mean()) ** 2).sum()) for v in clean.values())
    dfb, dfw = k - 1, N - k
    msw = ssw / dfw if dfw > 0 else 0.0
    f = (ssb / dfb) / (msw + 1e-12)
    p = f_sf(f, dfb, dfw)
    sst = ssb + ssw
    eta2 = ssb / sst if sst > 0 else 0.0
    omega2 = (ssb - dfb * msw) / (sst + msw) if (sst + msw) > 0 else 0.0
    grp = [{"name": n, "n": int(clean[n].size), "mean": _r(float(clean[n].mean())),
            "sd": _r(float(clean[n].std(ddof=1))) if clean[n].size > 1 else 0.0}
           for n in names]
    return {"available": True, "f": _r(f), "df_b": dfb, "df_w": dfw, "p": _r(p, 6),
            "eta_sq": _r(eta2), "omega_sq": _r(max(0.0, omega2)), "grand_mean": _r(grand),
            "groups": grp}


def chi2_independence(table) -> dict:
    """Pearson chi-square test of independence on a contingency table + Cramér's V."""
    O = np.asarray(table, dtype=float)
    if O.ndim != 2 or O.shape[0] < 2 or O.shape[1] < 2:
        return {"available": False, "reason": "need a ≥2×2 contingency table"}
    N = float(O.sum())
    if N <= 0:
        return {"available": False, "reason": "empty table"}
    rs, cs = O.sum(1), O.sum(0)
    E = np.outer(rs, cs) / N
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = float(np.where(E > 0, (O - E) ** 2 / E, 0.0).sum())
    r, c = O.shape
    df = (r - 1) * (c - 1)
    p = chi2_sf(chi2, df)
    v = math.sqrt(chi2 / (N * min(r - 1, c - 1))) if N > 0 else 0.0
    return {"available": True, "chi2": _r(chi2), "df": df, "p": _r(p, 6), "cramers_v": _r(v),
            "n": int(N), "expected": [[_r(x) for x in row] for row in E],
            "residuals": [[_r((O[i, j] - E[i, j]) / math.sqrt(E[i, j])) if E[i, j] > 0 else 0.0
                           for j in range(c)] for i in range(r)],
            "low_expected": bool((E < 5).any())}


def pearson(x, y) -> dict:
    """Pearson correlation with a t-test p-value and Fisher-z 95% CI."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = x.size
    if n < 3 or x.std() == 0 or y.std() == 0:
        return {"available": False, "reason": "need ≥3 points with variance in both"}
    r = float(np.corrcoef(x, y)[0, 1])
    r = max(-0.999999, min(0.999999, r))
    t = r * math.sqrt((n - 2) / (1.0 - r * r))
    p = t_two_p(t, n - 2)
    z = 0.5 * math.log((1 + r) / (1 - r))
    sez = 1.0 / math.sqrt(n - 3) if n > 3 else 0.0
    lo, hi = z - 1.959964 * sez, z + 1.959964 * sez
    return {"available": True, "r": _r(r), "n": n, "t": _r(t), "p": _r(p, 6),
            "ci_lo": _r(math.tanh(lo)), "ci_hi": _r(math.tanh(hi))}


def spearman(x, y) -> dict:
    """Spearman rank correlation (Pearson on ranks)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 3:
        return {"available": False, "reason": "need ≥3 points"}
    rx = _rankdata(x)
    ry = _rankdata(y)
    res = pearson(rx, ry)
    if not res.get("available"):
        return res
    return {"available": True, "rho": res["r"], "n": res["n"], "p": res["p"]}


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average ranks (ties averaged), like scipy.stats.rankdata."""
    a = np.asarray(a, dtype=float)
    order = a.argsort()
    ranks = np.empty(a.size, dtype=float)
    ranks[order] = np.arange(1, a.size + 1, dtype=float)
    # average ties
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(counts.size)
    np.add.at(sums, inv, ranks)
    avg = sums / counts
    return avg[inv]


def partial_corr(x, y, Z) -> dict:
    """Partial correlation of x, y controlling for covariates Z (residualize both on [1, Z])."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    Z = np.asarray(Z, dtype=float)
    if Z.ndim == 1:
        Z = Z[:, None]
    n = x.size
    p = Z.shape[1]
    if n < p + 3:
        return {"available": False, "reason": "too few points for the number of controls"}
    A = np.column_stack([np.ones(n), Z])
    try:
        bx, *_ = np.linalg.lstsq(A, x, rcond=None)
        by, *_ = np.linalg.lstsq(A, y, rcond=None)
    except Exception:
        return {"available": False, "reason": "singular control matrix"}
    ex, ey = x - A @ bx, y - A @ by
    if ex.std() == 0 or ey.std() == 0:
        return {"available": False, "reason": "no residual variance"}
    r = float(np.corrcoef(ex, ey)[0, 1])
    r = max(-0.999999, min(0.999999, r))
    df = n - 2 - p
    t = r * math.sqrt(df / (1.0 - r * r)) if df > 0 else 0.0
    return {"available": True, "r": _r(r), "n": n, "df": df, "p": _r(t_two_p(t, df), 6)}


def proportion_ztest(k1: int, n1: int, k2: int, n2: int) -> dict:
    """Two-proportion pooled z-test + 95% CI of the difference (unpooled se)."""
    if n1 <= 0 or n2 <= 0:
        return {"available": False, "reason": "empty group"}
    p1, p2 = k1 / n1, k2 / n2
    pp = (k1 + k2) / (n1 + n2)
    se_pool = math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    if se_pool == 0:
        return {"available": False, "reason": "degenerate proportions"}
    z = (p1 - p2) / se_pool
    p = 2.0 * norm_sf(abs(z))
    se_un = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return {"available": True, "p1": _r(p1), "p2": _r(p2), "diff": _r(p1 - p2), "z": _r(z),
            "p": _r(p, 6), "ci_lo": _r((p1 - p2) - 1.959964 * se_un),
            "ci_hi": _r((p1 - p2) + 1.959964 * se_un)}


def bh_fdr(pvals: list) -> list:
    """Benjamini-Hochberg FDR-adjusted q-values (same order as input)."""
    p = np.asarray([1.0 if v is None else float(v) for v in pvals], dtype=float)
    m = p.size
    if m == 0:
        return []
    order = p.argsort()
    ranked = p[order]
    q = ranked * m / (np.arange(1, m + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(m)
    out[order] = q
    return [_r(v, 6) for v in out]


def bonferroni(pvals: list) -> list:
    m = len([v for v in pvals if v is not None]) or 1
    return [None if v is None else _r(min(1.0, float(v) * m), 6) for v in pvals]


def stars(p) -> str:
    if p is None:
        return ""
    p = float(p)
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


# ─────────────────────────────────────────────────────────────────────────────
# Layer 3 — models (regression, causal, trend/forecast)
# ─────────────────────────────────────────────────────────────────────────────

def design_matrix(cols: dict, categoricals: dict | None = None, *,
                  intercept: bool = True, standardize: bool = False) -> tuple:
    """Build a numeric design matrix. `cols`: name -> 1-D array (numeric). `categoricals`: name ->
    list of string labels (one-hot, drop-first). Returns (X, colnames, means, sds)."""
    categoricals = categoricals or {}
    n = None
    parts, names = [], []
    if intercept:
        # placeholder; added after we know n
        pass
    for nm, arr in cols.items():
        a = np.asarray(arr, dtype=float)
        n = a.size if n is None else n
        parts.append(a.reshape(-1, 1))
        names.append(nm)
    for nm, labels in categoricals.items():
        labels = list(labels)
        n = len(labels) if n is None else n
        levels = sorted(set(labels))[1:]  # drop-first
        for lv in levels:
            parts.append(np.asarray([1.0 if x == lv else 0.0 for x in labels]).reshape(-1, 1))
            names.append(f"{nm}={lv}")
    if n is None or not parts:
        return np.empty((0, 0)), [], np.array([]), np.array([])
    X = np.hstack(parts)
    means = X.mean(0)
    sds = X.std(0)
    if standardize:
        safe = np.where(sds > 0, sds, 1.0)
        X = (X - means) / safe
    if intercept:
        X = np.column_stack([np.ones(X.shape[0]), X])
        names = ["intercept"] + names
    return X, names, means, sds


def ols(y, X, colnames: list) -> dict:
    """Ordinary least squares with per-coefficient se/t/p/95%CI, R², adj-R², and overall F-test."""
    y = np.asarray(y, dtype=float).ravel()
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    if n < k + 2:
        return {"available": False, "reason": f"need n ≥ predictors+2 (n={n}, k={k})"}
    XtX = X.T @ X
    try:
        XtXi = np.linalg.pinv(XtX)
    except Exception:
        return {"available": False, "reason": "singular design matrix"}
    beta = XtXi @ (X.T @ y)
    fitted = X @ beta
    resid = y - fitted
    dof = n - k
    rss = float(resid @ resid)
    sigma2 = rss / dof if dof > 0 else 0.0
    se = np.sqrt(np.clip(np.diag(XtXi) * sigma2, 0, None))
    tv = np.divide(beta, se, out=np.zeros_like(beta), where=se > 0)
    tc = t_ppf(0.975, dof)
    tss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - rss / tss if tss > 0 else 0.0
    p_pred = k - 1  # excluding intercept
    adj = 1.0 - (1.0 - r2) * (n - 1) / (n - k) if n > k else 0.0
    f = (r2 / p_pred) / ((1 - r2) / (n - k)) if p_pred > 0 and r2 < 1 and n > k else 0.0
    f_p = f_sf(f, p_pred, n - k) if p_pred > 0 else None
    coefs = []
    for i, nm in enumerate(colnames):
        p_i = t_two_p(tv[i], dof)
        coefs.append({"name": nm, "coef": _r(beta[i]), "se": _r(se[i]), "stat": _r(tv[i]),
                      "stat_name": "t", "p": _r(p_i, 6), "sig": stars(p_i),
                      "ci_lo": _r(beta[i] - tc * se[i]), "ci_hi": _r(beta[i] + tc * se[i])})
    cond = float(np.linalg.cond(XtX)) if XtX.size else 0.0
    return {"available": True, "kind": "ols", "n": n, "k": k, "coefficients": coefs,
            "fit": {"r2": _r(r2), "adj_r2": _r(adj), "f": _r(f), "f_p": _r(f_p, 6)},
            "fitted": [_r(v) for v in fitted], "actual": [_r(v) for v in y],
            "sigma2": _r(sigma2), "condition_number": _r(cond)}


def logistic(y, X, colnames: list, max_iter: int = 50) -> dict:
    """Binary logistic regression via IRLS Newton-Raphson. se from the inverse Hessian; McFadden R²,
    accuracy, AUC. Flags quasi-separation instead of returning NaN standard errors."""
    y = np.asarray(y, dtype=float).ravel()
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    classes = np.unique(y)
    if classes.size != 2:
        return {"available": False, "reason": "outcome must have exactly 2 classes"}
    if n < 20:
        return {"available": False, "reason": "logistic needs n ≥ 20"}
    y = (y == classes.max()).astype(float)
    beta = np.zeros(k)
    separated = False
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        mu = 1.0 / (1.0 + np.exp(-eta))
        W = np.clip(mu * (1 - mu), 1e-6, None)
        grad = X.T @ (y - mu)
        H = (X * W[:, None]).T @ X
        try:
            step = np.linalg.solve(H + 1e-8 * np.eye(k), grad)
        except Exception:
            separated = True
            break
        beta = beta + step
        if np.max(np.abs(step)) < 1e-8:
            break
        if np.max(np.abs(beta)) > 1e3:
            separated = True
            break
    eta = np.clip(X @ beta, -30, 30)
    mu = 1.0 / (1.0 + np.exp(-eta))
    W = np.clip(mu * (1 - mu), 1e-6, None)
    try:
        cov = np.linalg.pinv((X * W[:, None]).T @ X)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except Exception:
        se = np.full(k, np.nan)
        separated = True
    zv = np.divide(beta, se, out=np.zeros_like(beta), where=se > 0)
    eps = 1e-9
    loglik = float((y * np.log(mu + eps) + (1 - y) * np.log(1 - mu + eps)).sum())
    pbar = y.mean()
    null_ll = float((y * math.log(pbar + eps) + (1 - y) * math.log(1 - pbar + eps)).sum())
    mcf = 1.0 - loglik / null_ll if null_ll != 0 else 0.0
    pred = (mu >= 0.5).astype(float)
    acc = float((pred == y).mean())
    auc = _auc(y, mu)
    coefs = []
    for i, nm in enumerate(colnames):
        p_i = 2.0 * norm_sf(abs(zv[i])) if se[i] > 0 and math.isfinite(se[i]) else None
        coefs.append({"name": nm, "coef": _r(beta[i]),
                      "se": _r(se[i]) if math.isfinite(se[i]) else None,
                      "stat": _r(zv[i]), "stat_name": "z", "p": _r(p_i, 6),
                      "sig": stars(p_i),
                      "ci_lo": _r(beta[i] - 1.959964 * se[i]) if math.isfinite(se[i]) else None,
                      "ci_hi": _r(beta[i] + 1.959964 * se[i]) if math.isfinite(se[i]) else None})
    return {"available": True, "kind": "logistic", "n": n, "k": k, "coefficients": coefs,
            "fit": {"mcfadden_r2": _r(mcf), "accuracy": _r(acc), "auc": _r(auc),
                    "loglik": _r(loglik), "null_loglik": _r(null_ll)},
            "fitted": [_r(v) for v in mu], "actual": [_r(v) for v in y],
            "positive_class": str(classes.max()), "separated": bool(separated)}


def _auc(y: np.ndarray, score: np.ndarray) -> float:
    """AUROC via the rank-sum (Mann-Whitney) identity."""
    y = np.asarray(y)
    pos = score[y == 1]
    neg = score[y == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    ranks = _rankdata(score)
    r_pos = ranks[y == 1].sum()
    auc = (r_pos - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size)
    return float(auc)


def propensity(treat, X) -> dict:
    """Propensity scores = fitted probabilities of a logistic treatment model."""
    res = logistic(treat, X, [f"x{i}" for i in range(np.asarray(X).shape[1])])
    if not res.get("available"):
        return res
    return {"available": True, "ps": [v for v in res["fitted"]], "separated": res["separated"]}


def smd(Xcols: dict, treat) -> list:
    """Standardized mean differences per covariate between treated / control (love-plot input)."""
    t = np.asarray(treat, dtype=float)
    out = []
    for nm, arr in Xcols.items():
        a = np.asarray(arr, dtype=float)
        xt, xc = a[t == 1], a[t == 0]
        if xt.size < 1 or xc.size < 1:
            continue
        pooled = math.sqrt((xt.var() + xc.var()) / 2.0)
        d = (xt.mean() - xc.mean()) / pooled if pooled > 0 else 0.0
        out.append({"covariate": nm, "smd_before": _r(abs(d))})
    return out


def ipw_att(y, treat, ps) -> dict:
    """Inverse-probability-weighted ATT estimate (weights: treated=1, control=ps/(1-ps))."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(treat, dtype=float)
    ps = np.clip(np.asarray(ps, dtype=float), 1e-3, 1 - 1e-3)
    nt = int((t == 1).sum())
    nc = int((t == 0).sum())
    if nt < 10 or nc < 10:
        return {"available": False, "reason": "need ≥10 in each treatment arm"}
    w = np.where(t == 1, 1.0, ps / (1.0 - ps))
    mt = np.average(y[t == 1], weights=w[t == 1]) if w[t == 1].sum() > 0 else 0.0
    mc = np.average(y[t == 0], weights=w[t == 0]) if w[t == 0].sum() > 0 else 0.0
    att = float(mt - mc)
    # se via weighted variance (approximate)
    vt = np.average((y[t == 1] - mt) ** 2, weights=w[t == 1]) / max(nt, 1)
    vc = np.average((y[t == 0] - mc) ** 2, weights=w[t == 0]) / max(nc, 1)
    se = math.sqrt(max(vt + vc, 0.0))
    ess_t = float(w[t == 1].sum() ** 2 / (w[t == 1] ** 2).sum()) if (w[t == 1] ** 2).sum() > 0 else 0
    ess_c = float(w[t == 0].sum() ** 2 / (w[t == 0] ** 2).sum()) if (w[t == 0] ** 2).sum() > 0 else 0
    return {"available": True, "att": _r(att), "se": _r(se), "n_t": nt, "n_c": nc,
            "ci_lo": _r(att - 1.959964 * se), "ci_hi": _r(att + 1.959964 * se),
            "ess_t": _r(ess_t), "ess_c": _r(ess_c)}


def nn_match_att(y, treat, ps, caliper: float | None = None, max_n: int = 2000) -> dict:
    """1:1 nearest-propensity matching ATT with an optional caliper (bounded O(n²), n ≤ max_n)."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(treat, dtype=float)
    ps = np.asarray(ps, dtype=float)
    if t.size > max_n:
        return {"available": False, "reason": f"matching capped at {max_n} rows"}
    ti = np.where(t == 1)[0]
    ci = np.where(t == 0)[0]
    if ti.size < 10 or ci.size < 10:
        return {"available": False, "reason": "need ≥10 in each treatment arm"}
    if caliper is None:
        caliper = 0.2 * float(np.std(ps)) or 0.05
    diffs = []
    for i in ti:
        d = np.abs(ps[ci] - ps[i])
        j = int(d.argmin())
        if d[j] <= caliper:
            diffs.append(y[i] - y[ci[j]])
    if len(diffs) < 5:
        return {"available": False, "reason": "too few matches within caliper"}
    diffs = np.asarray(diffs)
    att = float(diffs.mean())
    se = float(diffs.std(ddof=1) / math.sqrt(diffs.size)) if diffs.size > 1 else 0.0
    return {"available": True, "att": _r(att), "se": _r(se), "n_pairs": diffs.size,
            "ci_lo": _r(att - 1.959964 * se), "ci_hi": _r(att + 1.959964 * se),
            "caliper": _r(caliper)}


def did(pre_t, post_t, pre_c, post_c, pre_slopes=None) -> dict:
    """2×2 difference-in-differences. Groups are sequences of per-period values; the estimate is
    (post_t̄ − pre_t̄) − (post_c̄ − pre_c̄). Optional pre-period slopes feed a parallel-trends check."""
    def m(a):
        a = np.asarray([v for v in a if v is not None], dtype=float)
        return float(a.mean()) if a.size else 0.0, a
    mpt, apt = m(pre_t)
    mqt, aqt = m(post_t)
    mpc, apc = m(pre_c)
    mqc, aqc = m(post_c)
    if min(apt.size, aqt.size, apc.size, aqc.size) < 1:
        return {"available": False, "reason": "each cell needs ≥1 period"}
    est = (mqt - mpt) - (mqc - mpc)
    # crude se from the four cell variances / sizes
    def v(a):
        return (a.var(ddof=1) / a.size) if a.size > 1 else 0.0
    se = math.sqrt(v(apt) + v(aqt) + v(apc) + v(aqc))
    out = {"available": True, "estimate": _r(est), "se": _r(se),
           "ci_lo": _r(est - 1.959964 * se), "ci_hi": _r(est + 1.959964 * se)}
    if pre_slopes and len(pre_slopes) == 2:
        st, sc = pre_slopes
        out["pre_slope_t"] = _r(st)
        out["pre_slope_c"] = _r(sc)
        # heuristic parallel-trends flag: slopes similar in sign/magnitude
        denom = max(abs(st), abs(sc), 1e-9)
        out["parallel_trends_ok"] = bool(abs(st - sc) / denom < 0.5)
    return out


def theil_sen(x, y) -> dict:
    """Robust Theil-Sen slope (median of pairwise slopes) + a 95% CI on the slope."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    if n < 3:
        return {"available": False, "reason": "need ≥3 points"}
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            if x[j] != x[i]:
                slopes.append((y[j] - y[i]) / (x[j] - x[i]))
    if not slopes:
        return {"available": False, "reason": "no distinct x values"}
    slopes = np.sort(np.asarray(slopes))
    slope = float(np.median(slopes))
    intercept = float(np.median(y - slope * x))
    lo_i = max(0, int(0.025 * slopes.size))
    hi_i = min(slopes.size - 1, int(0.975 * slopes.size))
    return {"available": True, "slope": _r(slope), "intercept": _r(intercept),
            "slope_lo": _r(float(slopes[lo_i])), "slope_hi": _r(float(slopes[hi_i]))}


def holt(series, horizon: int = 3, alpha: float = 0.5, beta: float = 0.3) -> dict:
    """Holt double-exponential smoothing; forecast + prediction interval (residual sd · √h)."""
    s = np.asarray([v for v in series if v is not None], dtype=float)
    if s.size < 4:
        return {"available": False, "reason": "need ≥4 points to forecast"}
    level = s[0]
    trend = s[1] - s[0]
    fitted = [level]
    for t in range(1, s.size):
        last = level
        level = alpha * s[t] + (1 - alpha) * (level + trend)
        trend = beta * (level - last) + (1 - beta) * trend
        fitted.append(level)
    resid = s - np.asarray(fitted)
    sigma = float(resid.std(ddof=1)) if s.size > 1 else 0.0
    fc = []
    for h in range(1, int(horizon) + 1):
        val = level + h * trend
        band = 1.959964 * sigma * math.sqrt(h)
        fc.append({"h": h, "value": _r(val), "lo": _r(val - band), "hi": _r(val + band)})
    return {"available": True, "level": _r(level), "trend": _r(trend),
            "fitted": [_r(v) for v in fitted], "forecast": fc, "sigma": _r(sigma)}
