from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy import stats

__all__ = ["nelson_aalen_hazard", "rubin_pool", "mi_cox", "ipw_cc_cox", "iptw_cox"]


def nelson_aalen_hazard(time: pd.Series, event: pd.Series) -> pd.Series:
    t = pd.Series(time, dtype=float)
    e = pd.Series(event, dtype=float)
    order = np.sort(t.unique())
    d = e.groupby(t).sum().reindex(order, fill_value=0.0)
    at_risk = pd.Series(np.arange(len(t), 0, -1, dtype=float), index=np.sort(t.values))
    n = at_risk.groupby(level=0).max().reindex(order)
    h = (d / n).cumsum()
    return pd.Series(h.reindex(t.values).values, index=t.index, name="na_hazard")


def _unique(*groups) -> list[str]:
    return list(dict.fromkeys(c for g in groups for c in g))


def _design(df: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    parts = [df[numeric].astype(float)]
    for c in categorical:
        parts.append(pd.get_dummies(df[c].round().astype("Int64"), prefix=c, drop_first=True, dtype=float))
    return pd.concat(parts, axis=1)


def _cox(x: pd.DataFrame, time: pd.Series, event: pd.Series, *, weights=None, robust=False):
    data = x.copy()
    data["_t"], data["_e"] = time.values, event.values
    kw = {}
    if weights is not None:
        data["_w"] = np.asarray(weights, dtype=float)
        kw = {"weights_col": "_w", "robust": robust}
    f = CoxPHFitter().fit(data, "_t", "_e", **kw)
    return f.params_, f.variance_matrix_


def _hr_table(est: pd.Series, se: pd.Series, terms: list[str], dof: pd.Series | None = None) -> pd.DataFrame:
    e = est[terms].to_numpy(float)
    s = se[terms].to_numpy(float)
    z = e / s
    if dof is None:
        crit = np.full(len(terms), stats.norm.ppf(0.975))
        p = 2 * stats.norm.sf(np.abs(z))
    else:
        df_ = dof[terms].to_numpy(float)
        crit = stats.t.ppf(0.975, df_)
        p = 2 * stats.t.sf(np.abs(z), df_)
    return pd.DataFrame({"term": terms, "hr": np.exp(e), "lcl": np.exp(e - crit * s),
                         "ucl": np.exp(e + crit * s), "p": p, "log_hr": e, "se": s})


def _truncate(w: pd.Series, lo=0.01, hi=0.99) -> pd.Series:
    a, b = w.quantile([lo, hi])
    return w.clip(a, b)


def _weight_summary(w: pd.Series) -> dict:
    return {"n": int(w.size), "mean": float(w.mean()), "min": float(w.min()),
            "max": float(w.max()), "ess": float(w.sum() ** 2 / (w ** 2).sum())}


def rubin_pool(coefs: list[pd.Series], variances: list[pd.Series]) -> pd.DataFrame:
    q = pd.concat(coefs, axis=1)
    u = pd.concat(variances, axis=1)
    m = q.shape[1]
    qbar, ubar = q.mean(axis=1), u.mean(axis=1)
    b = q.var(axis=1, ddof=1)
    t = ubar + (1 + 1 / m) * b
    r = ((1 + 1 / m) * b / ubar).replace(0, 1e-12)
    dof = (m - 1) * (1 + 1 / r) ** 2
    fmi = (r + 2 / (dof + 3)) / (r + 1)
    return pd.DataFrame({"est": qbar, "se": np.sqrt(t), "dof": dof, "fmi": fmi})


def mi_cox(df: pd.DataFrame, *, time: str, event: str, exposure: list[str],
           covariates: list[str], categorical: list[str] = (), fixed: list[str] = (),
           auxiliary: list[str] = (), m: int = 20, burn_in: int = 10, between: int = 5,
           seed: int = 2026, derived=None):
    from statsmodels.imputation.mice import MICEData

    categorical = list(categorical)
    base = df[_unique([time, event], exposure, fixed, covariates, auxiliary)].copy()
    if base[_unique([time, event], exposure, fixed)].isna().any().any():
        raise ValueError("time, event, exposure and fixed terms must be fully observed")
    base["na_hazard"] = nelson_aalen_hazard(base[time], base[event])
    imp_cols = _unique([event, "na_hazard"], exposure, fixed, covariates, auxiliary)
    safe = {c: f"v{i}" for i, c in enumerate(imp_cols)}
    back = {v: k for k, v in safe.items()}
    np.random.seed(seed)
    kw = {}
    if "rng" in inspect.signature(MICEData.__init__).parameters:
        kw["rng"] = np.random.default_rng(seed)
    mice = MICEData(base[imp_cols].astype(float).rename(columns=safe), **kw)
    mice.update_all(burn_in)
    numeric = [c for c in _unique(exposure, fixed, covariates) if c not in categorical]
    coefs, vars_, d_est, d_var = [], [], [], []
    for k in range(m):
        if k:
            mice.update_all(between)
        filled = mice.data.rename(columns=back)
        x = _design(filled, numeric, categorical)
        b, v = _cox(x, base[time], base[event])
        coefs.append(b)
        vars_.append(pd.Series(np.diag(v), index=v.index))
        if derived is not None:
            dv = derived(b, v)
            d_est.append(pd.Series({k: e for k, (e, _) in dv.items()}))
            d_var.append(pd.Series({k: s2 for k, (_, s2) in dv.items()}))
    pooled = rubin_pool(coefs, vars_)
    out = _hr_table(pooled.est, pooled.se, list(exposure), dof=pooled.dof)
    out["fmi"] = pooled.fmi[list(exposure)].values
    info = {"n": int(len(base)), "events": int(base[event].sum()), "m": m,
            "missing_by_covariate": base[list(covariates)].isna().sum().astype(int).to_dict(),
            "complete_cases": int(base[list(covariates)].notna().all(axis=1).sum())}
    if derived is not None:
        pd_ = rubin_pool(d_est, d_var)
        crit = stats.t.ppf(0.975, pd_.dof)
        info["derived"] = pd.DataFrame({"term": pd_.index, "estimate": pd_.est.values,
                                        "se": pd_.se.values, "lcl": (pd_.est - crit * pd_.se).values,
                                        "ucl": (pd_.est + crit * pd_.se).values,
                                        "dof": pd_.dof.values, "fmi": pd_.fmi.values})
    return out, info


def ipw_cc_cox(df: pd.DataFrame, *, time: str, event: str, exposure: list[str],
               covariates: list[str], selection: list[str], categorical: list[str] = (),
               fixed: list[str] = (), truncate=(0.01, 0.99)):
    import statsmodels.api as sm

    categorical = list(categorical)
    d = df[_unique([time, event], exposure, fixed, covariates, selection)].copy()
    d["na_hazard"] = nelson_aalen_hazard(d[time], d[event])
    cc = d[list(covariates)].notna().all(axis=1)
    xs = sm.add_constant(d[_unique(selection, [event, "na_hazard"])].astype(float), has_constant="add")
    if xs.isna().any().any():
        raise ValueError("selection predictors must be fully observed")
    p = sm.Logit(cc.astype(float), xs).fit(disp=False).predict(xs)
    w = (cc.mean() / p)[cc]
    w = _truncate(w, *truncate)
    numeric = [c for c in _unique(exposure, fixed, covariates) if c not in categorical]
    x = _design(d.loc[cc], numeric, categorical)
    b, v = _cox(x, d.loc[cc, time], d.loc[cc, event], weights=w, robust=True)
    out = _hr_table(b, pd.Series(np.sqrt(np.diag(v)), index=v.index), list(exposure))
    return out, {"weights": _weight_summary(w), "complete_cases": int(cc.sum()),
                 "events_cc": int(d.loc[cc, event].sum()), "n": int(len(d))}


def iptw_cox(df: pd.DataFrame, *, time: str, event: str, treatment: str,
             covariates: list[str], categorical: list[str] = (), truncate=(0.01, 0.99)):
    import statsmodels.api as sm

    categorical = list(categorical)
    d = df[_unique([time, event, treatment], covariates)].dropna().copy()
    numeric = [c for c in covariates if c not in categorical]
    x = _design(d, numeric, categorical)
    xs = sm.add_constant(x, has_constant="add")
    a = d[treatment].astype(float)
    ps = sm.Logit(a, xs).fit(disp=False).predict(xs)
    w = np.where(a == 1, a.mean() / ps, (1 - a.mean()) / (1 - ps))
    w = _truncate(pd.Series(w, index=d.index), *truncate)

    def smd(weights):
        rows = {}
        for c in x.columns:
            t1, t0 = x.loc[a == 1, c], x.loc[a == 0, c]
            w1, w0 = weights[a == 1], weights[a == 0]
            m1, m0 = np.average(t1, weights=w1), np.average(t0, weights=w0)
            v1 = np.average((t1 - m1) ** 2, weights=w1)
            v0 = np.average((t0 - m0) ** 2, weights=w0)
            rows[c] = (m1 - m0) / np.sqrt((v1 + v0) / 2) if v1 + v0 > 0 else 0.0
        return pd.Series(rows)

    balance = pd.DataFrame({"smd_unweighted": smd(pd.Series(1.0, index=d.index)),
                            "smd_weighted": smd(w)})
    b, v = _cox(pd.DataFrame({treatment: a}), d[time], d[event], weights=w, robust=True)
    out = _hr_table(b, pd.Series(np.sqrt(np.diag(v)), index=v.index), [treatment])
    return out, {"weights": _weight_summary(w), "n": int(len(d)), "events": int(d[event].sum()),
                 "max_abs_smd_unweighted": float(balance.smd_unweighted.abs().max()),
                 "max_abs_smd_weighted": float(balance.smd_weighted.abs().max())}, balance
