from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .models import Z, Fit

TERMS = ["X", "urban", "X_urban"]


def reri_delta(beta: np.ndarray, cov: np.ndarray) -> dict:
    b1, b2, b3 = map(float, beta)
    h10, h01, h11 = math.exp(b1), math.exp(b2), math.exp(b1 + b2 + b3)
    reri = h11 - h10 - h01 + 1
    g = np.array([h11 - h10, h11 - h01, h11])
    se_r = math.sqrt(float(g @ cov @ g))
    ap = reri / h11
    g_ap = np.array([(h01 - 1) / h11, (h10 - 1) / h11, (h10 + h01 - 1) / h11])
    se_ap = math.sqrt(float(g_ap @ cov @ g_ap))
    return {"HR10": h10, "HR01": h01, "HR11": h11, "RERI": reri, "RERI_se": se_r,
            "RERI_lcl": reri - Z * se_r, "RERI_ucl": reri + Z * se_r,
            "AP": ap, "AP_se": se_ap, "AP_lcl": ap - Z * se_ap, "AP_ucl": ap + Z * se_ap}


def summarize(fit: Fit) -> dict:
    b = fit.beta[TERMS].to_numpy()
    v = fit.cov.loc[TERMS, TERMS].to_numpy()
    out = {"n": fit.n, "events": fit.events}
    out.update(reri_delta(b, v))
    se3 = math.sqrt(v[2, 2])
    out.update({"b_interaction": b[2], "se_interaction": se3,
                "HR_ratio": math.exp(b[2]), "HR_ratio_lcl": math.exp(b[2] - Z * se3),
                "HR_ratio_ucl": math.exp(b[2] + Z * se3),
                "p_multiplicative": math.erfc(abs(b[2] / se3) / math.sqrt(2))})
    for name, idx in (("HR10", [0]), ("HR01", [1]), ("HR11", [0, 1, 2])):
        c = np.zeros(3)
        c[idx] = 1
        lb, var = float(c @ b), float(c @ v @ c)
        out[name + "_lcl"] = math.exp(lb - Z * math.sqrt(var))
        out[name + "_ucl"] = math.exp(lb + Z * math.sqrt(var))
    for name, c in (("urban_Q5vsQ1", [1, 0, 1]), ("rural_Q5vsQ1", [1, 0, 0])):
        c = np.asarray(c, float)
        lb, var = float(c @ b), float(c @ v @ c)
        out[name] = math.exp(lb)
        out[name + "_lcl"] = math.exp(lb - Z * math.sqrt(var))
        out[name + "_ucl"] = math.exp(lb + Z * math.sqrt(var))
    return out


def design(binary: pd.DataFrame, rural: str, cohort_terms: bool) -> tuple[pd.DataFrame, list[str]]:
    d = binary.copy()
    if rural == "nc_only":
        d = d.loc[~(d.cohort.eq("AS") & d.urban.eq(0))]
        ind = ["c_AS"]
    else:
        ind = ["c_AS", "c_NC"]
    d["X_urban"] = d.X * d.urban
    return d, (ind if cohort_terms else [])
