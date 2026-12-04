from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

Z = 1.959963984540054


class NotEstimable(ValueError):
    pass


@dataclass
class Fit:
    model_id: str
    riskset_id: str
    beta: pd.Series
    cov: pd.DataFrame
    n: int
    events: int
    person_years: float
    terms: list
    ties: str
    dropped: list = field(default_factory=list)

    def contrast(self, coef: dict) -> tuple[float, float]:
        c = pd.Series(0.0, index=self.beta.index)
        for k, v in coef.items():
            c[k] = v
        return float(c @ self.beta), float(c @ self.cov @ c)

    def wald(self, term: str) -> dict:
        b, v = self.contrast({term: 1})
        return wald(b, math.sqrt(v))


class FitLog:
    def __init__(self):
        self.rows: list[dict] = []
        self.qa: list[dict] = []

    def add(self, f: Fit, warning: str = "") -> None:
        self.rows.append({"model_id": f.model_id, "riskset_id": f.riskset_id, "n": f.n,
                          "events": f.events, "person_years": round(f.person_years, 1),
                          "ties": f.ties, "terms": " + ".join(f.terms),
                          "dropped_constant": " + ".join(f.dropped), "warning": warning})

    def fail(self, model_id: str, riskset_id: str, n: int, events: int, reason: str) -> None:
        self.rows.append({"model_id": model_id, "riskset_id": riskset_id, "n": n, "events": events,
                          "person_years": None, "ties": None, "terms": None,
                          "dropped_constant": None, "warning": "NOT ESTIMABLE: " + reason})

    def check_information(self, model_id: str, se: float, events: int, enabled: bool = True) -> None:
        if not enabled or events <= 0:
            return
        bound = 2 / math.sqrt(events)
        self.qa.append({"check": "se_ge_2_over_sqrt_D", "model_id": model_id, "events": events,
                        "se_log": se, "bound": bound, "ok": bool(se >= bound * (1 - 1e-9))})


def wald(b: float, se: float) -> dict:
    p = math.erfc(abs(b / se) / math.sqrt(2)) if se > 0 else float("nan")
    return {"hr": math.exp(b), "lcl": math.exp(b - Z * se), "ucl": math.exp(b + Z * se),
            "p": p, "log_hr": b, "se_log": se}


def fit_cox(d: pd.DataFrame, terms: list[str], *, model_id: str, riskset_id: str,
            ties: str = "efron", log: FitLog | None = None,
            drop_constant: tuple = (), weights: str | None = None) -> Fit:
    terms = list(dict.fromkeys(terms))
    cols = ["time", "event", *terms] + ([weights] if weights else [])
    x = d[cols]
    if x.isna().any().any():
        raise NotEstimable(f"{model_id}: missing values in the risk set")
    if len(x) == 0 or not x.time.gt(0).all():
        raise NotEstimable(f"{model_id}: empty risk set or non-positive follow-up")
    events = int(x.event.sum())
    if events == 0:
        raise NotEstimable(f"{model_id}: no events")
    const = [t for t in terms if x[t].nunique() <= 1]
    bad = [t for t in const if t not in drop_constant]
    if bad:
        raise NotEstimable(f"{model_id}: constant term(s) {bad}")
    use = [t for t in terms if t not in const]
    x = x[["time", "event", *use] + ([weights] if weights else [])].astype(float)
    def classify(caught) -> tuple[bool, list[str]]:
        failed, names = False, []
        for w in caught:
            name = w.category.__name__
            if "Convergence" in name or issubclass(w.category, RuntimeWarning):
                msg = str(w.message).lower()
                if "failed to converge" in msg or "did not converge" in msg:
                    failed = True
                    name += "(not converged)"
                elif "low variance" in msg:
                    name += "(low variance)"
                names.append(name)
        return failed, names

    notes: list[str] = []
    if ties == "efron":
        from lifelines import CoxPHFitter
        from lifelines.exceptions import ConvergenceError
        kw = {"weights_col": weights, "robust": True} if weights else {}
        f = None
        for attempt, opts in enumerate(({}, {"step_size": 0.1, "max_steps": 500})):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    f = CoxPHFitter().fit(x, "time", "event", fit_options=opts or None, **kw)
                    failed, names = classify(caught)
                except (ConvergenceError, np.linalg.LinAlgError):
                    failed, names = True, ["ConvergenceError"]
            notes += names
            if not failed:
                if attempt:
                    notes.append("converged_with_small_steps")
                break
        else:
            raise NotEstimable(f"{model_id}: did not converge (" + ";".join(dict.fromkeys(notes)) + ")")
        beta, cov = f.params_.copy(), f.variance_matrix_.copy()
    elif ties == "breslow":
        if weights:
            raise ValueError("weighted Breslow fits are not used")
        from statsmodels.duration.hazard_regression import PHReg
        sd = x[use].std(ddof=0).to_numpy()
        z = (x[use] - x[use].mean()) / sd
        for attempt, opts in enumerate(({}, {"method": "bfgs", "maxiter": 2000})):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                r = PHReg(x.time, z, status=x.event, ties="breslow").fit(disp=False, **opts)
            failed, names = classify(caught)
            notes += names
            if not failed and np.isfinite(np.asarray(r.params)).all() \
                    and np.isfinite(np.asarray(r.cov_params())).all():
                if attempt:
                    notes.append("converged_with_bfgs")
                break
        else:
            raise NotEstimable(f"{model_id}: did not converge (" + ";".join(dict.fromkeys(notes)) + ")")
        beta = pd.Series(np.asarray(r.params) / sd, index=use)
        cov = pd.DataFrame(np.asarray(r.cov_params()) / np.outer(sd, sd), index=use, columns=use)
    else:
        raise ValueError("ties must be 'efron' or 'breslow'")
    warn = ";".join(dict.fromkeys(notes))
    if not np.isfinite(beta.to_numpy()).all() or not np.isfinite(cov.to_numpy()).all():
        raise NotEstimable(f"{model_id}: non-finite estimates")
    fit = Fit(model_id, riskset_id, beta, cov, len(x), events, float(x.time.sum() / 12), use,
              ties, const)
    if log is not None:
        log.add(fit, warn)
    return fit


def iv_pool(parts: list[tuple[float, float, int, int]]) -> tuple[float, float, int, int]:
    b = np.array([p[0] for p in parts], float)
    v = np.array([p[1] for p in parts], float)
    w = 1 / v
    return (float((b * w).sum() / w.sum()), float(1 / w.sum()),
            int(sum(p[2] for p in parts)), int(sum(p[3] for p in parts)))


def person_years(d: pd.DataFrame) -> float:
    return float(d.time.sum() / 12)
