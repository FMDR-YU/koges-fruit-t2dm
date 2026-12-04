from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import exposure as X
from . import interaction as INT
from .models import FitLog, NotEstimable, Z, fit_cox, iv_pool, wald


def timing_aggregate(frames: dict, sid: str) -> pd.DataFrame:
    rows = []
    for c, d in frames.items():
        s = d.loc[d.in_cc & d.event.eq(1)]
        rel = s.time - s.t_b
        rows.append({"scenario": sid, "cohort": c, "cc_n": int(d.in_cc.sum()), "cc_events": len(s),
                     "events_before_ffq_b": int(rel.lt(0).sum()),
                     "events_at_ffq_b_exam": int(rel.eq(0).sum()),
                     "events_after_ffq_b": int(rel.gt(0).sum()),
                     "events_ffq_b_date_unavailable": int(rel.isna().sum()),
                     "events_known_dx_or_treatment": int(s.first_event_known.sum()),
                     "events_laboratory_only": int((~s.first_event_known.astype(bool)).sum()),
                     "cc_person_years_after_ffq_b": float(
                         (d.loc[d.in_cc].time - d.loc[d.in_cc].t_b).clip(lower=0).sum() / 12)})
    return pd.DataFrame(rows)


def time_updated(frames: dict, cov: list[str], settings: dict, sid: str, log: FitLog) -> pd.DataFrame:
    from statsmodels.duration.hazard_regression import PHReg
    rows = []
    for c, d in frames.items():
        cc = d.loc[d.in_cc]
        after = int((cc.time - cc.t_b).gt(0).sum())
        ev_after = int(((cc.time - cc.t_b).gt(0) & cc.event.eq(1)).sum())
        if c == "CT" or ev_after == 0:
            rows.append({"scenario": sid, "cohort": c, "estimable": False,
                         "note": f"not estimable: {ev_after} complete-case events after the FFQ B "
                                 f"examination ({after} participants with follow-up after it)",
                         "n": len(cc), "events": int(cc.event.sum())})
            continue
        per = X.exposure_units(settings)
        cuts = X.percentile_cuts(d.exposure, per)
        if not X.assign_quintiles(d.exposure, cuts, per).eq(d.q).all():
            raise RuntimeError(f"S11 {c}: cut points do not reproduce the primary quintiles")
        tb = cc.t_b.where(cc.t_b.gt(0))
        split = tb.notna() & cc.time.gt(tb)
        first = pd.DataFrame({"start": 0.0, "stop": cc.time.where(~split, tb),
                              "event": cc.event.where(~split, 0), "expo": cc.ffq_a})
        second = pd.DataFrame({"start": tb[split] + 0.5, "stop": cc.time[split],
                               "event": cc.event[split], "expo": cc.exposure[split]})
        long = pd.concat([first, second]).join(cc[cov])
        long["qtv"] = X.assign_quintiles(long.expo, cuts, per)
        if long.qtv.isna().any() or not long.start.lt(long.stop).all():
            raise RuntimeError(f"S11 {c}: invalid split intervals")
        for k in range(2, 6):
            long[f"q{k}"] = long.qtv.eq(k).astype(float)
        terms = [f"q{k}" for k in range(2, 6)] + cov
        r = PHReg(long.stop, long[terms].astype(float), status=long.event, entry=long.start,
                  ties=settings["models.ties"]).fit(disp=False)
        b = pd.Series(r.params, index=terms)
        se = pd.Series(r.bse, index=terms)
        w = wald(float(b["q5"]), float(se["q5"]))
        log.rows.append({"model_id": f"{sid}.time_updated.{c}", "riskset_id": f"{sid}.{c}.in_cc.split",
                         "n": len(cc), "events": int(cc.event.sum()), "person_years": float(cc.time.sum() / 12),
                         "ties": settings["models.ties"], "terms": " + ".join(terms),
                         "dropped_constant": "", "warning": ""})
        rows.append({"scenario": sid, "cohort": c, "estimable": True, "note": "",
                     "n": len(cc), "events": int(cc.event.sum()), "intervals": len(long),
                     "events_before_ffq_b_month": int((cc.event.eq(1) & cc.time.lt(tb)).sum()),
                     "events_in_ffq_b_month": int((cc.event.eq(1) & cc.time.eq(tb)).sum()),
                     "events_after_ffq_b_month": int((cc.event.eq(1) & split).sum()),
                     "events_ffq_b_date_unavailable": int((cc.event.eq(1) & tb.isna()).sum()),
                     **{k: w[k] for k in ("hr", "lcl", "ucl", "p", "se_log")}})
    out = pd.DataFrame(rows)
    est = out.loc[out.estimable.eq(True)] if "estimable" in out else out.iloc[0:0]
    if len(est) == 2:
        b, v, n, e = iv_pool([(math.log(r.hr), r.se_log ** 2, r.n, r.events) for r in est.itertuples()])
        w = wald(b, math.sqrt(v))
        out = pd.concat([out, pd.DataFrame([{"scenario": sid, "cohort": "AS+NC (IV)", "estimable": True,
                                             "note": "", "n": n, "events": e,
                                             **{k: w[k] for k in ("hr", "lcl", "ucl", "p", "se_log")}}])])
    return out


def _per_serving(f, term):
    r = f.wald(term)
    return {k: r[k] for k in ("hr", "lcl", "ucl", "p", "se_log")}


KJFM_FLAGS = [("gestational_diabetes", "kjfm_gdm"), ("chronic_kidney_disease", "kjfm_ckd"),
              ("liver_disease", "kjfm_liver"), ("cancer_under_treatment", "kjfm_cancer_tx"),
              ("energy_lt500_or_gt4000", "kjfm_energy_out"), ("weight_change_gt20pct", "kjfm_weight_change")]


def kjfm_bridge(ct: pd.DataFrame, cov: list[str], settings: dict, sid: str, log: FitLog) -> pd.DataFrame:
    from .exposure import FRUIT_NAMES
    names = FRUIT_NAMES
    ties = settings["models.ties"]
    d = ct.loc[ct.in_cc].copy()
    item_cols = []
    for n in names:
        d["k_" + n] = d[["itA_" + n, "itB_" + n]].mean(axis=1)
        item_cols.append("k_" + n)
    d = d.loc[d[item_cols].notna().all(axis=1)]
    d["total12"] = d[item_cols].sum(axis=1)
    rows = []

    def run(s, panel):
        rs = f"{sid}.CT.kjfm.{panel}"
        specs = [("A_total_alone", ["total12"], "total12"),
                 ("B_total_plus_11_items_tomato_omitted", ["total12"] + item_cols[:-1], "total12"),
                 ("C_12_items_no_total", item_cols, item_cols[-1])]
        for name, terms, show in specs:
            mid = f"{sid}.kjfm.{panel}.{name}"
            try:
                f = fit_cox(s, terms + cov, model_id=mid, riskset_id=rs, ties=ties, log=log)
            except NotEstimable as e:
                log.fail(mid, rs, len(s), int(s.event.sum()), str(e))
                continue
            rows.append({"scenario": sid, "analysis": "bridging to KJFM 2024 report", "panel": panel,
                         "model": name, "reported_term": show.replace("k_", ""), "unit": "per serving/week",
                         "n": f.n, "events": f.events, **_per_serving(f, show)})

    run(d, "1_present_complete_cases")
    rows.append({"scenario": sid, "analysis": "bridging to KJFM 2024 report",
                 "panel": "1_present_complete_cases", "model": "sample",
                 "reported_term": "total12 mean / sd", "n": len(d), "events": int(d.event.sum()),
                 "hr": float(d.total12.mean()), "lcl": float(d.total12.std())})
    excl = pd.Series(False, index=d.index)
    for label, col in KJFM_FLAGS:
        flag = d[col].fillna(False).astype(bool)
        excl |= flag
        rows.append({"scenario": sid, "analysis": "bridging to KJFM 2024 report",
                     "panel": "2_kjfm_exclusions", "model": "exclusion_count",
                     "reported_term": label, "n": int(flag.sum())})
    rows.append({"scenario": sid, "analysis": "bridging to KJFM 2024 report", "panel": "2_kjfm_exclusions",
                 "model": "exclusion_count", "reported_term": "any", "n": int(excl.sum())})
    run(d.loc[~excl], "2_kjfm_exclusions")
    return pd.DataFrame(rows)


def missing_analyses(a: pd.DataFrame, cov: list[str], settings: dict, sid: str, m: int, seed: int,
                     log: FitLog) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from . import missing as M
    rows, weights, balance = [], [], []
    q = [f"q{k}" for k in range(2, 6)]
    for c in ("CT", "AS", "NC"):
        d = a.loc[a.cohort.eq(c) & a.followed].copy()
        for k in range(2, 6):
            d[f"q{k}"] = d.q.eq(k).astype(float)
        fixed: list = []
        aux = ["urban"] if c == "AS" else []
        cc = d.loc[d[cov].notna().all(axis=1)]
        try:
            f = fit_cox(cc, q + cov, model_id=f"{sid}.missing.{c}.cc", riskset_id=f"{sid}.{c}.in_cc",
                        ties="efron", log=log)
            r = f.wald("q5")
            rows.append({"scenario": sid, "cohort": c, "method": "complete_case", "n": f.n,
                         "events": f.events, **{k: r[k] for k in ("hr", "lcl", "ucl", "p")}})
        except NotEstimable as e:
            log.fail(f"{sid}.missing.{c}.cc", "", len(cc), int(cc.event.sum()), str(e))
        out, info = M.mi_cox(d, time="time", event="event", exposure=q, covariates=cov,
                             fixed=fixed, auxiliary=aux, m=m, seed=seed)
        r = out.set_index("term").loc["q5"]
        rows.append({"scenario": sid, "cohort": c, "method": f"multiple_imputation_m{m}",
                     "n": info["n"], "events": info["events"], "hr": r.hr, "lcl": r.lcl, "ucl": r.ucl,
                     "p": r.p, "fmi": r.fmi, "complete_cases": info["complete_cases"]})
        sel = ["age", "male", *q, *aux]
        sel = [s for s in sel if d[s].notna().all()]
        out, info = M.ipw_cc_cox(d, time="time", event="event", exposure=q, covariates=cov,
                                 selection=sel)
        r = out.set_index("term").loc["q5"]
        rows.append({"scenario": sid, "cohort": c, "method": "ipw_complete_case", "n": info["complete_cases"],
                     "events": info["events_cc"], "hr": r.hr, "lcl": r.lcl, "ucl": r.ucl, "p": r.p})
        weights.append({"scenario": sid, "cohort": c, "method": "ipw_complete_case",
                        "target": "analytic participants with follow-up", **info["weights"]})
        bq = d.loc[d.q.isin([1, 5])].assign(X=lambda z: z.q.eq(5).astype(float))
        out, info, bal = M.iptw_cox(bq, time="time", event="event", treatment="X", covariates=cov)
        r = out.iloc[0]
        rows.append({"scenario": sid, "cohort": c, "method": "iptw_q5_vs_q1_marginal",
                     "n": info["n"], "events": info["events"], "hr": r.hr, "lcl": r.lcl,
                     "ucl": r.ucl, "p": r.p})
        weights.append({"scenario": sid, "cohort": c, "method": "iptw_q5_vs_q1",
                        "target": "complete-case Q1 and Q5", **info["weights"],
                        "max_abs_smd_unweighted": info["max_abs_smd_unweighted"],
                        "max_abs_smd_weighted": info["max_abs_smd_weighted"]})
        bal = bal.reset_index().rename(columns={"index": "covariate"})
        bal.insert(0, "cohort", c)
        balance.append(bal)

    b = a.loc[a.followed & a.q.isin([1, 5])].copy()
    b["X"] = b.q.eq(5).astype(float)
    d, ind = INT.design(b, settings["geo.rural"], settings["models.cohort_terms"])

    def reri(beta, covm):
        t = INT.TERMS
        rr = INT.reri_delta(beta[t].to_numpy(), covm.loc[t, t].to_numpy())
        return {"RERI": (rr["RERI"], rr["RERI_se"] ** 2), "AP": (rr["AP"], rr["AP_se"] ** 2),
                "log_HR_ratio": (float(beta["X_urban"]), float(covm.loc["X_urban", "X_urban"]))}

    out, info = M.mi_cox(d, time="time", event="event", exposure=INT.TERMS, covariates=cov,
                         fixed=ind, m=m, seed=seed, derived=reri)
    der = info["derived"].set_index("term")
    lr = der.loc["log_HR_ratio"]
    from scipy import stats
    rows.append({"scenario": sid, "cohort": "Pooled interaction", "method": f"multiple_imputation_m{m}",
                 "n": info["n"], "events": info["events"],
                 "hr": math.exp(lr.estimate), "lcl": math.exp(lr.lcl), "ucl": math.exp(lr.ucl),
                 "p": float(2 * stats.t.sf(abs(lr.estimate / lr.se), lr.dof)),
                 "reri": der.loc["RERI", "estimate"], "reri_lcl": der.loc["RERI", "lcl"],
                 "reri_ucl": der.loc["RERI", "ucl"], "ap": der.loc["AP", "estimate"],
                 "complete_cases": info["complete_cases"]})
    return pd.DataFrame(rows), pd.DataFrame(weights), pd.concat(balance, ignore_index=True)
