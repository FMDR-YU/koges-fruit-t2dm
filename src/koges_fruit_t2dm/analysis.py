from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import interaction as INT
from .exposure import exposure_units, quintile_medians, quintiles
from .models import FitLog, NotEstimable, fit_cox, iv_pool, wald

COHORTS = ["CT", "AS", "NC"]
QTERMS = [f"q{k}" for k in range(2, 6)]
SUBGROUPS = [
    ("sex", "men", lambda d: d.male.eq(1), ("male",)),
    ("sex", "women", lambda d: d.male.eq(0), ("male",)),
    ("age", "<60", lambda d: d.age.lt(60), ()),
    ("age", ">=60", lambda d: d.age.ge(60), ()),
    ("bmi", "<25", lambda d: d.bmi.lt(25), ()),
    ("bmi", ">=25", lambda d: d.bmi.ge(25), ()),
    ("hypertension", "no", lambda d: d.htn.eq(0), ("htn",)),
    ("hypertension", "yes", lambda d: d.htn.eq(1), ("htn",)),
    ("family_history_t2dm", "no", lambda d: d.family_dm.eq(0), ("family_dm",)),
    ("family_history_t2dm", "yes", lambda d: d.family_dm.eq(1), ("family_dm",)),
    ("prediabetes_ifg", "no", lambda d: d.ifg.eq(0), ("ifg",)),
    ("prediabetes_ifg", "yes", lambda d: d.ifg.eq(1), ("ifg",)),
    ("smoking", "never", lambda d: d.smoke.eq(0), ("smoke",)),
    ("smoking", "ever", lambda d: d.smoke.gt(0), ()),
]


def stratum(d: pd.DataFrame) -> pd.Series:
    s = d.cohort.copy()
    s[d.cohort.eq("AS") & d.urban.eq(1)] = "AS-Ansan"
    s[d.cohort.eq("AS") & d.urban.eq(0)] = "AS-Ansung"
    return s


def combine(frames: dict, settings: dict) -> pd.DataFrame:
    parts = []
    for c in COHORTS:
        d = frames[c].copy()
        d["c_AS"], d["c_NC"] = int(c == "AS"), int(c == "NC")
        parts.append(d)
    a = pd.concat(parts)
    a["stratum"] = stratum(a)
    a["gq"] = quintiles(a.exposure, exposure_units(settings))
    a["gscore"] = quintile_medians(a.exposure, a.gq)
    for k in range(2, 6):
        a[f"q{k}"] = a.q.eq(k).astype(int)
        a[f"gq{k}"] = a.gq.eq(k).astype(int)
    a["m1_cc"] = a.followed & a[["age", "male"]].notna().all(axis=1)
    return a


def _hr_row(**kw) -> dict:
    return kw


def table2(a: pd.DataFrame, settings: dict, cov: list[str], sid: str, log: FitLog):
    counts, rows = [], []
    m1 = list(settings["models.m1_terms"])
    ind = ["c_AS", "c_NC"] if settings["models.cohort_terms"] else []
    ties = settings["models.ties"]
    for g in COHORTS + ["Pooled"]:
        d = a if g == "Pooled" else a.loc[a.cohort.eq(g)]
        qcol, prefix, score = ("gq", "gq", "gscore") if g == "Pooled" else ("q", "q", "score")
        extra = ind if g == "Pooled" else []
        for k in range(1, 6):
            s = d.loc[d[qcol].eq(k)]
            f, cc = s.loc[s.followed], s.loc[s.in_cc]
            counts.append({"scenario": sid, "group": g, "quintile": k,
                           "analytic_n": len(s), "analytic_events": int(f.event.sum()),
                           "cc_n": len(cc), "cc_events": int(cc.event.sum()),
                           "cc_person_years": float(cc.time.sum() / 12),
                           "cc_ir_per_1000py": float(1000 * cc.event.sum() / (cc.time.sum() / 12)) if len(cc) else np.nan,
                           "exposure_median": float(s.exposure.median()) if len(s) else np.nan})
        for model, terms, sel in (("M1", m1, "m1_cc"), ("M2", cov, "in_cc")):
            data = d.loc[d[sel]]
            rs = f"{sid}.{g}.{sel}"
            qt = [f"{prefix}{k}" for k in range(2, 6)]
            try:
                fq = fit_cox(data, qt + extra + terms, model_id=f"{sid}.t2.{g}.{model}.quintiles",
                             riskset_id=rs, ties=ties, log=log)
                ft = fit_cox(data, [score] + extra + terms, model_id=f"{sid}.t2.{g}.{model}.trend",
                             riskset_id=rs, ties=ties, log=log)
            except NotEstimable as e:
                log.fail(f"{sid}.t2.{g}.{model}", rs, len(data), int(data.event.sum()), str(e))
                continue
            tr = ft.wald(score)
            rows.append({"scenario": sid, "group": g, "model": model, "quintile": 1, "hr": 1.0,
                         "lcl": np.nan, "ucl": np.nan, "p": np.nan, "n": fq.n, "events": fq.events,
                         "p_trend": tr["p"], "hr_per_serving_week": tr["hr"]})
            for k in range(2, 6):
                r = fq.wald(f"{prefix}{k}")
                rows.append({"scenario": sid, "group": g, "model": model, "quintile": k,
                             "hr": r["hr"], "lcl": r["lcl"], "ucl": r["ucl"], "p": r["p"],
                             "se_log": r["se_log"], "n": fq.n, "events": fq.events,
                             "p_trend": tr["p"], "hr_per_serving_week": tr["hr"]})
    t = pd.DataFrame(rows)
    alt = []
    m2 = t.loc[t.model.eq("M2") & t.group.isin(COHORTS) & t.quintile.eq(5)]
    if len(m2) == 3:
        b, v, n, e = iv_pool([(math.log(r.hr), r.se_log ** 2, r.n, r.events) for r in m2.itertuples()])
        alt.append({"scenario": sid, "group": "Pooled_IV_within_cohort", "model": "M2", "quintile": 5,
                    **{k: wald(b, math.sqrt(v))[k] for k in ("hr", "lcl", "ucl", "p", "se_log")},
                    "n": n, "events": e})
    return pd.DataFrame(counts), t, pd.DataFrame(alt)


def _binary(a: pd.DataFrame) -> pd.DataFrame:
    b = a.loc[a.in_cc & a.q.isin([1, 5])].copy()
    b["X"] = b.q.eq(5).astype(int)
    return b


def table3(a: pd.DataFrame, settings: dict, cov: list[str], sid: str, log: FitLog):
    b = _binary(a)
    rural = settings["geo.rural"]
    groups = {"Urban": ["CT", "AS-Ansan"],
              "Rural": ["NC"] if rural == "nc_only" else ["NC", "AS-Ansung"]}
    ties = settings["models.ties"]
    rows, comps = [], []
    sub = [("overall", "all", lambda d: pd.Series(True, index=d.index), ())] + SUBGROUPS
    for var, level, rule, drop in sub:
        s = b.loc[rule(b)]
        parts = {}
        for st in ["CT", "AS-Ansan", "NC", "AS-Ansung"]:
            d = s.loc[s.stratum.eq(st)]
            mid = f"{sid}.t3.{var}.{level}.{st}"
            n1 = int(d.X.eq(1).sum())
            try:
                f = fit_cox(d, ["X", *cov], model_id=mid, riskset_id=f"{sid}.{st}.cc_q1q5.{var}.{level}",
                            ties=ties, log=log, drop_constant=drop)
            except NotEstimable as e:
                log.fail(mid, "", len(d), int(d.event.sum()), str(e))
                comps.append({"scenario": sid, "subgroup": var, "level": level, "stratum": st,
                              "n": len(d), "events": int(d.event.sum()), "n_q5": n1,
                              "events_q5": int(d.loc[d.X.eq(1)].event.sum()), "estimable": False,
                              "note": str(e)})
                continue
            r = f.wald("X")
            log.check_information(mid, r["se_log"], f.events, settings["qa.information_bound"])
            parts[st] = (r["log_hr"], r["se_log"] ** 2, f.n, f.events)
            comps.append({"scenario": sid, "subgroup": var, "level": level, "stratum": st,
                          "n": f.n, "events": f.events, "n_q5": n1,
                          "events_q5": int(d.loc[d.X.eq(1)].event.sum()),
                          "estimable": True, **{k: r[k] for k in ("hr", "lcl", "ucl", "p", "se_log")}})
        for gname, members in groups.items():
            have = [m for m in members if m in parts]
            d = s.loc[s.stratum.isin(members)]
            row = {"scenario": sid, "subgroup": var, "level": level, "setting": gname,
                   "components": "+".join(members), "n": len(d), "events": int(d.event.sum())}
            if len(have) == len(members):
                bb, vv, n, e = iv_pool([parts[m] for m in members])
                w = wald(bb, math.sqrt(vv))
                log.check_information(f"{sid}.t3.{var}.{level}.{gname}.IV", w["se_log"], e,
                                      settings["qa.information_bound"])
                row.update({k: w[k] for k in ("hr", "lcl", "ucl", "p", "se_log")}, n=n, events=e,
                           estimable=True, note="")
            else:
                row.update(estimable=False,
                           note="not estimable: " + ",".join(m for m in members if m not in parts))
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(comps)


def interaction(a: pd.DataFrame, settings: dict, cov: list[str], sid: str, log: FitLog) -> pd.DataFrame:
    b = _binary(a)
    d, ind = INT.design(b, settings["geo.rural"], settings["models.cohort_terms"])
    mid = f"{sid}.interaction"
    try:
        f = fit_cox(d, INT.TERMS + ind + cov, model_id=mid, riskset_id=f"{sid}.pooled.cc_q1q5",
                    ties=settings["models.ties"], log=log)
    except NotEstimable as e:
        log.fail(mid, "", len(d), int(d.event.sum()), str(e))
        return pd.DataFrame()
    out = INT.summarize(f)
    cells = []
    for u in (0, 1):
        for x in (0, 1):
            s = d.loc[d.urban.eq(u) & d.X.eq(x)]
            cells.append({f"n_urban{u}_q{5 if x else 1}": len(s),
                          f"events_urban{u}_q{5 if x else 1}": int(s.event.sum())})
    for c in cells:
        out.update(c)
    out.update({"scenario": sid, "rural": settings["geo.rural"],
                "cohort_indicators": bool(ind), "ties": settings["models.ties"]})
    return pd.DataFrame([out])


def as_internal(a: pd.DataFrame, settings: dict, cov: list[str], sid: str, log: FitLog) -> pd.DataFrame:
    from scipy import stats
    d = a.loc[a.cohort.eq("AS") & a.in_cc].copy()
    for k in range(2, 6):
        d[f"q{k}_urban"] = d[f"q{k}"] * d.urban
    ties = settings["models.ties"]
    rows = []
    try:
        f = fit_cox(d, QTERMS + ["urban"] + [f"q{k}_urban" for k in range(2, 6)] + cov,
                    model_id=f"{sid}.as_internal.joint", riskset_id=f"{sid}.AS.in_cc", ties=ties, log=log)
        t = [f"q{k}_urban" for k in range(2, 6)]
        bb, vv = f.beta[t].to_numpy(), f.cov.loc[t, t].to_numpy()
        chi = float(bb @ np.linalg.solve(vv, bb))
        rows.append({"scenario": sid, "area": "AS quintile x area", "quintile": None,
                     "wald_chi2_4df": chi, "p": float(stats.chi2.sf(chi, 4)), "n": f.n, "events": f.events})
    except NotEstimable as e:
        log.fail(f"{sid}.as_internal.joint", "", len(d), int(d.event.sum()), str(e))
    for area, u in (("Ansan", 1), ("Ansung", 0)):
        s = d.loc[d.urban.eq(u)]
        try:
            f = fit_cox(s, QTERMS + cov, model_id=f"{sid}.as_internal.{area}",
                        riskset_id=f"{sid}.AS-{area}.in_cc", ties=ties, log=log)
            ft = fit_cox(s, ["score"] + cov, model_id=f"{sid}.as_internal.{area}.trend",
                         riskset_id=f"{sid}.AS-{area}.in_cc", ties=ties, log=log)
        except NotEstimable as e:
            log.fail(f"{sid}.as_internal.{area}", "", len(s), int(s.event.sum()), str(e))
            continue
        ptr = ft.wald("score")["p"]
        for k in range(2, 6):
            r = f.wald(f"q{k}")
            rows.append({"scenario": sid, "area": area, "quintile": k, "hr": r["hr"], "lcl": r["lcl"],
                         "ucl": r["ucl"], "p": r["p"], "p_trend": ptr, "n": f.n, "events": f.events,
                         "n_quintile": int(s[f"q{k}"].sum()),
                         "events_quintile": int(s.loc[s[f"q{k}"].eq(1)].event.sum())})
    return pd.DataFrame(rows)


CONT = ["age", "bmi", "waist", "energy", "exposure", "ffq_a", "ffq_b", "vegetables", "alcohol",
        "mvpa_min_week", "fpg0"]
BIN = ["male", "htn", "ifg", "family_dm"]
CAT = ["edu", "income", "smoke"]


def descriptives(a: pd.DataFrame, sid: str) -> pd.DataFrame:
    groups = {"All": a.index == a.index}
    for c in COHORTS:
        groups[c] = (a.cohort == c).to_numpy()
    groups["AS-Ansan"] = (a.stratum == "AS-Ansan").to_numpy()
    groups["AS-Ansung"] = (a.stratum == "AS-Ansung").to_numpy()
    groups["Urban"] = (a.urban == 1).to_numpy()
    groups["Rural"] = (a.urban == 0).to_numpy()
    rows = []
    for g, m in groups.items():
        d = a.loc[m]
        n = len(d)
        for v in CONT:
            x = d[v]
            rows.append({"scenario": sid, "group": g, "variable": v, "level": "", "n_total": n,
                         "n_valid": int(x.notna().sum()), "missing": int(x.isna().sum()),
                         "mean": float(x.mean()), "sd": float(x.std()), "median": float(x.median()),
                         "p25": float(x.quantile(.25)), "p75": float(x.quantile(.75))})
        for v in BIN + CAT:
            x = d[v]
            valid = int(x.notna().sum())
            levels = [1] if v in BIN else sorted(a[v].dropna().unique())
            for lv in levels:
                k = int(x.eq(lv).sum())
                rows.append({"scenario": sid, "group": g, "variable": v, "level": str(int(lv)),
                             "n_total": n, "n_valid": valid, "missing": n - valid, "count": k,
                             "pct_of_valid": 100 * k / valid if valid else np.nan})
        f = d.loc[d.followed]
        rows.append({"scenario": sid, "group": g, "variable": "incident_t2dm", "level": "1",
                     "n_total": len(f), "n_valid": len(f), "missing": 0, "count": int(f.event.sum()),
                     "pct_of_valid": 100 * f.event.mean() if len(f) else np.nan})
        rows.append({"scenario": sid, "group": g, "variable": "follow_up_months", "level": "",
                     "n_total": len(f), "n_valid": len(f), "missing": 0, "mean": float(f.time.mean()),
                     "sd": float(f.time.std()), "median": float(f.time.median()),
                     "p25": float(f.time.quantile(.25)), "p75": float(f.time.quantile(.75)),
                     "person_years": float(f.time.sum() / 12)})
    return pd.DataFrame(rows)


def intake_items(a: pd.DataFrame, sid: str) -> pd.DataFrame:
    items = [c for c in a.columns if c.startswith("it_")]
    rows = []
    for g, m in {"CT": a.cohort.eq("CT"), "AS": a.cohort.eq("AS"), "NC": a.cohort.eq("NC"),
                 "Urban": a.urban.eq(1), "Rural": a.urban.eq(0)}.items():
        d = a.loc[m]
        for it in items:
            x = d[it]
            rows.append({"scenario": sid, "group": g, "item": it[3:], "n_valid": int(x.notna().sum()),
                         "mean": float(x.mean()), "sd": float(x.std()),
                         "pct_any_intake": float(100 * x.gt(0).mean())})
        nonzero = d[items].gt(0).sum(axis=1)
        rows.append({"scenario": sid, "group": g, "item": "number_of_items_eaten",
                     "n_valid": len(d), "mean": float(nonzero.mean()), "sd": float(nonzero.std()),
                     "pct_any_intake": np.nan})
    return pd.DataFrame(rows)


def cutpoint_table(a: pd.DataFrame, settings: dict, sid: str) -> pd.DataFrame:
    from .exposure import cutpoints
    per = exposure_units(settings)
    rows = []
    for c in COHORTS:
        d = a.loc[a.cohort.eq(c)]
        t = cutpoints(d.exposure, d.q, per)
        t.insert(0, "group", c)
        rows.append(t)
    t = cutpoints(a.exposure, a.gq, per)
    t.insert(0, "group", "Pooled")
    rows.append(t)
    out = pd.concat(rows, ignore_index=True)
    out.insert(0, "scenario", sid)
    return out
