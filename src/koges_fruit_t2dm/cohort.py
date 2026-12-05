from __future__ import annotations

import numpy as np
import pandas as pd

from . import exposure as X
from .io import InputError, Source, Wave

FFQ_B_WAVE = {"CT": 2, "AS": 3, "NC": 2}
FOLLOW_WAVES = {"CT": [2], "NC": [2, 3, 4, 5]}
AS_TR_WAVES = {1, 6, 7, 8, 9, 10}
EDU_CT_NC = dict(enumerate([1, 1, 1, 2, 3, 4, 4, 5, 6]))
SPORT = "AEROB JOG SWIM TENI GOLF BOWL HEALTH CLIMB".split()
BEVS = {"SOJU": 6.7, "BEER": 9.9, "TAK": 9.5, "RICE": 5.9, "WINE": 14.2, "HLIQ": 9.5,
        "FRUWINE": 11.8, "ETC": 6.7}


def outcome_names(wave: str) -> dict:
    c, i = wave[:2], int(wave[2:])
    if c == "AS":
        dx = {1: ["PDDM"], 2: ["PDDM", "PDFDM"], 3: ["PDFDM"]}.get(i, ["DMDIAG", "DM"])
        if i <= 3:
            meds = ["DRUGDMCU", "DRUGINSCU"] + (["DRUGFDMCU", "DRUGFINSCU"] if i >= 2 else [])
        else:
            meds = ["D62D", "D54D"]
        fpg = ["GLU0_TR", "GLU0_ORI"] if i in AS_TR_WAVES else ["GLU0"]
        ogtt = ["GLU120_ORI", "GLU120_TR"] if i in AS_TR_WAVES else ["GLU120"]
    else:
        dx = ["DM"]
        meds = ["DMCUTRPM", "DMCUTRINS" if wave == "CT2" else "DMCUTRIN"]
        fpg, ogtt = ["GLU0"], []
    return {"dx": dx, "meds": meds, "fpg": fpg, "ogtt": ogtt}


def baseline_names(c: str) -> list[str]:
    n = ["AGE", "SEX", "BMI", "HEIGHT", "WEIGHT", "INCOME", "DRINK", "SS01", "B01"]
    if c == "AS":
        n += ["AREA", "EDUA", "WAIST1", "WAIST2", "WAIST3", "SMOKEA", "TOTALC", "PDHT",
              "DRUGHT", "DRUGHTCU", "BPSIT1LS", "BPSIT1RS", "BPSIT1LD", "BPSIT1RD",
              "PDTOTCA1", "TRTTOTCA1", "BRCA"]
        n += [f"FMDMREL{k}A" for k in range(1, 5)]
        n += [s + x for s in SPORT for x in ("FQ", "AM")]
    else:
        n += ["EDU", "WAIST", "SMOKE", "SMOKE_100", "EXER", "EXERFQ", "EXERDU", "FDM",
              "HTN", "HTNCUTRPM", "SBP", "DBP", "BENI", "ANEPH", "LIV", "CA1CU1"]
        n += [f"CA{k}{s}" for k in range(1, 4) for s in ("", "CU")]
        if c == "NC":
            n += ["CA", "CACU"]
        n += [b + x for b in BEVS for x in ("FQ", "AM")]
    return n


def wave_names(wave: str, follow: bool) -> list[str]:
    c, i = wave[:2], int(wave[2:])
    o = outcome_names(wave)
    names = o["dx"] + o["meds"] + o["fpg"] + o["ogtt"] + ["HBA1C", "GDM", "EDATE", f"EDATE{i}"]
    if i == 1:
        names += baseline_names(c) + X.all_names(wave)
    if i == FFQ_B_WAVE[c]:
        names += X.all_names(wave) + ["WEIGHT"]
    return names


class Loader:

    def __init__(self, source: Source, as_waves: list[int]):
        self.source = source
        self.follow = dict(FOLLOW_WAVES, AS=list(as_waves))
        self._waves: dict[str, Wave] = {}

    def wave(self, name: str) -> Wave:
        name = name.upper()
        if name not in self._waves:
            c, i = name[:2], int(name[2:])
            self._waves[name] = Wave(self.source, name, wave_names(name, i != 1))
        return self._waves[name]

    def missing_report(self) -> list[dict]:
        return [{"wave": w, "absent_optional_variables": len(v.missing_names)}
                for w, v in sorted(self._waves.items())]


def _fpg(w: Wave, settings: dict) -> pd.Series:
    if w.cohort != "AS" or w.number not in AS_TR_WAVES:
        return w.val("GLU0", bounds=(25, 900))
    col = {"tr": "GLU0_TR", "ori": "GLU0_ORI"}[settings["outcome.as_glucose"]]
    if not w.has(col):
        raise InputError(f"{w.w}: {col} required by outcome.as_glucose; no silent fallback")
    return w.val(col, bounds=(25, 900))


def _ogtt(w: Wave, settings: dict) -> pd.Series:
    if w.cohort != "AS":
        return w.blank()
    if w.number in AS_TR_WAVES:
        col = {"tr": "GLU120_TR", "ori": "GLU120_ORI"}[settings["outcome.as_ogtt"]]
        if not w.has(col):
            raise InputError(f"{w.w}: {col} required by outcome.as_ogtt; no silent fallback")
        return w.val(col, bounds=(25, 1200))
    return w.val("GLU120", bounds=(25, 1200))


def status(w: Wave, settings: dict) -> pd.DataFrame:
    o = outcome_names(w.w)
    dx_names = settings["outcome.as_dx_late"] if (w.cohort == "AS" and w.number >= 4) else o["dx"]
    fpg, a1c, ogtt = _fpg(w, settings), w.val("HBA1C", bounds=(2, 25)), _ogtt(w, settings)
    dx, med, gdm = w.yes(dx_names), w.yes(o["meds"]), w.yes(["GDM"])
    lab = pd.concat([fpg.ge(126), a1c.ge(6.5), ogtt.ge(200)], axis=1).any(axis=1)
    med_counted = med & ~gdm
    return pd.DataFrame({
        "event": dx | lab | med_counted, "lab": lab, "known": dx | med_counted,
        "fpg": fpg, "available": fpg.notna() | a1c.notna() | ogtt.notna() | w.answered(dx_names + o["meds"]),
        "month": w.month()})


def _any(conditions) -> pd.Series:
    return pd.concat(conditions, axis=1).fillna(False).astype(bool).any(axis=1)


def baseline_covariates(w: Wave, settings: dict) -> pd.DataFrame:
    c = w.cohort
    v = w.val
    x = pd.DataFrame(index=w.index)
    x["age"] = v("AGE", bounds=(18, 100))
    x["male"] = v("SEX", allowed=[1, 2]).map({1: 1.0, 2: 0.0})
    height, weight = v("HEIGHT", bounds=(100, 230)), v("WEIGHT", bounds=(20, 400))
    x["bmi"] = v("BMI", bounds=(10, 100)).fillna(weight / (height / 100) ** 2)
    x["weight"] = weight
    if c == "AS":
        x["edu"] = v("EDUA", allowed=range(1, 7))
    else:
        x["edu"] = v("EDU", allowed=list(EDU_CT_NC)).map(EDU_CT_NC)
    x["income"] = v("INCOME", allowed=range(1, 9), required=True)
    waist = ["WAIST1", "WAIST2", "WAIST3"] if c == "AS" else ["WAIST"]
    x["waist"] = pd.concat([v(k, bounds=(40, 250)) for k in waist], axis=1).mean(axis=1)

    if c == "AS":
        minutes, seen = [], []
        for s in SPORT:
            f = v(s + "FQ", allowed=range(1, 5))
            a = v(s + "AM", allowed=range(1, 6))
            minutes.append(f.map({1: 1, 2: 2.5, 3: 4.5, 4: 6}) * a.map({1: 15, 2: 45, 3: 75, 4: 105, 5: 120}))
            seen.append(f.notna() | a.notna())
        m = pd.concat(minutes, axis=1)
        activity = m.sum(axis=1, min_count=1).fillna(0).mask(_any(seen) & m.isna().all(axis=1))
        x["smoke"] = v("SMOKEA", allowed=range(4)).map({0: 0, 1: 1, 2: 2, 3: 2})
    else:
        ex = v("EXER", allowed=[1, 2])
        freq = v("EXERFQ", allowed=range(1, 5))
        dur = v("EXERDU", bounds=(0, 1440))
        activity = (freq.map({1: 1.5, 2: 3.5, 3: 5.5, 4: 7}) * dur).where(ex.eq(2)).mask(ex.eq(1), 0)
        smoke = v("SMOKE_100", allowed=[1, 2, 3]).fillna(v("SMOKE", allowed=[1, 2, 3]))
        x["smoke"] = smoke.map({1: 0, 2: 1, 3: 2})
    x["mvpa_min_week"] = activity
    x["log_mvpa"] = np.log1p(activity)

    drink = v("DRINK", allowed=[1, 2, 3])
    if c == "AS":
        alc = v("TOTALC", bounds=(0, 1500))
    else:
        grams, drinks = [], []
        for name, g in BEVS.items():
            if not w.has(name + "FQ"):
                continue
            f = v(name + "FQ", allowed=range(8))
            a = v(name + "AM", bounds=(0, 100))
            per_day = f.map({0: 0, 1: 1 / 30, 2: 2.5 / 30, 3: 1 / 7, 4: 2.5 / 7, 5: 5 / 7, 6: 1, 7: 2})
            grams.append((per_day * a * g).mask(f.eq(0), 0))
            drinks.append(f.gt(0))
        gm = pd.concat(grams, axis=1)
        alc = gm.sum(axis=1, min_count=1).mask(_any(drinks) & ~gm.gt(0).any(axis=1))
    x["alcohol"] = alc.mask(drink.isin([1, 2]), 0)
    x["vegetables"] = X.item_servings(w, False, settings).sum(axis=1, min_count=1)

    if c == "AS":
        rel = pd.concat([v(f"FMDMREL{i}A", allowed=[1, 2, 3, 4]) for i in range(1, 5)], axis=1)
        x["family_dm"] = rel.notna().any(axis=1).astype(float)
        sbp = pd.concat([v(f"BPSIT1{a}S", bounds=(50, 300)) for a in "LR"], axis=1).max(axis=1)
        dbp = pd.concat([v(f"BPSIT1{a}D", bounds=(25, 200)) for a in "LR"], axis=1).max(axis=1)
        hx = v("PDHT", allowed=[1, 2])
        current, history = v("DRUGHTCU", allowed=[1, 2]), v("DRUGHT", allowed=[1, 2])
        mode = settings["covariates.as_htn_drug"]
        rx = current.fillna(history) if mode == "current_then_history_if_missing" else current
    else:
        x["family_dm"] = v("FDM", allowed=[1, 2]).map({1: 0.0, 2: 1.0})
        sbp, dbp = v("SBP", bounds=(50, 300)), v("DBP", bounds=(25, 200))
        hx, rx = v("HTN", allowed=[1, 2]), v("HTNCUTRPM", allowed=[1, 2])
    known = pd.concat([sbp, dbp, hx, rx], axis=1).notna().any(axis=1)
    high = sbp.ge(140) | dbp.ge(90)
    x["htn"] = (high | hx.eq(2) | rx.eq(2)).astype(float).where(known)
    x["energy"] = v("B01" if c == "AS" else "SS01", bounds=(100, 15000))

    if c == "AS":
        x["cancer"] = w.yes(["PDTOTCA1", "TRTTOTCA1", "BRCA"])
        x["benign_breast"] = False
        x["kjfm_chronic"] = False
        x["active_cancer_tx"] = False
        x["kjfm_exclusion"] = False
    else:
        ca = [f"CA{k}" for k in range(1, 4)] + [f"CA{k}CU" for k in range(1, 4)]
        if c == "NC":
            ca += ["CA", "CACU"]
        x["cancer"] = w.yes(ca)
        x["benign_breast"] = w.yes(["BENI"]) if c == "CT" else False
        x["kjfm_chronic"] = w.yes(["ANEPH", "LIV"])
        cu = [f"CA{k}CU" for k in range(1, 4)]
        x["active_cancer_tx"] = pd.concat([v(n, allowed=[1, 2, 3, 4]) for n in cu], axis=1).eq(2).any(axis=1)
        x["kjfm_gdm"] = w.yes(["GDM"])
        x["kjfm_ckd"] = w.yes(["ANEPH"])
        x["kjfm_liver"] = w.yes(["LIV"])
        x["kjfm_cancer_tx"] = pd.concat([v(n, allowed=[1, 2, 3, 4]) for n in ("CA1CU", "CA1CU1")],
                                        axis=1).eq(2).any(axis=1)
        x["kjfm_energy_out"] = x.energy.lt(500) | x.energy.gt(4000)
    return x


def build(loader: Loader, c: str, settings: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    w1 = loader.wave(f"{c}1")
    wb = loader.wave(f"{c}{FFQ_B_WAVE[c]}")
    base = status(w1, settings)
    x = baseline_covariates(w1, settings)
    x["cohort"] = c
    if c == "AS":
        area = w1.val("AREA", allowed=[1, 2], required=True)
        if area.isna().any():
            raise InputError("AS1_AREA must be 1 (Ansung) or 2 (Ansan) for every participant")
        x["area"] = area
        x["urban"] = area.eq(2).astype(int)
    else:
        x["area"] = np.nan
        x["urban"] = int(c == "CT")

    months = X.as1_months_factor(loader.wave("AS3"), settings) if c == "AS" else None
    items_a = X.item_servings(w1, True, settings, months)
    items_b = X.item_servings(wb, True, settings).reindex(x.index)
    a, b = X.total(items_a, settings, c), X.total(items_b, settings, c)
    x["ffq_a"], x["ffq_b"] = a, b
    per = X.decimal_units(settings)
    x["ffq_b_high"] = X.to_units(b, per).gt(settings["exposure.cap"] * per)
    x["cavg"] = X.average_two(a, b, settings).mask(x.ffq_b_high, a)
    n_items = X.ITEM_SETS[settings["exposure.items"]]
    for name in X.FRUIT_NAMES[:n_items]:
        ia, ib = items_a[name].fillna(0.0), items_b[name].fillna(0.0)
        x["it_" + name] = X.average_two(ia, ib, settings).mask(x.ffq_b_high, ia)
        x["itA_" + name], x["itB_" + name] = items_a[name], items_b[name]
    x["weight_b"] = wb.val("WEIGHT", bounds=(20, 400)).reindex(x.index)
    if c == "CT":
        change = (x.weight_b - x.weight).abs() / x.weight * 100
        x["kjfm_weight_change"] = change.gt(20)
        x["kjfm_exclusion"] = (x.kjfm_gdm | x.kjfm_ckd | x.kjfm_liver | x.kjfm_cancer_tx
                               | x.kjfm_energy_out | x.kjfm_weight_change)

    x["fpg0"] = base.fpg
    x["ifg"] = (base.fpg.ge(100) & base.fpg.lt(126) & ~base.event).astype(float).where(base.fpg.notna())
    x["base_dm"] = base.event

    start = w1.month()
    x["base_month"] = start
    dates, ev_dates, known = [], [], []
    for i in loader.follow[c]:
        z = status(loader.wave(f"{c}{i}"), settings).reindex(x.index)
        d = z.month.where(z.month.gt(start))
        dates.append(d.rename(i))
        ev_dates.append(d.where(z.event.eq(True)).rename(i))
        known.append(z.known.where(z.event.eq(True)).rename(i))
    dates, ev_dates, known = (pd.concat(v, axis=1) for v in (dates, ev_dates, known))
    first = ev_dates.min(axis=1)
    first_wave = ev_dates.fillna(np.inf).idxmin(axis=1).where(first.notna())
    known_at_first = pd.Series(
        [bool(known.at[k, fw]) if pd.notna(fw) else False for k, fw in zip(x.index, first_wave)],
        index=x.index)
    x["last_month"] = dates.max(axis=1)
    x["first_event_month"] = first
    x["first_event_known"] = known_at_first
    x["t_b"] = wb.month().reindex(x.index) - start
    x["n_followup_exams"] = dates.notna().sum(axis=1)
    return x, items_a.join(items_b, lsuffix="_a", rsuffix="_b")


def energy_ok(x: pd.DataFrame, settings: dict) -> pd.Series:
    e = x.energy
    if settings["eligibility.energy_bounds"] == "sex_specific":
        return (x.male.eq(1) & e.between(800, 4000)) | (x.male.eq(0) & e.between(500, 3500))
    if settings["eligibility.energy_bounds"] == "common":
        return e.between(500, 4500)
    if settings["eligibility.energy_bounds"] == "kjfm":
        return e.between(500, 4000)
    raise ValueError("Unknown eligibility.energy_bounds")


def select(x: pd.DataFrame, settings: dict, covariates: list[str]) -> tuple[pd.DataFrame, list[dict]]:
    c = x.cohort.iat[0]
    timing = settings["exposure.timing"]
    cap = settings["exposure.cap"]
    flow = [("enrolled", pd.Series(True, index=x.index))]
    lo, hi = settings["eligibility.age_range"]
    ok = x.age.between(lo, hi)
    flow.append(("age_within_range", ok))
    need_b = timing != "baseline_prospective"
    ok = ok & x.ffq_a.notna() & (x.ffq_b.notna() if need_b else True)
    flow.append(("valid_ffq" if not need_b else "two_valid_ffqs", ok))
    ok = ok & ~x.base_dm
    flow.append(("no_baseline_t2dm", ok))
    if settings["eligibility.cancer_exclusion"] == "any_reported":
        ok = ok & ~x.cancer
        flow.append(("no_reported_cancer", ok))
    else:
        ok = ok & ~x.active_cancer_tx.astype(bool)
        flow.append(("no_active_cancer_treatment", ok))
    if c == "CT" and settings["eligibility.ct_benign_breast"]:
        ok = ok & ~x.benign_breast.astype(bool)
        flow.append(("no_benign_breast_tumour_ct", ok))
    ok = ok & energy_ok(x, settings)
    flow.append(("energy_within_bounds", ok))
    per = X.decimal_units(settings)
    ok = ok & X.to_units(x.ffq_a, per).le(cap * per)
    flow.append(("ffq_a_within_cap", ok))

    high_all = x.ffq_b_high & need_b
    ok = ok & ~(high_all & ~x.t_b.gt(0))
    flow.append(("ffq_b_date_valid_if_capped", ok))

    t_b_abs = x.base_month + x.t_b
    censor_b = high_all & x.first_event_month.ge(t_b_abs)
    first = x.first_event_month.mask(censor_b)
    last = x.last_month.mask(high_all, t_b_abs)
    event = first.notna().astype(int)
    if settings["outcome.exclude_known_dx"]:
        ok = ok & ~(x.first_event_known & event.eq(1))
        flow.append(("not_case_with_known_diagnosis", ok))

    d = x.loc[ok].copy()
    d["censored_at_ffq_b"] = high_all.loc[d.index]
    d["event_censored_at_ffq_b"] = censor_b.loc[d.index]
    d["event"] = event.loc[d.index]
    d["time"] = first.fillna(last).loc[d.index] - d.base_month
    high = d.censored_at_ffq_b
    d["exposure"] = d.ffq_a if timing in ("baseline_common", "baseline_prospective") else d.cavg
    d = d.sort_index()
    d["q"] = X.quintiles(d.exposure, X.exposure_units(settings))
    d["score"] = X.quintile_medians(d.exposure, d.q)
    d["followed"] = d.time.gt(0)
    d["in_cc"] = d.followed & d[covariates].notna().all(axis=1)
    flow_rows = []
    prev = None
    for step, mask in flow:
        n = int(mask.sum())
        flow_rows.append({"cohort": c, "step": step, "n": n,
                          "excluded": None if prev is None else prev - n})
        prev = n
    n_an = len(d)
    flow_rows.append({"cohort": c, "step": "analytic", "n": n_an, "excluded": prev - n_an})
    n_f = int(d.followed.sum())
    flow_rows.append({"cohort": c, "step": "positive_follow_up", "n": n_f, "excluded": n_an - n_f})
    n_cc = int(d.in_cc.sum())
    flow_rows.append({"cohort": c, "step": "complete_case_model2", "n": n_cc, "excluded": n_f - n_cc})
    flow_rows.append({"cohort": c, "step": "ffq_b_above_cap_censored", "n": int(high.sum()), "excluded": None})
    return d, flow_rows
