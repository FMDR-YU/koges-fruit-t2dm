from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pandas as pd

FRUIT_CODES = [f"F{i:03d}" for i in range(95, 107)]
FRUIT_NAMES = ["strawberry", "oriental_melon", "watermelon", "peach", "banana", "persimmon",
               "tangerine", "pear", "apple", "orange", "grape", "tomato"]
AS1_FRUIT = "STBR MELN WTML PITC BANA PERS GYUL PEAR APPL ORAN GRAP TOMA".split()
VEG_CODES = [f"F{i:03d}" for i in range(37, 57)]
AS1_VEG = ("GOCH GCIP SIGM SANC GGAE BUCH GRVG MOU DORA ONIO KOCB OUI SUKJ CARR PUMK "
           "YOPU VEGE GOSA NTAR MUSH").split()
MONTHS = {3: 0.25, 6: 0.5, 9: 0.75, 12: 1.0}
ITEM_SETS = {"all12": 12, "fruit7": 7}


def weekly_frequency(weeks_per_month: float) -> dict:
    return {1: 0.0, 2: 1 / weeks_per_month, 3: 2.5 / weeks_per_month, 4: 1.5, 5: 3.5,
            6: 5.5, 7: 7.0, 8: 14.0, 9: 21.0}


def item_names(wave: str, fruit: bool = True) -> list[tuple[str, str, str | None]]:
    out = []
    if wave.upper() == "AS1":
        for word in (AS1_FRUIT if fruit else AS1_VEG):
            out.append((f"I{word}_1", f"I{word}_2", None))
    else:
        for code in (FRUIT_CODES if fruit else VEG_CODES):
            out.append((f"I{code}_FQ", f"I{code}_AM", f"I{code}_SS" if fruit else None))
    return out


def all_names(wave: str) -> list[str]:
    names = []
    for fruit in (True, False):
        for t in item_names(wave, fruit):
            names.extend(x for x in t if x)
    return names


def item_servings(w, fruit: bool, settings: dict, months: list | None = None) -> pd.DataFrame:
    fq_map = weekly_frequency(settings["exposure.weeks_per_month"])
    digits = settings["exposure.item_round"]
    cols = []
    for i, (fq, am, ss) in enumerate(item_names(w.w, fruit)):
        f = w.val(fq, allowed=list(fq_map), required=True)
        a = w.val(am, allowed=[1, 2, 3], required=True)
        if ss is not None:
            s = w.val(ss, allowed=list(MONTHS), required=True).map(MONTHS)
        elif fruit and months is not None:
            s = months[i]
        else:
            s = 1.0
        amount = (f.map(fq_map) * a * s).mask(f.eq(1), 0.0)
        cols.append(amount.round(digits) if digits is not None else amount)
    names = FRUIT_NAMES if fruit else [f"veg_{c}" for c in VEG_CODES]
    return pd.concat(cols, axis=1, keys=names[:len(cols)])


def as1_months_factor(as3_wave, settings: dict) -> list[float] | None:
    mode = settings["exposure.as1_months"]
    if mode == "one":
        return None
    out = []
    for _, _, ss in item_names("AS3", True):
        v = as3_wave.val(ss, allowed=list(MONTHS), required=True).map(MONTHS)
        if mode == "as3_item_median":
            out.append(float(v.median()))
        elif mode == "as3_item_mean":
            out.append(float(v.mean()))
        else:
            raise ValueError(f"Unknown exposure.as1_months {mode}")
    return out


def decimal_units(settings: dict) -> int:
    d = settings["exposure.item_round"]
    if isinstance(d, bool) or not isinstance(d, int) or d < 0:
        raise ValueError("exposure.item_round must be a whole number of decimals")
    return 10 ** d


def exposure_units(settings: dict) -> int:
    return 2 * decimal_units(settings)


def to_units(x: pd.Series, per_unit: int) -> pd.Series:
    v = x.to_numpy(dtype=float) * per_unit
    if np.isinf(v).any():
        raise ValueError("Exposure has non-finite values")
    r = np.round(v)
    seen = ~np.isnan(v)
    if seen.any() and np.abs(v[seen] - r[seen]).max() > 1e-6:
        raise ValueError(f"Exposure is not on the 1/{per_unit} serving/week scale")
    return pd.Series(r, index=x.index)


def total(items: pd.DataFrame, settings: dict, cohort: str) -> pd.Series:
    n = ITEM_SETS[settings["exposure.items"]]
    k = settings["exposure.min_items"][cohort]
    per = decimal_units(settings)
    return to_units(items.iloc[:, :n].sum(axis=1, min_count=k), per) / per


def average_two(a: pd.Series, b: pd.Series, settings: dict) -> pd.Series:
    per = decimal_units(settings)
    return (to_units(a, per) + to_units(b, per)) / (2 * per)


PERCENTILES = (Fraction(1, 5), Fraction(2, 5), Fraction(3, 5), Fraction(4, 5))


def percentile_cuts(x: pd.Series, per_unit: int) -> list[Fraction]:
    if x.isna().any():
        raise ValueError("Quintiles need a fully observed exposure")
    u = np.sort(to_units(x, per_unit).to_numpy()).astype(np.int64)
    n = len(u)
    if n < 5:
        raise ValueError("Quintiles need at least five participants")
    cuts = []
    for p in PERCENTILES:
        h = (n - 1) * p
        lo = h.numerator // h.denominator
        hi = min(lo + 1, n - 1)
        cuts.append(Fraction(int(u[lo])) + (h - lo) * (int(u[hi]) - int(u[lo])))
    return cuts


def assign_quintiles(x: pd.Series, cuts: list[Fraction], per_unit: int) -> pd.Series:
    first_above = np.array([math.floor(c) + 1 for c in cuts], dtype=float)
    u = to_units(x, per_unit)
    q = np.searchsorted(first_above, u.to_numpy(), side="right") + 1
    return pd.Series(q, index=x.index).where(x.notna())


def quintiles(x: pd.Series, per_unit: int) -> pd.Series:
    q = assign_quintiles(x, percentile_cuts(x, per_unit), per_unit)
    empty = [k for k in range(1, 6) if not q.eq(k).any()]
    if empty:
        raise ValueError(f"Quintile(s) {empty} would be empty: too many equal intakes at a cut point")
    return q.astype(int)


def quintile_medians(x: pd.Series, q: pd.Series) -> pd.Series:
    return x.groupby(q).transform("median")


def cutpoints(x: pd.Series, q: pd.Series, per_unit: int) -> pd.DataFrame:
    cuts = percentile_cuts(x, per_unit)
    if not assign_quintiles(x, cuts, per_unit).eq(q).all():
        raise RuntimeError("Cut points do not reproduce the quintile assignment")
    rows = [{"boundary": f"Q{k}/Q{k + 1}", "kind": "percentile_cut", "value": float(c / per_unit)}
            for k, c in enumerate(cuts, start=1)]
    for k, v in x.groupby(q).median().items():
        rows.append({"boundary": f"Q{k}", "kind": "median", "value": float(v)})
    return pd.DataFrame(rows)
