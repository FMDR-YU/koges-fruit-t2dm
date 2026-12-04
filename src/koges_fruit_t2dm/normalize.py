from __future__ import annotations

import pandas as pd

GLOBAL_SENTINELS = frozenset({66666, 77777, 88888, 99999, 99998})


def clean(s: pd.Series, allowed=None, bounds=None) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce").astype(float)
    x = x.mask(x.isin(GLOBAL_SENTINELS))
    if allowed is not None:
        x = x.where(x.isin(list(allowed)))
    if bounds is not None:
        x = x.where(x.between(*bounds))
    return x


def month_index(s: pd.Series) -> pd.Series:
    x = clean(s, bounds=(190001, 210012))
    m = x % 100
    ok = m.between(1, 12) & x.mod(1).eq(0)
    return ((x // 100) * 12 + m).where(ok)
