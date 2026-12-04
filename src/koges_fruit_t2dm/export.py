from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from .outputs import _is_count

COMPLEMENT = "masked"
NOT_COPIED = {"small_cells.csv", "summary/model_log.csv", "summary/qa_checks.csv"}
GROUP_SUMS = [("All", ["CT", "AS", "NC"]), ("All", ["Urban", "Rural"]),
              ("AS", ["AS-Ansan", "AS-Ansung"]), ("Urban", ["CT", "AS-Ansan"]),
              ("Rural", ["NC", "AS-Ansung"])]
COHORTS = ["CT", "AS", "NC"]
AREA_STRATUM = {"Ansan": "AS-Ansan", "Ansung": "AS-Ansung"}
LABEL_COLUMNS = ("group", "cohort", "step", "stratum", "subgroup", "level", "variable", "item", "area",
                 "quintile", "model", "setting", "components", "method", "analysis", "panel",
                 "reported_term", "boundary", "kind")
PERCENT_OF = {"pct_of_valid": "n_valid", "pct_any_intake": "n_valid"}
RATES = {"cc_ir_per_1000py": ("cc_events", "cc_person_years")}


def small_marker(small_cell: int) -> str:
    return f"<{small_cell}"


def _small(v: pd.Series, small_cell: int) -> pd.Series:
    x = pd.to_numeric(v, errors="coerce")
    return x.gt(0) & x.lt(small_cell)


def _table1(d: pd.DataFrame):
    ident, same, ratio = [], [], []
    first = {}
    for (g, v), idx in d.groupby(["group", "variable"], sort=False).groups.items():
        idx = list(idx)
        first[(g, v)] = idx[0]
        for col in ("n_total", "n_valid", "missing"):
            if len(idx) > 1:
                same.append([(i, col) for i in idx])
        i0 = idx[0]
        ident.append(((i0, "n_total"), [(i0, "n_valid"), (i0, "missing")]))
        lev = [i for i in idx if str(d.at[i, "level"]) not in ("", "nan")]
        if len(lev) > 1 and "count" in d:
            ident.append(((i0, "n_valid"), [(i, "count") for i in lev]))
        if "pct_of_valid" in d:
            for i in lev:
                ratio.append(((i, "pct_of_valid"), [(i, "count"), (i0, "n_valid")]))
    for g, rows in d.groupby("group", sort=False).groups.items():
        same.append([(i, "n_total") for i in rows if d.at[i, "variable"] not in
                     ("incident_t2dm", "follow_up_months")])
    keyed = {(r.group, r.variable, str(r.level)): i for i, r in d.iterrows()}
    for parent, kids in GROUP_SUMS:
        for (g, v, lv), i in keyed.items():
            if g != parent:
                continue
            ch = [keyed.get((k, v, lv)) for k in kids]
            if any(c is None for c in ch):
                continue
            cols = ["count"] if lv not in ("", "nan") and "count" in d else []
            if i == first[(g, v)]:
                cols += ["n_total", "n_valid", "missing"]
            for col in cols:
                ident.append(((i, col), [(c, col) for c in ch]))
    return ident, same, ratio


def _table3_components(d: pd.DataFrame):
    ident = []
    for st in d.stratum.unique():
        sub = d[d.stratum == st]
        overall = sub.index[sub.subgroup == "overall"]
        if len(overall) != 1:
            continue
        for s, rows in sub[sub.subgroup != "overall"].groupby("subgroup").groups.items():
            for col in ("n", "events", "n_q5", "events_q5"):
                ident.append(((overall[0], col), [(i, col) for i in rows]))
    return ident, [], []


def _table2_counts(d: pd.DataFrame):
    ident = []
    for q in d.quintile.unique():
        sub = d[d.quintile == q]
        p = sub.index[sub.group == "Pooled"]
        kids = [sub.index[sub.group == c] for c in COHORTS]
        if len(p) == 1 and all(len(k) == 1 for k in kids):
            for col in ("analytic_n", "analytic_events", "cc_n", "cc_events"):
                ident.append(((p[0], col), [(k[0], col) for k in kids]))
    pooled = list(d.index[d.group == "Pooled"])
    cohorts = list(d.index[d.group.isin(COHORTS)])
    if pooled and cohorts:
        for col in ("analytic_n", "analytic_events", "cc_n", "cc_events"):
            ident.append(([(i, col) for i in pooled], [(i, col) for i in cohorts]))
    return ident, [], []


def _flow(d: pd.DataFrame):
    ident = []
    for _, rows in d.groupby("cohort", sort=False).groups.items():
        rows = list(rows)
        for a, b in zip(rows, rows[1:]):
            if pd.notna(pd.to_numeric(d.at[b, "excluded"], errors="coerce")):
                ident.append(((a, "n"), [(b, "n"), (b, "excluded")]))
    return ident, [], []


def _repeated(keys: list[str], cols: list[str]):
    def build(d: pd.DataFrame):
        same = []
        if all(k in d for k in keys):
            for _, idx in d.groupby(keys, sort=False).groups.items():
                if len(idx) > 1:
                    same += [[(i, c) for i in idx] for c in cols if c in d]
        return [], same, []
    return build


def _timing_aggregate(d: pd.DataFrame):
    ident = []
    for i in d.index:
        parts = [c for c in ("events_before_ffq_b", "events_at_ffq_b_exam", "events_after_ffq_b",
                             "events_ffq_b_date_unavailable") if c in d]
        ident.append(((i, "cc_events"), [(i, c) for c in parts]))
        ident.append(((i, "cc_events"), [(i, "events_known_dx_or_treatment"), (i, "events_laboratory_only")]))
    return ident, [], []


def _time_updated(d: pd.DataFrame):
    ident = []
    parts = [c for c in ("events_before_ffq_b_month", "events_in_ffq_b_month",
                         "events_after_ffq_b_month", "events_ffq_b_date_unavailable") if c in d]
    for i in d.index:
        if parts:
            ident.append(((i, "events"), [(i, c) for c in parts]))
    iv = d.index[d.cohort == "AS+NC (IV)"]
    kids = [d.index[d.cohort == c] for c in ("AS", "NC")]
    if len(iv) == 1 and all(len(k) == 1 for k in kids):
        for col in ("n", "events"):
            ident.append(((iv[0], col), [(k[0], col) for k in kids]))
    return ident, [], []


def _interaction(d: pd.DataFrame):
    ident = []
    for i in d.index:
        for kind in ("n", "events"):
            ident.append(((i, kind), [(i, f"{kind}_urban{u}_q{q}") for u in (0, 1) for q in (1, 5)]))
    return ident, [], []


def _as_internal(d: pd.DataFrame):
    ident, same = [], []
    head = d.index[d.area == "AS quintile x area"]
    areas = [a for a in AREA_STRATUM if (d.area == a).any()]
    for a in areas:
        idx = list(d.index[d.area == a])
        same += [[(i, c) for i in idx] for c in ("n", "events")]
    if len(head) == 1 and areas:
        first = [d.index[d.area == a][0] for a in areas]
        for c in ("n", "events"):
            ident.append(((head[0], c), [(i, c) for i in first]))
    return ident, same, []


IDENTITIES = {"table1_descriptives.csv": _table1, "table3_components.csv": _table3_components,
              "table2_counts.csv": _table2_counts, "flow.csv": _flow,
              "table2_models.csv": _repeated(["group", "model"], ["n", "events"]),
              "timing_aggregate.csv": _timing_aggregate, "timing_time_updated.csv": _time_updated,
              "etable2_interaction.csv": _interaction, "etable6_as_internal.csv": _as_internal}


class Pack:

    def __init__(self, tables: dict):
        self.tables = tables
        self.num = {rel: d.apply(pd.to_numeric, errors="coerce") for rel, d in tables.items()}
        self.by_folder = defaultdict(dict)
        for rel in tables:
            folder, _, name = rel.rpartition("/")
            self.by_folder[folder][name] = rel

    def val(self, cell) -> float:
        rel, i, col = cell
        return self.num[rel].at[i, col]

    def rows(self, folder: str, name: str, **match) -> list:
        rel = self.by_folder.get(folder, {}).get(name)
        if rel is None:
            return []
        d = self.tables[rel]
        keep = np.ones(len(d), bool)
        for k, v in match.items():
            if k not in d:
                return []
            keep &= d[k].astype(str).eq(str(v)).to_numpy()
        return [(rel, i) for i in d.index[keep]]

    def has(self, cell) -> bool:
        rel, i, col = cell
        return col in self.tables[rel]


def _eq(plus: list, minus: list):
    return tuple([(c, 1) for c in plus] + [(c, -1) for c in minus])


def _cells(rows: list, col: str) -> list:
    return [(rel, i, col) for rel, i in rows]


def _cross_rules(pk: Pack) -> list:
    eqs = []

    def add(plus, minus):
        if plus and all(pk.has(c) for c in plus + minus):
            eqs.append(_eq(plus, minus))

    for folder in pk.by_folder:
        R = lambda name, **m: pk.rows(folder, name, **m)
        t2c = {c: R("table2_counts.csv", group=c) for c in COHORTS}
        for c in COHORTS:
            fl_an, fl_cc = R("flow.csv", cohort=c, step="analytic"), \
                R("flow.csv", cohort=c, step="complete_case_model2")
            if t2c[c]:
                for fl, col in ((fl_an, "analytic_n"), (fl_cc, "cc_n")):
                    if len(fl) == 1:
                        add(_cells(fl, "n"), _cells(t2c[c], col))
                ta = R("timing_aggregate.csv", cohort=c)
                if len(ta) == 1:
                    add(_cells(ta, "cc_n"), _cells(t2c[c], "cc_n"))
                    add(_cells(ta, "cc_events"), _cells(t2c[c], "cc_events"))
        for g in COHORTS + ["Pooled"]:
            rows = t2c.get(g) or R("table2_counts.csv", group=g)
            for model in ("M1", "M2"):
                m = R("table2_models.csv", group=g, model=model)[:1]
                if m and rows:
                    for kind in ("analytic", "cc"):
                        add(_cells(m, "n"), _cells(rows, f"{kind}_n"))
                        add(_cells(m, "events"), _cells(rows, f"{kind}_events"))
        q = lambda c, k: R("table2_counts.csv", group=c, quintile=k)
        for c, strata in (("CT", ["CT"]), ("NC", ["NC"]), ("AS", ["AS-Ansan", "AS-Ansung"])):
            o = [r for s in strata for r in R("table3_components.csv", stratum=s, subgroup="overall")]
            if len(o) == len(strata) and q(c, 1) and q(c, 5):
                for kind, src in (("n", "cc_n"), ("events", "cc_events")):
                    add(_cells(o, f"{kind}_q5"), _cells(q(c, 5), src))
                    add(_cells(o, kind), _cells(q(c, 1) + q(c, 5), src))
        rel3 = pk.by_folder[folder].get("table3.csv")
        if rel3:
            d3 = pk.tables[rel3]
            for i in d3.index:
                comps = str(d3.at[i, "components"]).split("+") if "components" in d3 else []
                kids = [r for s in comps for r in R("table3_components.csv", stratum=s,
                                                    subgroup=d3.at[i, "subgroup"], level=d3.at[i, "level"])]
                if comps and len(kids) == len(comps):
                    for kind in ("n", "events"):
                        add([(rel3, i, kind)], _cells(kids, kind))
        e = R("etable2_interaction.csv")
        if len(e) == 1 and rel3:
            for setting, u in (("Urban", 1), ("Rural", 0)):
                row = R("table3.csv", setting=setting, subgroup="overall")
                if len(row) != 1:
                    continue
                comps = str(pk.tables[rel3].at[row[0][1], "components"]).split("+")
                o = [r for s in comps for r in R("table3_components.csv", stratum=s, subgroup="overall")]
                if len(o) != len(comps):
                    continue
                for kind in ("n", "events"):
                    add(_cells(e, f"{kind}_urban{u}_q5"), _cells(o, f"{kind}_q5"))
                    add(_cells(e, f"{kind}_urban{u}_q1") + _cells(e, f"{kind}_urban{u}_q5"), _cells(o, kind))
                    add(_cells(row, kind), _cells(o, kind))
        for area, stratum in AREA_STRATUM.items():
            rows = R("etable6_as_internal.csv", area=area)
            o = R("table3_components.csv", stratum=stratum, subgroup="overall")
            if not rows:
                continue
            q5 = [r for r in rows if str(pk.tables[r[0]].at[r[1], "quintile"]) == "5"]
            if len(o) == 1 and len(q5) == 1:
                for kind in ("n", "events"):
                    add(_cells(q5, f"{kind}_quintile"), _cells(o, f"{kind}_q5"))
                    add(_cells(rows[:1], kind) + _cells(o, f"{kind}_q5"),
                        _cells(rows, f"{kind}_quintile") + _cells(o, kind))
        for k in (2, 3, 4, 5):
            rows = [r for a in AREA_STRATUM for r in R("etable6_as_internal.csv", area=a, quintile=k)]
            if len(rows) == 2 and q("AS", k):
                add(_cells(q("AS", k), "cc_n"), _cells(rows, "n_quintile"))
                add(_cells(q("AS", k), "cc_events"), _cells(rows, "events_quintile"))
        for name in ("timing_time_updated.csv", "missing_sensitivity.csv"):
            for c in COHORTS:
                rows = R(name, cohort=c)
                for step in ("complete_case_model2", "positive_follow_up", "analytic"):
                    fl = R("flow.csv", cohort=c, step=step)
                    if len(fl) == 1:
                        for r in rows:
                            add(_cells([r], "n"), _cells(fl, "n"))
                            add(_cells([r], "complete_cases"), _cells(fl, "n"))
        for r in R("kjfm_bridge.csv"):
            for step in ("complete_case_model2", "analytic"):
                fl = R("flow.csv", cohort="CT", step=step)
                if len(fl) == 1:
                    add(_cells([r], "n"), _cells(fl, "n"))
    for rel, i in pk.rows("summary", "sensitivity_results.csv"):
        sc = str(pk.tables[rel].at[i, "scenario"])
        for g in COHORTS + ["Pooled"]:
            m = pk.rows(sc, "table2_models.csv", group=g, model="M2")[:1]
            for kind in ("n", "events"):
                if m:
                    add([(rel, i, f"{g}_{kind}")], _cells(m, kind))
        for setting, u in (("Urban", 1), ("Rural", 0)):
            t3 = pk.rows(sc, "table3.csv", setting=setting, subgroup="overall")
            e = pk.rows(sc, "etable2_interaction.csv")
            for kind in ("n", "events"):
                if len(t3) == 1:
                    add([(rel, i, f"{setting}_{kind}")], _cells(t3, kind))
                if len(e) == 1:
                    add([(rel, i, f"{setting}_{kind}")],
                        _cells(e, f"{kind}_urban{u}_q1") + _cells(e, f"{kind}_urban{u}_q5"))
    groups = defaultdict(list)
    for rel, d in pk.tables.items():
        folder, _, name = rel.rpartition("/")
        labels = [c for c in LABEL_COLUMNS if c in d]
        if not labels:
            continue
        key_rows = d[labels].astype(str).apply(tuple, axis=1)
        dup = key_rows.duplicated(keep=False)
        for col in d.columns:
            if not _is_count(str(col)):
                continue
            v = pk.num[rel][col]
            for i in d.index[~dup.to_numpy() & v.notna().to_numpy()]:
                groups[(name, key_rows[i], col, float(v[i]))].append((rel, i, col))
    for cells in groups.values():
        if len({c[0] for c in cells}) > 1:
            for a, b in zip(cells, cells[1:]):
                eqs.append(_eq([a], [b]))
    return eqs


def relations(pk: Pack):
    eqs, ratios, pcts = [], [], []
    for rel, d in pk.tables.items():
        name = rel.rpartition("/")[2]
        builder = IDENTITIES.get(name)
        if builder is not None:
            ident, same, ratio = builder(d)
            for p, ch in ident:
                plus = p if isinstance(p, list) else [p]
                eqs.append(_eq([(rel, *c) for c in plus], [(rel, *c) for c in ch]))
            for grp in same:
                for a, b in zip(grp, grp[1:]):
                    eqs.append(_eq([(rel, *a)], [(rel, *b)]))
            for derived, base in ratio:
                ratios.append(((rel, *derived), [(rel, *c) for c in base]))
        for col, base in PERCENT_OF.items():
            if col in d and base in d:
                pcts += [((rel, i, col), (rel, i, base)) for i in d.index]
        for col, (num, den) in RATES.items():
            if col in d and num in d:
                ratios += [((rel, i, col), [(rel, i, num)]) for i in d.index]
    eqs += _cross_rules(pk)

    def exact(eq):
        vals = [pk.val(c) for c, _ in eq]
        if not all(pd.notna(v) for v in vals):
            return False
        return math.isclose(sum(a * v for (_, a), v in zip(eq, vals)), 0.0, abs_tol=1e-6)

    seen, out = set(), []
    for eq in eqs:
        if len(eq) > 1 and pk.has(eq[0][0]) and all(pk.has(c) for c, _ in eq) and exact(eq):
            key = frozenset(eq)
            if key not in seen:
                seen.add(key)
                out.append(eq)
    return out, ratios, pcts


def _bounds(pk: Pack, eqs: list, masked: dict, small_cell: int) -> dict:
    lo, hi = {}, {}
    for c, act in masked.items():
        if _is_count(c[2]):
            lo[c], hi[c] = (1.0, float(small_cell - 1)) if act == "masked_small" else (0.0, math.inf)
    active = [eq for eq in eqs if any(c in lo for c, _ in eq)]
    for _ in range(200):
        changed = False
        for eq in active:
            known = sum(a * pk.val(c) for c, a in eq if c not in lo)
            for m, am in eq:
                if m not in lo:
                    continue
                s_lo = s_hi = 0.0
                for c, a in eq:
                    if c == m or c not in lo:
                        continue
                    s_lo += min(a * lo[c], a * hi[c])
                    s_hi += max(a * lo[c], a * hi[c])
                r_lo, r_hi = -known - s_hi, -known - s_lo
                if am < 0:
                    r_lo, r_hi = -r_hi, -r_lo
                new_lo = max(lo[m], math.ceil(r_lo - 1e-9) if math.isfinite(r_lo) else lo[m])
                new_hi = min(hi[m], math.floor(r_hi + 1e-9) if math.isfinite(r_hi) else hi[m])
                if new_lo > lo[m] or new_hi < hi[m]:
                    lo[m], hi[m] = new_lo, new_hi
                    changed = True
        if not changed:
            break
    return {c: (lo[c], hi[c]) for c in lo}


def determined(pk: Pack, eqs: list, masked: dict, small_cell: int) -> list:
    return sorted(c for c, (a, b) in _bounds(pk, eqs, masked, small_cell).items() if a >= b)


def implied_small(pk: Pack, pcts: list, small_cell: int) -> list:
    out = []
    for cell, base in pcts:
        p, nv = pk.val(cell), pk.val(base)
        if pd.notna(p) and pd.notna(nv):
            k = p / 100 * nv
            if 0.5 <= k < small_cell - 0.5 or 0.5 <= nv - k < small_cell - 0.5:
                out.append(cell)
    return out


def _weight(cell) -> int:
    rel, _, col = cell
    if col == "n_total":
        return 1000
    if rel.startswith("primary/"):
        return 20
    if rel.startswith("summary/"):
        return 5
    return 1


def plan_pack(pk: Pack, small_cell: int, trace: list | None = None):
    masked: dict = {}
    for rel, d in pk.tables.items():
        for col in d.columns:
            if _is_count(str(col)):
                for i in d.index[_small(d[col], small_cell).to_numpy()]:
                    masked[(rel, i, col)] = "masked_small"
    eqs, ratios, pcts = relations(pk)
    for cell in implied_small(pk, pcts, small_cell):
        masked[cell] = "masked_complement"
    eq_of = defaultdict(list)
    for k, eq in enumerate(eqs):
        for c, _ in eq:
            eq_of[c].append(k)
    ratio_of = defaultdict(list)
    for derived, base in ratios:
        for b_ in base:
            ratio_of[b_].append(derived)
    local = [len({(c[0], c[1]) for c, _ in eq}) == 1 for eq in eqs]

    def simple_key(c, parent):
        rel, i, col = c
        flow = rel.endswith("flow.csv")
        v = pk.val(c)
        return (col == "n_total", v == 0, not flow, flow and col != "excluded", i if flow else 0,
                c == parent and not flow, v, rel, i, col)

    def close(state: dict, seeds: list, lookahead: bool) -> dict:
        m = dict(state)
        q_local, q_cross = deque(), deque()

        def mark(cell, action, force=False):
            stack = [(cell, action, force)]
            while stack:
                c, a, f = stack.pop()
                if c in m and not f:
                    continue
                m.setdefault(c, a)
                for k in eq_of[c]:
                    (q_local if local[k] else q_cross).append(k)
                for dv in ratio_of[c]:
                    if dv not in m:
                        stack.append((dv, "masked_complement", False))

        for c, a in seeds:
            mark(c, a, force=True)
        while q_local or q_cross:
            k = q_local.popleft() if q_local else q_cross.popleft()
            eq = eqs[k]
            if sum(c in m for c, _ in eq) != 1:
                continue
            free = [c for c, _ in eq if c not in m]
            if not free:
                continue
            if lookahead and len(free) > 1:
                def total(c):
                    sim = close(m, [(c, "masked_complement")], False)
                    return sum(_weight(x) for x in sim if x not in m)
                pick = min(free, key=lambda c: (total(c), simple_key(c, eq[0][0])))
                if trace is not None:
                    trace.append((eq[0][0], [(c, total(c)) for c in free], pick))
            else:
                pick = min(free, key=lambda c: simple_key(c, eq[0][0]))
            mark(pick, "masked_complement")
        return m

    masked = close(masked, list(masked.items()), True)
    left = determined(pk, eqs, masked, small_cell)
    for _ in range(200):
        if not left:
            break
        seeds = []
        for c in left:
            cand = [eqs[k] for k in eq_of[c] if any(x not in masked for x, _ in eqs[k])]
            if cand:
                eq = min(cand, key=lambda e: sum(x not in masked for x, _ in e))
                free = [x for x, _ in eq if x not in masked]
                seeds.append((min(free, key=lambda x: (_weight(x), simple_key(x, eq[0][0]))),
                              "masked_complement"))
        if not seeds:
            break
        masked = close(masked, seeds, True)
        left = determined(pk, eqs, masked, small_cell)
    return masked, eqs, left


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def _load(root: Path) -> dict:
    out = {}
    for path in sorted(root.rglob("*.csv")):
        rel = path.relative_to(root).as_posix()
        if rel not in NOT_COPIED and rel != "masking_log.csv":
            out[rel] = _read(path)
    return out


def write_export(emit_dir, export_dir, small_cell: int = 5) -> dict:
    src, dst = Path(emit_dir), Path(export_dir)
    if src.resolve() == dst.resolve() or dst.resolve() in src.resolve().parents:
        raise SystemExit("export-dir must be a separate folder")
    dst.mkdir(parents=True, exist_ok=True)
    if any(dst.iterdir()):
        raise SystemExit("export-dir must be empty (exports are never overwritten)")
    mark = small_marker(small_cell)
    pk = Pack(_load(src))
    masks, eqs, left = plan_pack(pk, small_cell)
    touched = defaultdict(set)
    for eq in eqs:
        for c, _ in eq:
            touched[c[0]].add(c)
    log, masked_cells, files = [], {}, []
    for rel, d in pk.tables.items():
        out = d.copy()
        mine = sorted((c, a) for c, a in masks.items() if c[0] == rel)
        for (_, i, col), action in mine:
            out.at[i, col] = mark if action == "masked_small" else COMPLEMENT
            line = int(d.index.get_loc(i)) + 2
            masked_cells[(rel, line, col)] = action
            log.append({"file": rel, "row": line, "column": col, "action": action,
                        "rule": ("count 1-%d" % (small_cell - 1)) if action == "masked_small"
                        else "complementary (sum within or across files, percentage or rate)"})
        if any(c not in touched[rel] for c, a in mine if a == "masked_small"):
            log.append({"file": rel, "row": "", "column": "", "action": "review",
                        "rule": "a masked count is in no known sum: check whether it can be derived "
                                "from other cells"})
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(dst / rel, index=False, encoding="utf-8", lineterminator="\n")
        files.append(rel)

    nums_path, prov_path = src / "manuscript_numbers.json", src / "manuscript_numbers_sources.json"
    if nums_path.exists():
        nums = json.loads(nums_path.read_text(encoding="utf-8"))
        prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else {}
        for k, v in nums.items():
            s = prov.get(k)
            action = masked_cells.get((s["file"], s["row"], s["column"])) if s else None
            if action is None and isinstance(v, (int, float)) and not isinstance(v, bool) \
                    and _is_count(k.rsplit(".", 1)[-1]) and 0 < v < small_cell:
                action = "masked_small"
            if action:
                nums[k] = mark if action == "masked_small" else COMPLEMENT
                log.append({"file": "manuscript_numbers.json", "row": "", "column": k,
                            "action": action, "rule": "same cell as the source table"})
        (dst / "manuscript_numbers.json").write_text(json.dumps(nums, indent=1, ensure_ascii=False),
                                                     encoding="utf-8", newline="\n")
        files.append("manuscript_numbers.json")
    for name in ("methods_parameters.json", "manuscript_numbers_sources.json"):
        if (src / name).exists():
            (dst / name).write_bytes((src / name).read_bytes())
            files.append(name)
    pd.DataFrame(log, columns=["file", "row", "column", "action", "rule"]).to_csv(
        dst / "masking_log.csv", index=False, encoding="utf-8", lineterminator="\n")
    files.append("masking_log.csv")

    qa = check_export(src, dst, small_cell)
    summary = {"small_cell": small_cell,
               "masked_small": sum(a == "masked_small" for a in masked_cells.values()),
               "masked_complement": sum(a == "masked_complement" for a in masked_cells.values()),
               "files_with_review_note": sorted({r["file"] for r in log if r["action"] == "review"}),
               "equations_checked": len(eqs),
               "scope": "complementary masking over sums within and across all files of the pack, "
                        "with interval reasoning (every masked count keeps at least two possible "
                        "values)", "qa": qa}
    man = json.loads((src / "manifest.json").read_text(encoding="utf-8")) \
        if (src / "manifest.json").exists() else {}
    man["outputs"] = [{"file": f} for f in files]
    man.pop("small_cell_flags", None)
    man["export"] = summary
    (dst / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8",
                                    newline="\n")
    return summary


def check_export(src: Path, dst: Path, small_cell: int) -> dict:
    src, dst = Path(src), Path(dst)
    mark = small_marker(small_cell)
    left, unlogged, other_change = [], [], []
    logged = set()
    if (dst / "masking_log.csv").exists():
        lg = _read(dst / "masking_log.csv")
        logged = {(r.file, r.row, r.column) for r in lg.itertuples() if r.action.startswith("masked")}
    exported = {}
    for path in sorted(dst.rglob("*.csv")):
        rel = path.relative_to(dst).as_posix()
        if rel == "masking_log.csv":
            continue
        e = _read(path)
        exported[rel] = e
        for col in e.columns:
            if _is_count(str(col)):
                for i in np.flatnonzero(_small(e[col], small_cell).to_numpy()):
                    left.append(f"{rel}:{i + 2}:{col}")
        if (src / rel).exists():
            o = _read(src / rel)
            if o.shape != e.shape or list(o.columns) != list(e.columns):
                other_change.append(rel)
                continue
            diff = np.argwhere((o.to_numpy() != e.to_numpy()))
            for r, c in diff:
                key = (rel, str(r + 2), o.columns[c])
                if e.iat[r, c] not in (mark, COMPLEMENT):
                    other_change.append(f"{rel}:{r + 2}:{o.columns[c]}")
                elif key not in logged:
                    unlogged.append(f"{rel}:{r + 2}:{o.columns[c]}")
    nums = dst / "manuscript_numbers.json"
    if nums.exists():
        for k, v in json.loads(nums.read_text(encoding="utf-8")).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) \
                    and _is_count(k.rsplit(".", 1)[-1]) and 0 < v < small_cell:
                left.append(f"manuscript_numbers.json:{k}")
    not_allowed = sorted(r for r in NOT_COPIED if (dst / r).exists())
    single, pinned = [], []
    internal = {rel: _read(src / rel) for rel in exported if (src / rel).exists()}
    if internal:
        pk = Pack(internal)
        masked = {}
        for rel, e in exported.items():
            if rel not in internal or e.shape != internal[rel].shape:
                continue
            for col in e.columns:
                for i in np.flatnonzero(e[col].isin([mark, COMPLEMENT]).to_numpy()):
                    masked[(rel, int(e.index[i]), col)] = "masked_small" if e.iat[i, e.columns.get_loc(col)] \
                        == mark else "masked_complement"
        eqs, _, pcts = relations(pk)
        pinned += [f"{r}:{i + 2}:{c}" for r, i, c in implied_small(pk, pcts, small_cell)
                   if (r, i, c) not in masked]
        single = sorted({c[0] for eq in eqs for c, _ in eq
                         if sum(x in masked for x, _ in eq) == 1 and c in masked})
        pinned += [f"{r}:{i + 2}:{c}" for r, i, c in determined(pk, eqs, masked, small_cell)]
    ok = not (left or unlogged or other_change or not_allowed or single or pinned)
    return {"ok": ok, "small_counts_left": left, "masked_cells_not_logged": unlogged,
            "cells_changed_other_than_masking": other_change, "files_not_allowed": not_allowed,
            "sums_with_one_masked_cell": single, "masked_counts_pinned_to_one_value": pinned}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Export copy of the aggregate outputs with small counts masked (decisions P25, P30).')
    ap.add_argument("--emit-dir", required=True, help="internal output folder of run_all")
    ap.add_argument("--export-dir", required=True, help="new or empty folder for the export copy")
    ap.add_argument("--small-cell", type=int, default=5)
    a = ap.parse_args(argv)
    s = write_export(a.emit_dir, a.export_dir, a.small_cell)
    print(f"export: {s['masked_small']} cells masked as {small_marker(a.small_cell)}, "
          f"{s['masked_complement']} complementary; QA {'ok' if s['qa']['ok'] else 'FAILED'}")
    return 0 if s["qa"]["ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
