from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .outputs import _is_count

COMPLEMENT = "masked"
NOT_COPIED = {"small_cells.csv"}
GROUP_SUMS = [("All", ["CT", "AS", "NC"]), ("All", ["Urban", "Rural"]),
              ("AS", ["AS-Ansan", "AS-Ansung"]), ("Urban", ["CT", "AS-Ansan"]),
              ("Rural", ["NC", "AS-Ansung"])]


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
        kids = [sub.index[sub.group == c] for c in ("CT", "AS", "NC")]
        if len(p) == 1 and all(len(k) == 1 for k in kids):
            for col in ("analytic_n", "analytic_events", "cc_n", "cc_events"):
                ident.append(((p[0], col), [(k[0], col) for k in kids]))
    return ident, [], []


def _flow(d: pd.DataFrame):
    ident = []
    for _, rows in d.groupby("cohort", sort=False).groups.items():
        rows = list(rows)
        for a, b in zip(rows, rows[1:]):
            if pd.notna(pd.to_numeric(d.at[b, "excluded"], errors="coerce")):
                ident.append(((a, "n"), [(b, "n"), (b, "excluded")]))
    return ident, [], []


IDENTITIES = {"table1_descriptives.csv": _table1, "table3_components.csv": _table3_components,
              "table2_counts.csv": _table2_counts, "flow.csv": _flow}
RULE_TEXT = {"table1_descriptives.csv": "Table 1 identity (N total = N valid + missing, repeated "
                                        "values, level counts, group sums, percentage)",
             "table3_components.csv": "overall = sum of subgroup levels",
             "table2_counts.csv": "Pooled = CT + AS + NC",
             "flow.csv": "N before step = N after + excluded"}


def plan(name: str, d: pd.DataFrame, small_cell: int):
    num = d.apply(pd.to_numeric, errors="coerce")
    masked: dict = {}
    for col in d.columns:
        if _is_count(str(col)):
            for i in np.flatnonzero(_small(d[col], small_cell).to_numpy()):
                masked[(d.index[i], col)] = "masked_small"
    builder = IDENTITIES.get(name)
    if builder is None or not masked:
        return masked, [], builder is not None
    ident, same, ratio = builder(d)

    def val(c):
        return num.at[c[0], c[1]]

    def exact(p, ch):
        vals = [val(p)] + [val(c) for c in ch]
        return all(pd.notna(v) for v in vals) and math.isclose(vals[0], sum(vals[1:]), abs_tol=1e-9)

    ident = [(p, ch) for p, ch in ident if exact(p, ch)]
    local = [(p, ch) for p, ch in ident if all(c[0] == p[0] for c in ch)]
    cross = [(p, ch) for p, ch in ident if not all(c[0] == p[0] for c in ch)]

    def single(p, ch):
        return sum(c in masked for c in [p] + ch) == 1

    def mask_one(p, ch):
        free = [c for c in [p] + ch if c not in masked]
        pick = min(free, key=lambda c: (c[1] == "n_total", c == p, val(c), c[0]))
        masked[pick] = "masked_complement"

    while True:
        changed = True
        while changed:
            changed = False
            for grp in same:
                if any(c in masked for c in grp) and not all(c in masked for c in grp):
                    for c in grp:
                        masked.setdefault(c, "masked_complement")
                    changed = True
            for derived, (a, b) in ratio:
                if (a in masked or b in masked) and derived not in masked:
                    masked[derived] = "masked_complement"
                    changed = True
            for p, ch in local:
                if single(p, ch):
                    mask_one(p, ch)
                    changed = True
        todo = [(p, ch) for p, ch in cross if single(p, ch)]
        if not todo:
            break
        mask_one(*todo[0])
    return masked, ident, True


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def write_export(emit_dir, export_dir, small_cell: int = 5) -> dict:
    src, dst = Path(emit_dir), Path(export_dir)
    if src.resolve() == dst.resolve() or dst.resolve() in src.resolve().parents:
        raise SystemExit("export-dir must be a separate folder")
    dst.mkdir(parents=True, exist_ok=True)
    if any(dst.iterdir()):
        raise SystemExit("export-dir must be empty (exports are never overwritten)")
    mark = small_marker(small_cell)
    log, masked_cells, files, unresolved = [], {}, [], []
    for path in sorted(src.rglob("*.csv")):
        rel = path.relative_to(src).as_posix()
        if rel in NOT_COPIED:
            continue
        d = _read(path)
        masks, ident, has_rules = plan(path.name, d, small_cell)
        out = d.copy()
        for (i, col), action in sorted(masks.items(), key=lambda kv: (d.index.get_loc(kv[0][0]), kv[0][1])):
            out.at[i, col] = mark if action == "masked_small" else COMPLEMENT
            line = int(d.index.get_loc(i)) + 2
            masked_cells[(rel, line, col)] = action
            log.append({"file": rel, "row": line, "column": col, "action": action,
                        "rule": ("count 1-%d" % (small_cell - 1)) if action == "masked_small"
                        else RULE_TEXT.get(path.name, "")})
        if masks and not has_rules:
            log.append({"file": rel, "row": "", "column": "", "action": "review",
                        "rule": "no complementary rule for this file: check whether a masked cell "
                                "can be derived from other cells"})
        for p, ch in ident:
            if sum(c in masks for c in [p] + ch) == 1:
                unresolved.append(rel)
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
    qa["identities_with_one_masked_cell"] = sorted(set(unresolved))
    qa["ok"] = qa["ok"] and not unresolved
    summary = {"small_cell": small_cell,
               "masked_small": sum(a == "masked_small" for a in masked_cells.values()),
               "masked_complement": sum(a == "masked_complement" for a in masked_cells.values()),
               "files_with_review_note": sorted({r["file"] for r in log if r["action"] == "review"}),
               "scope": "complementary masking within each file only; identities across files are "
                        "not checked", "qa": qa}
    man = json.loads((src / "manifest.json").read_text(encoding="utf-8")) \
        if (src / "manifest.json").exists() else {}
    man["outputs"] = [{"file": f} for f in files]
    man.pop("small_cell_flags", None)
    man["export"] = summary
    (dst / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8",
                                    newline="\n")
    return summary


def check_export(src: Path, dst: Path, small_cell: int) -> dict:
    mark = small_marker(small_cell)
    left, unlogged, other_change = [], [], []
    logged = set()
    if (dst / "masking_log.csv").exists():
        lg = _read(dst / "masking_log.csv")
        logged = {(r.file, r.row, r.column) for r in lg.itertuples() if r.action.startswith("masked")}
    for path in sorted(dst.rglob("*.csv")):
        rel = path.relative_to(dst).as_posix()
        if rel == "masking_log.csv":
            continue
        e = _read(path)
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
    if (dst / "small_cells.csv").exists():
        left.append("small_cells.csv present")
    return {"ok": not (left or unlogged or other_change), "small_counts_left": left,
            "masked_cells_not_logged": unlogged, "cells_changed_other_than_masking": other_change}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Export copy of the aggregate outputs with small counts masked.')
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
