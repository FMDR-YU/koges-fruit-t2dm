from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

STEP_LABELS = {
    "age_within_range": "Aged under 40 or over 69 years",
    "two_valid_ffqs": "Without two valid FFQs",
    "valid_ffq": "Without a valid baseline FFQ",
    "no_baseline_t2dm": "Type 2 diabetes at baseline",
    "no_reported_cancer": "Reported cancer",
    "no_active_cancer_treatment": "Cancer under treatment",
    "no_benign_breast_tumour_ct": "Benign breast tumour",
    "energy_within_bounds": "Energy intake out of range",
    "ffq_a_within_cap": "FFQ A above 50 servings/week",
    "ffq_b_date_valid_if_capped": "FFQ B above cap, no valid date",
    "not_case_with_known_diagnosis": "Case with known diagnosis",
    "complete_case_model2": "Missing Model 2 covariates",
}
COHORT_TITLES = {"CT": "CT (urban)", "AS": "AS (Ansan / Ansung)", "NC": "NC (rural)"}


def _fmt(n) -> str:
    try:
        return f"{int(float(n)):,}"
    except (TypeError, ValueError):
        return str(n)


def _cc_counts(t2: pd.DataFrame, group: str) -> tuple | None:
    r = t2[(t2.group == group) & (t2.model == "M2") & (t2.quintile == 5)]
    return (r.n.iloc[0], r.events.iloc[0]) if len(r) else None


def _num(v):
    x = pd.to_numeric(v, errors="coerce")
    return None if pd.isna(x) else float(x)


def exclusion_boxes(f: pd.DataFrame) -> list[tuple[str, object, bool]]:
    boxes: list[tuple[str, object, bool]] = []
    before = _num(f.loc["enrolled", "n"]) if "enrolled" in f.index else None
    run: list[str] = []
    for step in f.index:
        if step not in STEP_LABELS or step == "complete_case_model2":
            continue
        ex, n = f.loc[step, "excluded"], _num(f.loc[step, "n"])
        hidden = _num(ex) is None and not pd.isna(ex)
        if run or hidden:
            run.append(step)
            if n is not None and before is not None:
                labels = [STEP_LABELS[s] for s in run
                          if _num(f.loc[s, "excluded"]) is None or _num(f.loc[s, "excluded"]) > 0]
                boxes.append((" or ".join(labels), before - n, len(labels) > 1))
                run = []
            if n is not None:
                before = n
            continue
        if _num(ex) is not None and _num(ex) > 0:
            boxes.append((STEP_LABELS[step], ex, False))
        before = n if n is not None else before
    for step in run:
        ex = f.loc[step, "excluded"]
        if _num(ex) is None or _num(ex) > 0:
            boxes.append((STEP_LABELS[step], ex, False))
    return boxes


def setting_rows(t1: pd.DataFrame | None, t3: pd.DataFrame) -> list[dict]:
    rows = []
    for s, comp in (("Urban", "CT + AS-Ansan"), ("Rural", "NC + AS-Ansung")):
        r3 = t3[(t3.subgroup == "overall") & (t3.setting == s)]
        n_an = None
        if t1 is not None and len(t1):
            r1 = t1[(t1.group == s) & (t1.variable == "age")]
            n_an = r1.n_total.iloc[0] if len(r1) else None
        if len(r3) or n_an is not None:
            rows.append(dict(setting=s, components=comp, analytic_n=n_an,
                             hr_n=r3.n.iloc[0] if len(r3) else None,
                             hr_events=r3.events.iloc[0] if len(r3) else None))
    return rows


def _wave_note() -> str:
    from .cohort import FFQ_B_WAVE
    same = sorted(c for c, w in FFQ_B_WAVE.items() if w == 2)
    other = sorted(c for c, w in FFQ_B_WAVE.items() if w != 2)
    parts = [f"{' and '.join(same)}: waves 1 and 2"] + [f"{c}: waves 1 and {FFQ_B_WAVE[c]}" for c in other]
    return ("Exposure: average of the baseline FFQ (FFQ A) and the follow-up FFQ (FFQ B); "
            + "; ".join(parts) + ".")


def figure1(flow: pd.DataFrame, t2: pd.DataFrame, path_stem: Path, t3: pd.DataFrame | None = None,
            t1: pd.DataFrame | None = None) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cohorts = [c for c in ("CT", "AS", "NC") if c in set(flow.cohort)]
    settings = setting_rows(t1, t3) if t3 is not None else []
    box = dict(boxstyle="round,pad=0.4", fc="white", ec="black", lw=0.8)
    side = dict(boxstyle="round,pad=0.3", fc="#f2f2f2", ec="#666666", lw=0.6)
    main_box = dict(ha="center", va="top", fontsize=8.5, bbox=box)
    side_box = dict(ha="center", va="top", fontsize=7.5, bbox=side)
    items = []
    joined_any = False
    depths = []
    for i, c in enumerate(cohorts):
        x = (i + 0.5) / len(cohorts)
        f = flow[flow.cohort == c].set_index("step")
        d = 0.12
        items.append((x, d, f"{COHORT_TITLES.get(c, c)}\nBaseline participants\nn = {_fmt(f.loc['enrolled', 'n'])}",
                      main_box))
        d += 0.72
        for label, count, joined in exclusion_boxes(f):
            joined_any |= joined
            text = (f"Excluded: {label.replace(' or ', ' or' + chr(10))}*" if joined else f"Excluded: {label}")
            items.append((x, d, f"{text}\nn = {_fmt(count)}", side_box))
            d += 0.53 + 0.17 * text.count("\n")
        items.append((x, d, f"Analytic sample\nn = {_fmt(f.loc['analytic', 'n'])}", main_box))
        d += 0.62
        if "complete_case_model2" in f.index:
            items.append((x, d, f"Excluded: {STEP_LABELS['complete_case_model2']}\n"
                                f"n = {_fmt(f.loc['complete_case_model2', 'excluded'])}", side_box))
            d += 0.53
        cc = _cc_counts(t2, c)
        if cc:
            items.append((x, d, f"Model 2 complete cases\nn = {_fmt(cc[0])}; incident T2DM = {_fmt(cc[1])}",
                          main_box))
            d += 0.55
        if "ffq_b_above_cap_censored" in f.index:
            items.append((x, d + 0.05, f"FFQ B above cap: FFQ A used,\nfollow-up censored at FFQ B (n = "
                                       f"{_fmt(f.loc['ffq_b_above_cap_censored', 'n'])})",
                          dict(ha="center", va="top", fontsize=7, color="#444444")))
            d += 0.4
        depths.append(d)
    d = max(depths) + 0.25
    notes = [_wave_note()]
    if settings:
        for j, s in enumerate(settings):
            lines = [f"{s['setting']} ({s['components']})"]
            if s["analytic_n"] is not None:
                lines.append(f"Analytic sample n = {_fmt(s['analytic_n'])}")
            if s["hr_n"] is not None:
                lines.append(f"Urban-rural hazard ratios: Q1 and Q5 complete cases\n"
                             f"n = {_fmt(s['hr_n'])}; incident T2DM = {_fmt(s['hr_events'])}")
            items.append(((j + 0.5) / len(settings), d, "\n".join(lines), main_box))
        d += 0.95
        notes.append("Urban-rural hazard ratios (Table 3, Figure 2) compare the highest with the lowest quintile "
                     "of each cohort (Model 2 complete cases in those two quintiles).")
    if joined_any:
        notes.append("* Shown as one step: the separate counts are withheld because one of them could reveal a "
                     "cell of fewer than 5 participants.")
    height = d + 0.2 + 0.16 * len(notes)
    fig = plt.figure(figsize=(4.3 * max(len(cohorts), 2), height))
    for x, depth, text, style in items:
        fig.text(x, 1 - depth / height, text, **style)
    fig.text(0.01, 0.08 / height, "\n".join(notes), fontsize=6.8, color="#444444", va="bottom")
    return _save(fig, path_stem)


def forest_rows(t2: pd.DataFrame, t3: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for g, label in [("CT", "CT"), ("AS", "AS"), ("NC", "NC"), ("Pooled", "Pooled (cohort-adjusted)")]:
        r = t2[(t2.group == g) & (t2.model == "M2") & (t2.quintile == 5)]
        if len(r):
            r = r.iloc[0]
            rows.append(dict(label=label, hr=r.hr, lcl=r.lcl, ucl=r.ucl, n=r.n, events=r.events,
                             kind="Q5 vs Q1 (quintiles)"))
    for s, label in [("Urban", "Urban (CT + AS-Ansan)"), ("Rural", "Rural (NC + AS-Ansung)")]:
        r = t3[(t3.subgroup == "overall") & (t3.setting == s)]
        if len(r):
            r = r.iloc[0]
            rows.append(dict(label=label, hr=r.hr, lcl=r.lcl, ucl=r.ucl, n=r.n, events=r.events,
                             kind="Q5 vs Q1, pooled across strata"))
    return pd.DataFrame(rows)


def figure2(rows: pd.DataFrame, path_stem: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = len(rows)
    fig, ax = plt.subplots(figsize=(8.6, 0.48 * k + 1.3))
    ys = list(range(k, 0, -1))
    ok = rows.hr.notna()
    ax.errorbar(rows.hr[ok], [y for y, o in zip(ys, ok) if o],
                xerr=[(rows.hr - rows.lcl)[ok], (rows.ucl - rows.hr)[ok]],
                fmt="s", color="black", ms=5, capsize=2.5, lw=1)
    ax.axvline(1.0, color="#888888", lw=0.8, ls="--")
    ax.set_xscale("log")
    lo = min(0.5, float(rows.lcl.min()) * 0.9) if ok.any() else 0.5
    hi = max(2.0, float(rows.ucl.max()) * 1.1) if ok.any() else 2.0
    ax.set_xlim(lo, hi)
    ticks = [t for t in (0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0) if lo <= t <= hi]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_yticks(ys)
    ax.set_yticklabels(rows.label)
    ax.set_ylim(0.4, k + 0.8)
    ax.set_xlabel("Hazard ratio, highest vs lowest quintile of fruit intake (Model 2)")
    for y, (_, r) in zip(ys, rows.iterrows()):
        txt = ("not estimable" if pd.isna(r.hr) else f"{r.hr:.2f} ({r.lcl:.2f}–{r.ucl:.2f})")
        ax.text(1.02, y, f"{_fmt(r.n)} / {_fmt(r.events)}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8)
        ax.text(1.45, y, txt, transform=ax.get_yaxis_transform(), va="center", fontsize=8)
    ax.text(1.02, k + 0.55, "N / events", transform=ax.get_yaxis_transform(), fontsize=8, weight="bold")
    ax.text(1.45, k + 0.55, "HR (95% CI)", transform=ax.get_yaxis_transform(), fontsize=8, weight="bold")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.text(0.01, 0.01, "Cohort and pooled rows: Model 2 complete cases. Urban and rural rows: participants in "
             "Q1 or Q5 of their cohort, inverse-variance pooled across strata.", fontsize=6.5, color="#444444")
    fig.subplots_adjust(left=0.3, right=0.62, bottom=0.24)
    return _save(fig, path_stem)


def _save(fig, stem: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    out = []
    for ext in ("pdf", "png"):
        p = stem.with_suffix("." + ext)
        fig.savefig(p, dpi=300 if ext == "png" else None)
        out.append(p)
    plt.close(fig)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Figures 1 and 2 drawn from the aggregate outputs of ``run_all`` (no study data needed).')
    ap.add_argument("--emit-dir", required=True, help="output folder of run_all (aggregate CSV)")
    ap.add_argument("--out", required=True, help="new or empty folder for the figure files")
    ap.add_argument("--scenario", default="primary")
    a = ap.parse_args(argv)
    src = Path(a.emit_dir) / a.scenario
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit("--out must be empty (figures are never overwritten)")
    flow = pd.read_csv(src / "flow.csv")
    t2 = pd.read_csv(src / "table2_models.csv")
    t3 = pd.read_csv(src / "table3.csv")
    t1 = pd.read_csv(src / "table1_descriptives.csv") if (src / "table1_descriptives.csv").exists() else None
    rows = forest_rows(t2, t3)
    files = figure1(flow, t2, out / f"figure1_flow_{a.scenario}", t3=t3, t1=t1)
    files += figure2(rows, out / f"figure2_forest_{a.scenario}")
    rows.to_csv(out / f"figure2_values_{a.scenario}.csv", index=False, float_format="%.6g",
                lineterminator="\n")
    for p in files:
        print("written", p.name)
    bad = [r.label for _, r in rows.iterrows() if not (pd.isna(r.hr) or r.lcl <= r.hr <= r.ucl)
           or (not pd.isna(r.hr) and not math.isfinite(r.hr))]
    if bad:
        print("check rows:", bad)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
