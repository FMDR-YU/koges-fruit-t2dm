from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

STEP_LABELS = {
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


def figure1(flow: pd.DataFrame, t2: pd.DataFrame, path_stem: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cohorts = [c for c in ("CT", "AS", "NC") if c in set(flow.cohort)]
    fig, axes = plt.subplots(1, len(cohorts), figsize=(4.2 * len(cohorts), 7.2))
    axes = [axes] if len(cohorts) == 1 else list(axes)
    for ax, c in zip(axes, cohorts):
        f = flow[flow.cohort == c].set_index("step")
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        y = 0.97
        box = dict(boxstyle="round,pad=0.4", fc="white", ec="black", lw=0.8)
        side = dict(boxstyle="round,pad=0.3", fc="#f2f2f2", ec="#666666", lw=0.6)
        ax.text(0.5, y, f"{COHORT_TITLES.get(c, c)}\nBaseline participants\nn = {_fmt(f.loc['enrolled', 'n'])}",
                ha="center", va="top", fontsize=8.5, bbox=box)
        y -= 0.09
        for step, label in STEP_LABELS.items():
            if step not in f.index or step == "complete_case_model2":
                continue
            ex = f.loc[step, "excluded"]
            num = pd.to_numeric(ex, errors="coerce")
            if pd.isna(ex) or (pd.notna(num) and num == 0):
                continue
            ax.text(0.5, y, f"Excluded: {label}\nn = {_fmt(ex)}", ha="center", va="top", fontsize=7.5, bbox=side)
            y -= 0.075
        ax.text(0.5, y, f"Analytic sample\nn = {_fmt(f.loc['analytic', 'n'])}", ha="center", va="top",
                fontsize=8.5, bbox=box)
        y -= 0.085
        if "complete_case_model2" in f.index:
            ax.text(0.5, y, f"Excluded: {STEP_LABELS['complete_case_model2']}\n"
                            f"n = {_fmt(f.loc['complete_case_model2', 'excluded'])}",
                    ha="center", va="top", fontsize=7.5, bbox=side)
            y -= 0.075
        cc = _cc_counts(t2, c)
        if cc:
            ax.text(0.5, y, f"Model 2 complete cases\nn = {_fmt(cc[0])}; incident T2DM = {_fmt(cc[1])}",
                    ha="center", va="top", fontsize=8.5, bbox=box)
            y -= 0.085
        if "ffq_b_above_cap_censored" in f.index:
            ax.text(0.5, y, f"FFQ B above cap: FFQ A used,\nfollow-up censored at FFQ B (n = "
                            f"{_fmt(f.loc['ffq_b_above_cap_censored', 'n'])})",
                    ha="center", va="top", fontsize=7, color="#444444")
    fig.tight_layout()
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
    rows = forest_rows(t2, t3)
    files = figure1(flow, t2, out / f"figure1_flow_{a.scenario}")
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
