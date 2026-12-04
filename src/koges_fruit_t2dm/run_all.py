from __future__ import annotations

import argparse
import sys
import time

import pandas as pd

from . import analysis as A
from . import config as C
from . import diagnostics as D
from .cohort import Loader, build, select
from .io import Source
from .models import FitLog
from .export import small_marker, write_export
from .outputs import Emitter, environment, flatten

DATA_KEYS = ["outcome.as_glucose", "outcome.as_ogtt", "outcome.as_dx_late", "exposure.as1_months",
             "exposure.weeks_per_month", "exposure.items", "exposure.min_items", "exposure.item_round",
             "covariates.as_htn_drug", "exposure.cap"]


def _key(settings: dict) -> str:
    return repr([settings[k] for k in DATA_KEYS])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Run the analysis: python -m koges_fruit_t2dm.run_all --config <file> --scenario primary|all --emit-dir <dir> [--export-dir <dir>]')
    ap.add_argument("--config", required=True)
    ap.add_argument("--scenario", default="primary",
                    help="primary | all | comma-separated scenario IDs")
    ap.add_argument("--emit-dir", required=True, help="internal output folder (true values)")
    ap.add_argument("--export-dir", default=None,
                    help="separate empty folder for the export copy (counts 1-4 shown as <5)")
    ap.add_argument("--mi-imputations", type=int, default=None)
    ap.add_argument("--check-inputs", action="store_true",
                    help="only list, per wave, the participants read and the variables not found")
    args = ap.parse_args(argv)

    cfg = C.read_config(args.config)
    primary = cfg["_primary"]
    if args.scenario == "all":
        scenarios = list(C.SCENARIOS)
    else:
        scenarios = [s.strip() for s in args.scenario.split(",") if s.strip()]
        for s in scenarios:
            C.settings_for(s)
    m = args.mi_imputations or int(cfg["run"]["mi_imputations"])
    em = Emitter(args.emit_dir, int(cfg["run"]["small_cell"]))
    log = FitLog()
    src = Source(cfg["input"])
    loader = Loader(src, primary["outcome.as_waves"])
    if args.check_inputs:
        rows = []
        for c, waves in (("CT", [1, 2]), ("AS", [1] + list(primary["outcome.as_waves"])),
                         ("NC", [1, 2, 3, 4, 5])):
            for i in waves:
                w = loader.wave(f"{c}{i}")
                rows.append({"wave": w.w, "participants": len(w.index), "variables_found": len(w.keys),
                             "variables_not_found": " ".join(w.missing_names)})
        t = pd.DataFrame(rows)
        em.table("input_check", "variables_by_wave", t)
        em.finish({"schema_version": C.SCHEMA_VERSION, "environment": environment(), "check_inputs": True})
        print(t.to_string(index=False))
        return 0
    built: dict = {}
    numbers: dict = {}
    sources: dict = {}
    summary = []
    t0 = time.time()

    for sid in scenarios:
        spec = C.SCENARIOS[sid]
        st = C.settings_for(sid, primary)
        cov = C.covariates(st)
        k = _key(st)
        if k not in built:
            built[k] = {c: build(loader, c, st)[0] for c in A.COHORTS}
        base = built[k]
        frames, flow = {}, []
        for c in A.COHORTS:
            frames[c], f = select(base[c], st, cov)
            flow.extend(f)
        a = A.combine(frames, st)
        print(f"[{time.time() - t0:6.0f}s] {sid}: " + ", ".join(
            f"{c} {int(frames[c].in_cc.sum())}/{int(frames[c].loc[frames[c].in_cc].event.sum())}"
            for c in A.COHORTS), flush=True)
        em.table(sid, "flow", pd.DataFrame(flow))

        if spec["kind"] == "standard":
            counts, t2, t2alt = A.table2(a, st, cov, sid, log)
            t3, t3c = A.table3(a, st, cov, sid, log)
            inter = A.interaction(a, st, cov, sid, log)
            fl = pd.DataFrame(flow)
            for c in A.COHORTS + ["Pooled"]:
                f_ = fl if c == "Pooled" else fl.loc[fl.cohort.eq(c)]
                s_ = counts.loc[counts.group.eq(c)]
                ok = (s_.analytic_n.sum() == f_.loc[f_.step.eq("analytic"), "n"].sum()
                      and s_.cc_n.sum() == f_.loc[f_.step.eq("complete_case_model2"), "n"].sum())
                log.qa.append({"check": "table2_quintile_sums_equal_flow", "model_id": f"{sid}.{c}",
                               "ok": bool(ok)})
            em.table(sid, "table2_counts", counts)
            em.table(sid, "table2_models", t2)
            em.table(sid, "table2_pooled_iv_alternative", t2alt)
            em.table(sid, "table3", t3)
            em.table(sid, "table3_components", t3c)
            em.table(sid, "etable2_interaction", inter)
            em.table(sid, "quintile_cutpoints", A.cutpoint_table(a, st, sid))
            if sid == "primary":
                em.table(sid, "table1_descriptives", A.descriptives(a, sid))
                em.table(sid, "etable5_intake_items", A.intake_items(a, sid))
                em.table(sid, "etable6_as_internal", A.as_internal(a, st, cov, sid, log))
                em.table(sid, "timing_aggregate", D.timing_aggregate(frames, sid))
                pre = "primary"
                flatten(numbers, f"{pre}.flow", pd.DataFrame(flow), ["cohort", "step"], ["n"],
                        sources, f"{sid}/flow.csv")
                flatten(numbers, f"{pre}.t2", counts, ["group", "quintile"],
                        ["analytic_n", "analytic_events", "cc_n", "cc_events", "cc_person_years",
                         "cc_ir_per_1000py"], sources, f"{sid}/table2_counts.csv")
                flatten(numbers, f"{pre}.t2", t2, ["group", "model", "quintile"],
                        ["hr", "lcl", "ucl", "p", "n", "events", "p_trend"], sources,
                        f"{sid}/table2_models.csv")
                flatten(numbers, f"{pre}.t3", t3, ["subgroup", "level", "setting"],
                        ["hr", "lcl", "ucl", "p", "n", "events"], sources, f"{sid}/table3.csv")
                flatten(numbers, f"{pre}.t3c", t3c, ["subgroup", "level", "stratum"],
                        ["hr", "lcl", "ucl", "p", "n", "events"], sources,
                        f"{sid}/table3_components.csv")
            if len(inter):
                flatten(numbers, f"{sid}.interaction", inter, [],
                        ["n", "events", "HR10", "HR01", "HR11", "HR10_lcl", "HR10_ucl", "HR01_lcl",
                         "HR01_ucl", "HR11_lcl", "HR11_ucl", "HR_ratio", "HR_ratio_lcl", "HR_ratio_ucl",
                         "p_multiplicative", "RERI", "RERI_lcl", "RERI_ucl", "AP", "AP_lcl", "AP_ucl"],
                        sources, f"{sid}/etable2_interaction.csv")
            row = {"scenario": sid, "label": spec["label"]}
            for g in A.COHORTS + ["Pooled"]:
                r = t2.loc[t2.group.eq(g) & t2.model.eq("M2") & t2.quintile.eq(5)]
                if len(r):
                    r = r.iloc[0]
                    row.update({f"{g}_Q5_hr": r.hr, f"{g}_Q5_lcl": r.lcl, f"{g}_Q5_ucl": r.ucl,
                                f"{g}_n": r.n, f"{g}_events": r.events, f"{g}_p_trend": r.p_trend})
            for g in ("Urban", "Rural"):
                r = t3.loc[t3.subgroup.eq("overall") & t3.setting.eq(g)]
                if len(r) and r.iloc[0].estimable:
                    r = r.iloc[0]
                    row.update({f"{g}_hr": r.hr, f"{g}_lcl": r.lcl, f"{g}_ucl": r.ucl,
                                f"{g}_n": r.n, f"{g}_events": r.events})
            if len(inter):
                r = inter.iloc[0]
                row.update({"p_multiplicative": r.p_multiplicative, "RERI": r.RERI,
                            "RERI_lcl": r.RERI_lcl, "RERI_ucl": r.RERI_ucl, "AP": r.AP})
            summary.append(row)
        elif spec["kind"] == "time_updated":
            t = D.time_updated(frames, cov, st, sid, log)
            em.table(sid, "timing_time_updated", t)
            flatten(numbers, sid, t, ["cohort"], ["hr", "lcl", "ucl", "p", "n", "events", "note"],
                    sources, f"{sid}/timing_time_updated.csv")
        elif spec["kind"] == "missing":
            r, w, b = D.missing_analyses(a, cov, st, sid, m, int(cfg["run"]["seed"]), log)
            em.table(sid, "missing_sensitivity", r)
            em.table(sid, "weight_diagnostics", w)
            em.table(sid, "iptw_balance", b)
            flatten(numbers, sid, r, ["cohort", "method"],
                    ["hr", "lcl", "ucl", "p", "n", "events", "reri", "reri_lcl", "reri_ucl", "fmi"],
                    sources, f"{sid}/missing_sensitivity.csv")
        elif spec["kind"] == "kjfm":
            k_ = D.kjfm_bridge(frames["CT"], cov, st, sid, log)
            em.table(sid, "kjfm_bridge", k_)
            flatten(numbers, sid, k_, ["panel", "model"], ["hr", "lcl", "ucl", "p", "n", "events"],
                    sources, f"{sid}/kjfm_bridge.csv", where=k_.model.str.match(r"^[ABC]_").to_numpy())

    if summary:
        s = pd.DataFrame(summary)
        em.table("summary", "sensitivity_results", s)
        flatten(numbers, "scenario", s, ["scenario"],
                [c for c in s.columns if c not in ("scenario", "label")], sources,
                "summary/sensitivity_results.csv")
    em.table("summary", "model_log", pd.DataFrame(log.rows))
    qa = pd.DataFrame(log.qa)
    em.table("summary", "qa_checks", qa)
    em.json("manuscript_numbers.json", numbers)
    em.json("manuscript_numbers_sources.json", sources)
    em.json("methods_parameters.json", {
        "schema_version": C.SCHEMA_VERSION, "primary_settings": primary,
        "definitions": C.DEFINITIONS,
        "covariates_model2": C.COVARIATES, "small_cell": int(cfg["run"]["small_cell"]),
        "scenarios": {k: {"label": v["label"], "kind": v["kind"], "overrides": v["set"]}
                      for k, v in C.SCENARIOS.items() if k in scenarios}})
    failed = int((~qa.ok.astype(bool)).sum()) if len(qa) else 0
    em.finish({"schema_version": C.SCHEMA_VERSION, "environment": environment(),
               "scenarios_run": scenarios, "input_kind": src.kind,
               "files_read": len(src.read_log), "models": len(log.rows),
               "qa_checks": len(qa), "qa_failures": failed,
               "runtime_seconds": round(time.time() - t0)})
    print(f"done in {time.time() - t0:.0f}s; {len(log.rows)} models; QA failures {failed}; "
          f"small-cell flags {len(em.flags)}")
    if args.export_dir:
        sc = int(cfg["run"]["small_cell"])
        ex = write_export(args.emit_dir, args.export_dir, sc)
        print(f"export copy: {ex['masked_small']} cells shown as {small_marker(sc)}, "
              f"{ex['masked_complement']} complementary cells masked; "
              f"export QA {'ok' if ex['qa']['ok'] else 'FAILED'}")
        if not ex["qa"]["ok"]:
            failed += 1
    return 3 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
