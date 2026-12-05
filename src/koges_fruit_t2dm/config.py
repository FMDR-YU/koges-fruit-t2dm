from __future__ import annotations

import copy
import json
from pathlib import Path

SCHEMA_VERSION = "1.0"

PRIMARY: dict = {
    "geo.rural": "nc_plus_ansung",
    "models.cohort_terms": True,
    "eligibility.energy_bounds": "sex_specific",
    "eligibility.ct_benign_breast": False,
    "eligibility.cancer_exclusion": "any_reported",
    "eligibility.age_range": [40, 69],
    "exposure.as1_months": "as3_item_median",
    "exposure.weeks_per_month": 4.33,
    "exposure.min_items": {"CT": 5, "AS": 2, "NC": 6},
    "exposure.items": "all12",
    "exposure.cap": 50.0,
    "exposure.item_round": 1,
    "exposure.timing": "cumulative_average",
    "covariates.as_htn_drug": "current_then_history_if_missing",
    "covariates.drop_income": False,
    "outcome.as_glucose": "tr",
    "outcome.as_ogtt": "tr",
    "outcome.as_waves": [2, 3, 4, 5, 6, 7, 8, 9],
    "outcome.as_dx_late": ["DMDIAG", "DM"],
    "outcome.exclude_known_dx": False,
    "models.ties": "efron",
    "models.m1_terms": ["age", "male"],
    "qa.information_bound": True,
}

COVARIATES = ["age", "male", "bmi", "edu", "income", "waist", "log_mvpa", "smoke",
              "alcohol", "vegetables", "family_dm", "htn", "energy", "ifg"]

DEFINITIONS = {
    "outcome": "Incident type 2 diabetes at a follow-up examination: fasting glucose >= 126 mg/dL, "
               "HbA1c >= 6.5%, 2-h glucose >= 200 mg/dL (AS only), self-reported physician diagnosis, "
               "or glucose-lowering medication (not counted when gestational diabetes is reported)",
    "as_glucose_columns": "AS fasting and 2-h glucose: converted values (_TR) at AS1 and AS6-9, where "
                          "original (_ORI) and converted values are both distributed; the single GLU0 / "
                          "GLU120 columns at AS2-5. No fallback between columns. "
                          "Sensitivity S04 uses _ORI for both",
    "as_diagnosis_items": "AS1: PDDM; AS2: PDDM or PDFDM; AS3: PDFDM; AS4-9: DMDIAG (medication "
                          "questionnaire) or DM (disease history), either answered yes",
    "as_follow_up_waves": "AS2-AS9 (AS10 not used)",
    "exposure": "Average of the first two FFQs (servings/week, 12 fruit items); FFQ A > 50 excluded; "
                "FFQ B > 50: FFQ A used and follow-up censored at the FFQ B examination",
    "quintiles": "Cohort-specific quintiles (and pooled quintiles for the pooled trend) cut at the "
                 "20th, 40th, 60th and 80th percentiles (linear interpolation) of the analytic "
                 "sample, computed exactly on the 1/20 serving/week scale of the two-FFQ average; "
                 "an intake equal to a cut point belongs to the lower quintile and equal intakes "
                 "always share a quintile, so group sizes can differ slightly and results do not "
                 "depend on participant IDs or on floating-point rounding",
    "time_updated": "S11: follow-up split at the FFQ B examination month; the FFQ A exposure applies "
                    "up to and including that month and the two-FFQ average from the next month; "
                    "both use the primary quintile cut points",
    "export_small_cells": "Counts 1-4 are shown as '<5' in the export copy only; cells from which a "
                          "masked count could be recovered or narrowed to one value through sums "
                          "within or across files are shown as 'masked'. Estimates are "
                          "never changed",
}

SCENARIOS: dict = {
    "primary": {"kind": "standard", "set": {}, "label": "Primary (revised definitions)"},
    "S01_rural_nc_only": {"kind": "standard", "set": {"geo.rural": "nc_only"},
                          "label": "Rural = NC only (AS-Ansung excluded)"},
    "S02_no_cohort_terms": {"kind": "standard", "set": {"models.cohort_terms": False},
                            "label": "Interaction and pooled models without cohort indicators"},
    "S03_common_energy": {"kind": "standard", "set": {"eligibility.energy_bounds": "common"},
                          "label": "Energy exclusion 500-4500 kcal/day for both sexes"},
    "S04_as_glucose_ori": {"kind": "standard",
                           "set": {"outcome.as_glucose": "ori", "outcome.as_ogtt": "ori"},
                           "label": "AS fasting and 2-h glucose: original values (_ORI) at AS1, AS6-9"},
    "S05_breslow": {"kind": "standard", "set": {"models.ties": "breslow"},
                    "label": "Breslow ties"},
    "S06_fruit7": {"kind": "standard", "set": {"exposure.items": "fruit7"},
                   "label": "Whole-fruit items only (7 items, F095-F101)"},
    "S07_no_income": {"kind": "standard", "set": {"covariates.drop_income": True},
                      "label": "Model 2 without income (larger complete-case set)"},
    "S08_timing_baseline_common": {"kind": "standard",
                                   "set": {"exposure.timing": "baseline_common"},
                                   "label": "Baseline FFQ only; same risk sets as primary"},
    "S09_timing_baseline_prospective": {"kind": "standard",
                                        "set": {"exposure.timing": "baseline_prospective"},
                                        "label": "Baseline FFQ only; selection on baseline FFQ only"},
    "S10_timing_exclude_known": {"kind": "standard", "set": {"outcome.exclude_known_dx": True},
                                 "label": "Cases with known diagnosis/treatment at ascertainment excluded"},
    "S11_timing_time_updated": {"kind": "time_updated", "set": {},
                                "label": "AS/NC time-updated average (FFQs before the event only)"},
    "S12_missing": {"kind": "missing", "set": {},
                    "label": "Multiple imputation, complete-case IPW, IPTW"},
    "S13_kjfm_bridge": {"kind": "kjfm", "set": {},
                        "label": "CT total fruit per serving/week: alone vs mutually adjusted"},
}


def settings_for(scenario: str, base: dict | None = None) -> dict:
    if scenario not in SCENARIOS:
        raise KeyError(f"Unknown scenario {scenario!r}. Known: {', '.join(SCENARIOS)}")
    s = copy.deepcopy(base or PRIMARY)
    for k, v in SCENARIOS[scenario]["set"].items():
        if k not in s:
            raise KeyError(f"Scenario {scenario} sets unknown key {k}")
        s[k] = v
    return s


def covariates(settings: dict) -> list[str]:
    cov = list(COVARIATES)
    if settings["covariates.drop_income"]:
        cov.remove("income")
    return cov


def read_config(path: str | Path) -> dict:
    p = Path(path)
    if p.suffix.lower() == ".json":
        cfg = json.loads(p.read_text(encoding="utf-8"))
    else:
        try:
            import tomllib
        except ModuleNotFoundError as e:
            raise SystemExit("TOML needs Python 3.11+; use a .json config instead") from e
        cfg = tomllib.loads(p.read_text(encoding="utf-8"))
    inp = cfg.get("input")
    if not isinstance(inp, dict) or inp.get("kind") not in ("csv_dir", "wave_files"):
        raise ValueError("config [input] needs kind = 'csv_dir' or 'wave_files'")
    if inp["kind"] == "csv_dir" and "data_dir" not in inp:
        raise ValueError("csv_dir input needs data_dir")
    if inp["kind"] == "wave_files" and not isinstance(inp.get("files"), dict):
        raise ValueError("wave_files input needs a [input.files] table: wave -> file or list")
    inp.setdefault("id_column", "RID")
    inp.setdefault("encoding", "utf-8-sig")
    base = copy.deepcopy(PRIMARY)
    for k, v in (cfg.get("settings") or {}).items():
        if k not in base:
            raise KeyError(f"Unknown setting {k}")
        base[k] = v
    cfg["_primary"] = base
    run = cfg.setdefault("run", {})
    run.setdefault("mi_imputations", 20)
    run.setdefault("seed", 2026)
    run.setdefault("small_cell", 5)
    return cfg
