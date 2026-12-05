# Fruit intake and incident type 2 diabetes in three KoGES cohorts — analysis code

> Code for a manuscript under review at *BMC Public Health*. The citation will be added here on publication.

This repository contains the Python code for the following article:

> Urban–Rural Differences in Fruit Intake and Type 2 Diabetes Risk in Korean Adults (under review at *BMC Public Health*).

One pipeline produces every estimate in the article: cohort construction, the fruit exposure
(average of the first two food frequency questionnaires, FFQs), the five-criterion type 2
diabetes (T2DM) outcome, Cox models, inverse-variance pooling, the multiplicative and additive
(RERI) interaction, subgroups, and all sensitivity analyses. The output is aggregate tables only.

## What is not here

- **No data.** The Korean Genome and Epidemiology Study (KoGES) data cannot be redistributed.
  Researchers can apply for access through the Clinical and Omics Data Archive (CODA), Korea
  Disease Control and Prevention Agency: https://coda.kdca.go.kr
- No individual-level outputs, participant identifiers, examination dates or intermediate files.
- No paths, account names or settings of any secure analysis environment. All file locations are
  read from a configuration file that is not part of the repository.

## Layout

```
config.example.local.toml   # input = folder of distribution CSV files (ID column RID)
config.example.coda.toml    # input = one file per wave (parquet / sas7bdat / tsv; ID column ID)
src/koges_fruit_t2dm/
    config.py        # settings registry (primary definitions) and scenario IDs
    io.py            # reads waves; case- and prefix-agnostic lookup; unique one-to-one keys
    normalize.py     # global missing codes (66666, 77777, 88888, 99999, 99998); dates
    exposure.py      # servings/week per FFQ item, totals, quintiles, cut points
    cohort.py        # outcome by wave, baseline covariates, exclusions, follow-up, risk sets
    models.py        # Cox (Efron; Breslow option), Wald contrasts, IV pooling, QA checks
    interaction.py   # Q5 x urban model, HR00/10/01/11, RERI and AP (delta method)
    analysis.py      # Table 1-3, eTables (interaction, AS area, intake), cut points
    diagnostics.py   # exposure timing, time-updated model, KJFM bridging, missing data
    missing.py       # multiple imputation (PMM, Rubin), complete-case IPW, IPTW
    outputs.py       # aggregate CSV, manifest.json, manuscript_numbers.json, small-cell flags
    export.py        # export copy: counts 1-4 shown as <5, complementary cells masked, QA
    figures.py       # Figure 1 (flow) and Figure 2 (forest plot) drawn from the aggregate CSV
    run_all.py       # command line entry point
tests/
    test_analysis_units.py   # synthetic data with known answers
```

## Running

Python 3.11 or later with pandas, numpy, scipy, statsmodels and lifelines (pyarrow for parquet input;
matplotlib for the figures).

```
cp config.example.local.toml config.local.toml      # then set data_dir
PYTHONPATH=src python -m koges_fruit_t2dm.run_all --config config.local.toml --scenario primary --emit-dir out/primary
PYTHONPATH=src python -m koges_fruit_t2dm.run_all --config config.local.toml --scenario all --emit-dir out/all --export-dir out/export
PYTHONPATH=src python -m koges_fruit_t2dm.figures --emit-dir out/all --out out/figures
```

`--scenario` takes `primary`, `all`, or a comma-separated list of scenario IDs. The output folders
must be empty. `--emit-dir` receives the true values and stays where the data are analysed;
`--export-dir` (optional) receives the copy for export review (see Small cells). The exit code is
3 if a QA check fails (see below).

## Primary definitions

| Setting | Primary | Sensitivity scenario |
|---|---|---|
| Rural stratum | NC + AS-Ansung (AS area 1 = Ansung, 2 = Ansan) | `S01_rural_nc_only` |
| Cohort indicators in pooled and interaction models | included (CT reference) | `S02_no_cohort_terms` |
| Energy exclusion | men 800–4,000, women 500–3,500 kcal/day | `S03_common_energy` (500–4,500) |
| Baseline age | 40–69 years inclusive, the recruitment age range common to the three cohorts (first exclusion step) | — |
| Exclusions | baseline T2DM (five criteria), reported cancer (benign breast tumour is not excluded; the CT step remains as an option, off by default) | — |
| AS wave-1 months consumed (not recorded) | item-specific median months/12 from the AS wave-3 FFQ | — |
| Monthly FFQ frequencies | converted with 4.33 weeks per month; portion code used as recorded | — |
| Minimum valid fruit items, each FFQ | CT 5, AS 2, NC 6 (of 12) | — |
| Exposure | average of FFQ A and FFQ B; FFQ A > 50 servings/week excluded; FFQ B > 50 → FFQ A used and follow-up censored at the FFQ B examination | `S06_fruit7` (7 whole-fruit items) |
| AS fasting and 2-h glucose | converted values (`_TR`) at AS1 and AS6–9, single GLU0 / GLU120 at AS2–5; no fallback to other columns | `S04_as_glucose_ori` (both `_ORI`) |
| AS self-reported diagnosis | AS1 PDDM; AS2 PDDM or PDFDM; AS3 PDFDM; AS4–9 DMDIAG (medication questionnaire) or DM (disease history), either yes | — |
| AS antihypertensive drug | current use; history only where current use is missing | — |
| AS follow-up waves | AS2–AS9 (AS10 not used) | — |
| Model 2 covariates | age, sex, BMI, education, income, waist, log(1+MVPA min/week), smoking, alcohol (g/day), vegetables (servings/week), family history of diabetes, hypertension, energy, baseline impaired fasting glucose | `S07_no_income` |
| Cox ties | Efron | `S05_breslow` |
| Quintiles | cohort-specific (pooled quintiles for the pooled model), cut at the 20th/40th/60th/80th percentiles (linear interpolation), computed exactly on the 1/20 serving/week scale of the two-FFQ average; an intake equal to a cut point belongs to the lower quintile and equal intakes share a quintile (group sizes can differ slightly; results do not depend on participant IDs, row order or floating-point rounding) | — |
| Exposure timing | two-FFQ average | `S08_timing_baseline_common`, `S09_timing_baseline_prospective`, `S10_timing_exclude_known`, `S11_timing_time_updated` (FFQ A up to and including the FFQ B month, the two-FFQ average from the next month, primary cut points) |
| Missing covariates | complete cases | `S12_missing` (MI-PMM m = 20 with Rubin's rules incl. RERI; complete-case IPW; IPTW Q5 vs Q1 with balance) |
| Earlier KJFM 2024 report (CT) | — | `S13_kjfm_bridge` (bridging analysis: total fruit per serving/week alone vs mutually adjusted for individual fruits, with and without that report's exclusions) |

Settings can be overridden in a `[settings]` table of the configuration, but the published
results use the defaults above.

## Outputs

Per scenario folder: `flow.csv`, `table2_counts.csv` (N, events, person-years, incidence per
quintile), `table2_models.csv` (Model 1 and 2 HRs, P for trend), `table3.csv` and
`table3_components.csv` (Q5 vs Q1 by stratum and subgroup, IV-pooled urban and rural),
`etable2_interaction.csv` (HR00/10/01/11, multiplicative P, RERI, AP from one fit),
`quintile_cutpoints.csv` (the percentile cut points used and the median of each quintile); for the primary scenario also `table1_descriptives.csv`,
`etable5_intake_items.csv`, `etable6_as_internal.csv` and `timing_aggregate.csv`.
The `summary` folder holds `sensitivity_results.csv`, `model_log.csv` (every model with its
risk-set ID, N, events and warnings) and `qa_checks.csv`. At the top level:
`manuscript_numbers.json` (named values used in the text and tables), `methods_parameters.json`,
`manifest.json` and, if any, `small_cells.csv`.

**Figures.** `figures.py` reads only these aggregate files, so the figures can be drawn outside the
analysis environment after export. Figure 1 is the participant flow by cohort; Figure 2 is the forest
plot of the Q5 vs Q1 hazard ratios (cohorts, pooled, urban, rural), with the plotted values also written
to `figure2_values_<scenario>.csv`.

**QA.** For every binary Q5 vs Q1 estimate, the standard error of the log HR must be at least
2/√D (D = events); for a binary exposure the information per event is at most 1/4. The
quintile counts of Table 2 must add up to the analytic and complete-case totals of the flow.
A failure gives exit code 3.

**Input check.** `--check-inputs` reads every wave and lists, per wave, the number of
participants and the variables that were not found, without fitting any model.

**Small cells.** Every output column is registered in a field schema (`outputs.py`) as a count
or another field; an unregistered column stops the run. In the internal folder, counts from 1 to
4 are listed in `small_cells.csv` (file, line number in that file with the header as line 1,
column, value) and keep their true values. The export copy (`--export-dir`, or
`python -m koges_fruit_t2dm.export --emit-dir <internal> --export-dir <new folder>`) shows them
as `<5`; no row is dropped, nothing is set to 0 and estimates are copied unchanged. A cell from
which a masked count could be recovered is shown as `masked`. The rules are sums that hold
exactly in the data, within a file (Table 1 margins, levels and group sums; Pooled = CT + AS + NC
over all quintiles; subgroup levels; flow steps) and across all files (flow and Table 2, Table 2
and the model tables, Table 3 and its components, the interaction cells, the AS area table, the
timing, missing-data and KJFM tables, the sensitivity summary, and the same quantity in another
scenario folder). Percentages that imply a count of 1–4 and incidence rates with a masked
numerator are masked too. After masking, interval reasoning over all the sums (a `<5` cell lies
in 1–4, a `masked` cell is ≥ 0) must leave every masked count with at least two possible values.
`masking_log.csv` lists every masked cell (file, line, column, reason) without values;
`small_cells.csv`, `summary/model_log.csv` and `summary/qa_checks.csv` are not copied. The export
QA (in the export `manifest.json`) recomputes all sums from the internal values and fails the run
if a count from 1 to 4 is left, a sum has exactly one masked cell, a masked count is pinned to a
single value, or any cell other than the logged ones differs from the internal copy.

## Changes

- **0.9.4** (December 2026). Benign breast tumour in CT is no longer an exclusion criterion; only reported cancer is, as
  in the Methods of the submitted manuscript (`eligibility.ct_benign_breast` now defaults to false).
- **0.9.3** (December 2026). Baseline age restricted to 40–69 years, the age range of the study
  population; versions 0.9.0–0.9.2 had no upper age limit and included participants aged 70 or
  over (CT and NC). All results were regenerated.
- **0.9.2** (December 2026). Corrections found by independent review after the 0.9.1 results:
  intakes and quintile cut points on an exact decimal scale (in 0.9.1 a few equal intakes,
  stored as slightly different binary numbers, could fall into different quintiles); S11 enters
  the second interval after the FFQ B month (0.9.1 counted those participants twice in that
  month's risk set) and uses the primary cut points; export masking extended to registered count
  fields, sums across files and interval checks. All results were regenerated.
- **0.9.1** (December 2026). First public release.

## Tests

```
python tests/test_analysis_units.py
```

## AI assistance

The analysis code was developed with the assistance of generative AI coding tools: Codex (OpenAI; Sol 6.2) and Claude Opus 5.5 (Anthropic). The authors specified all analytic definitions and reviewed all code and outputs.

## License and citation

The code is released under the MIT License (see `LICENSE`). Please cite the article above (details will be added on publication).
