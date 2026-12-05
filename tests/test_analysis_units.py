import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from koges_fruit_t2dm import exposure as X
from koges_fruit_t2dm.cohort import select
from koges_fruit_t2dm.config import PRIMARY, settings_for
from koges_fruit_t2dm.interaction import reri_delta
from koges_fruit_t2dm.io import InputError, Source
from koges_fruit_t2dm.models import FitLog, fit_cox, iv_pool
from koges_fruit_t2dm.normalize import clean, month_index


def test_reri_known_value():
    b = np.log([0.8, 1.5, 0.9])
    r = reri_delta(b, np.eye(3) * 0.01)
    h11 = 0.8 * 1.5 * 0.9
    assert math.isclose(r["HR11"], h11)
    assert math.isclose(r["RERI"], h11 - 0.8 - 1.5 + 1)
    assert math.isclose(r["AP"], (h11 - 0.8 - 1.5 + 1) / h11)


def test_reri_delta_matches_numerical_gradient():
    rng = np.random.default_rng(1)
    b = rng.normal(0, 0.4, 3)
    a = rng.normal(0, 0.1, (3, 3))
    cov = a @ a.T + np.eye(3) * 0.01

    def f(beta):
        h10, h01, h11 = math.exp(beta[0]), math.exp(beta[1]), math.exp(beta.sum())
        reri = h11 - h10 - h01 + 1
        return reri, reri / h11

    for k, name in ((0, "RERI_se"), (1, "AP_se")):
        g = np.zeros(3)
        for i in range(3):
            e = np.zeros(3)
            e[i] = 1e-6
            g[i] = (f(b + e)[k] - f(b - e)[k]) / 2e-6
        assert math.isclose(reri_delta(b, cov)[name], math.sqrt(g @ cov @ g), rel_tol=1e-5)


def test_iv_pool_known_value():
    b, v, n, e = iv_pool([(0.1, 0.01, 100, 10), (0.3, 0.04, 50, 5)])
    assert math.isclose(b, (0.1 * 100 + 0.3 * 25) / 125)
    assert math.isclose(v, 1 / 125)
    assert (n, e) == (150, 15)


def _sim(n=3000, beta=-0.3, seed=7):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, n)
    z = rng.normal(size=n)
    t = rng.exponential(1 / np.exp(beta * x + 0.2 * z))
    c = rng.exponential(2.0, n)
    return pd.DataFrame({"time": np.minimum(t, c) + 1e-6, "event": (t <= c).astype(int), "X": x, "z": z})


def test_information_bound_holds_for_a_real_fit():
    d = _sim()
    log = FitLog()
    f = fit_cox(d, ["X", "z"], model_id="t", riskset_id="r", log=log)
    se = math.sqrt(f.cov.loc["X", "X"])
    log.check_information("t", se, f.events)
    assert log.qa[-1]["ok"] and se >= 2 / math.sqrt(f.events)


def test_information_bound_flags_too_narrow_interval():
    log = FitLog()
    log.check_information("fake", 0.03, 1194)
    assert not log.qa[-1]["ok"]


def test_global_sentinels_only():
    s = pd.Series([66666, 77777, 88888, 99999, 99998, 99, 999, 9999, 120])
    out = clean(s)
    assert out.iloc[:5].isna().all()
    assert out.iloc[5:].tolist() == [99, 999, 9999, 120]
    fpg = clean(s, bounds=(25, 900))
    assert fpg.iloc[5] == 99 and fpg.iloc[8] == 120 and fpg.iloc[6:8].isna().all()


def test_month_index():
    m = month_index(pd.Series([200601, 200612, 200613, 66666]))
    assert m.iloc[1] - m.iloc[0] == 11 and m.iloc[2:].isna().all()


def _write(path, text):
    path.write_text(text, encoding="utf-8-sig")


def test_duplicate_key_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write(root / "ct1_01_examinee.csv", "RID,CT1_AGE\nA1,50\nA1,51\nA2,60\n")
        src = Source({"kind": "csv_dir", "data_dir": tmp, "id_column": "RID"})
        try:
            src.ids("CT1")
        except InputError as e:
            assert "Duplicated" in str(e)
        else:
            raise AssertionError("duplicate key accepted")


def test_keys_outside_examinee_list_are_refused():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write(root / "ct1_01_examinee.csv", "RID,CT1_AGE\nA1,50\nA2,60\n")
        _write(root / "ct1_02_disease.csv", "RID,CT1_DM\nA1,1\nB9,2\n")
        src = Source({"kind": "csv_dir", "data_dir": tmp, "id_column": "RID"})
        try:
            src.read("CT1", ["CT1_DM"])
        except InputError as e:
            assert "not in the CT1 examinee list" in str(e)
        else:
            raise AssertionError("1:N or foreign key accepted")


def test_one_to_one_join_and_prefix_agnostic_lookup():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write(root / "ct1_01_examinee.csv", "RID,AGE\nA1,50\nA2,60\n")
        _write(root / "ct1_02_disease.csv", "RID,ct1_dm\nA2,2\n")
        src = Source({"kind": "csv_dir", "data_dir": tmp, "id_column": "RID"})
        assert src.locate("CT1", "AGE") == "AGE" and src.locate("CT1", "DM") == "CT1_DM"
        d = src.read("CT1", ["AGE", "CT1_DM"])
        assert len(d) == 2 and pd.isna(d.loc["A1", "CT1_DM"]) and d.loc["A2", "CT1_DM"] == 2


def test_weekly_frequency_and_min_items():
    f = X.weekly_frequency(4.33)
    assert math.isclose(f[2], 1 / 4.33) and f[1] == 0 and f[9] == 21
    items = pd.DataFrame([[1.0] * 4 + [np.nan] * 8, [1.0] * 5 + [np.nan] * 7])
    st = dict(PRIMARY)
    assert X.total(items, st, "CT").isna().iloc[0] and X.total(items, st, "CT").iloc[1] == 5
    assert X.total(items, st, "AS").iloc[0] == 4


def _frame():
    n = 6
    d = pd.DataFrame({
        "cohort": "CT",
        "ffq_a": [50.0, 50.1, 10.0, 10.0, 10.0, 10.0],
        "ffq_b": [20.0, 20.0, 60.0, 60.0, 60.0, np.nan],
        "base_dm": False, "cancer": False, "benign_breast": False, "active_cancer_tx": False,
        "energy": 2000.0, "male": 1.0, "age": 55.0,
        "t_b": [48.0, 48.0, 48.0, 48.0, np.nan, 48.0],
        "base_month": 24000.0,
        "first_event_month": [np.nan, np.nan, 24048.0, 24030.0, np.nan, np.nan],
        "last_month": [24048.0, 24048.0, 24096.0, 24096.0, 24096.0, 24048.0],
        "first_event_known": False,
    }, index=pd.Index([f"P{i}" for i in range(n)], name="ID"))
    d["ffq_b_high"] = d.ffq_b.gt(50)
    d["cavg"] = ((d.ffq_a + d.ffq_b) / 2).mask(d.ffq_b_high, d.ffq_a)
    d["z"] = 1.0
    return d


def _select(frame, st, cov):
    real = X.quintiles
    X.quintiles = lambda x, per_unit: pd.Series(1, index=x.index)
    try:
        return select(frame, st, cov)
    finally:
        X.quintiles = real


def test_quintiles_keep_ties_together_and_ignore_row_order():
    rng = np.random.default_rng(3)
    x = pd.Series(rng.integers(0, 40, 1000).astype(float),
                  index=pd.Index([f"P{i}" for i in range(1000)]))
    q = X.quintiles(x, 20)
    assert sorted(q.unique()) == [1, 2, 3, 4, 5]
    assert x.groupby(x).apply(lambda v: q[v.index].nunique()).max() == 1
    assert (x.groupby(q).max().to_numpy()[:-1] < x.groupby(q).min().to_numpy()[1:]).all()
    shuffled = x.sample(frac=1, random_state=1)
    shuffled.index = [f"R{i}" for i in range(1000)]
    assert X.quintiles(shuffled, 20).value_counts().sort_index().tolist() == \
        q.value_counts().sort_index().tolist()
    try:
        X.quintiles(pd.Series([1.0, 2.0, 2.0, 3.0, 3.0]), 20)
        raise AssertionError("fewer than five distinct values must be refused")
    except ValueError:
        pass


def test_two_ffq_boundaries_and_censoring():
    st = settings_for("primary")
    d, flow = _select(_frame(), st, ["z"])
    assert "P0" in d.index
    assert "P1" not in d.index
    assert "P4" not in d.index
    assert "P5" not in d.index
    assert d.loc["P2", "event"] == 0 and d.loc["P2", "time"] == 48
    assert d.loc["P3", "event"] == 1 and d.loc["P3", "time"] == 30
    assert d.loc["P2", "exposure"] == 10 and d.loc["P0", "exposure"] == 35
    steps = {r["step"]: r["n"] for r in flow}
    assert steps["two_valid_ffqs"] == 5 and steps["analytic"] == 3


def test_p31_baseline_age_outside_40_69_is_excluded_first():
    st = settings_for("primary")
    f = _frame()
    f["age"] = [39.0, 40.0, 69.0, 70.0, 55.0, np.nan]
    d, flow = _select(f, st, ["z"])
    steps = [r["step"] for r in flow]
    assert steps[:2] == ["enrolled", "age_within_range"]
    assert {r["step"]: r["n"] for r in flow}["age_within_range"] == 3
    assert "P0" not in d.index and "P3" not in d.index and "P2" in d.index


def test_baseline_prospective_needs_only_ffq_a():
    st = settings_for("S09_timing_baseline_prospective")
    d, _ = _select(_frame(), st, ["z"])
    assert {"P4", "P5"} <= set(d.index)
    assert d.loc["P2", "event"] == 1 and d.loc["P2", "time"] == 48


def test_multiple_imputation_is_reproducible_with_seed():
    from koges_fruit_t2dm.missing import mi_cox
    rng = np.random.default_rng(1)
    n = 400
    d = pd.DataFrame({"x": rng.integers(0, 2, n).astype(float), "z": rng.normal(size=n),
                      "w": rng.normal(size=n)})
    d["time"] = rng.exponential(10 / np.exp(0.5 * d.x + 0.3 * d.z)).clip(0.1, 20)
    d["event"] = (d.time < 20).astype(int)
    d.loc[rng.random(n) < 0.3, "z"] = np.nan
    runs = [mi_cox(d, time="time", event="event", exposure=["x"], covariates=["z", "w"], m=3,
                   burn_in=2, between=1, seed=7)[0] for _ in range(2)]
    pd.testing.assert_frame_equal(runs[0], runs[1], check_exact=True)


def test_as_glucose_columns_primary_tr_and_s04_both_ori():
    assert PRIMARY["outcome.as_glucose"] == "tr" and PRIMARY["outcome.as_ogtt"] == "tr"
    st = settings_for("S04_as_glucose_ori")
    assert st["outcome.as_glucose"] == "ori" and st["outcome.as_ogtt"] == "ori"
    assert PRIMARY["outcome.as_dx_late"] == ["DMDIAG", "DM"]


def _emit_dir_for_export(root: Path) -> Path:
    src = root / "internal"
    (src / "primary").mkdir(parents=True)
    t1 = [("All", "bmi", "", 1000, 997, 3, 24.1, None, None),
          ("CT", "bmi", "", 600, 597, 3, 24.0, None, None),
          ("NC", "bmi", "", 400, 400, 0, 24.3, None, None),
          ("All", "edu", "1", 1000, 990, 10, None, 400, 40.40404),
          ("All", "edu", "2", 1000, 990, 10, None, 590, 59.59596)]
    pd.DataFrame(t1, columns=["group", "variable", "level", "n_total", "n_valid", "missing", "mean",
                              "count", "pct_of_valid"]).to_csv(src / "primary" / "table1_descriptives.csv",
                                                               index=False)
    t3 = [("overall", "all", "AS-Ansan", 40, 20, 12, 7, 1.5, 0.6, 3.7),
          ("ifg", "yes", "AS-Ansan", 10, 6, 3, 2, 2.5, 0.3, 20.1),
          ("ifg", "no", "AS-Ansan", 30, 14, 9, 5, 1.2, 0.4, 3.6)]
    pd.DataFrame(t3, columns=["subgroup", "level", "stratum", "n", "events", "n_q5", "events_q5", "hr",
                              "lcl", "ucl"]).to_csv(src / "primary" / "table3_components.csv", index=False)
    (src / "manuscript_numbers.json").write_text(
        '{"primary.t3c.ifg.yes.AS-Ansan.n": 10, "primary.t1.CT.bmi.missing": 3, "primary.x.hr": 2.5}',
        encoding="utf-8")
    (src / "manuscript_numbers_sources.json").write_text(
        '{"primary.t3c.ifg.yes.AS-Ansan.n": {"file": "primary/table3_components.csv", "row": 3, '
        '"column": "n"}}', encoding="utf-8")
    pd.DataFrame([{"file": "x", "row": 2, "column": "missing", "value": 3}]).to_csv(
        src / "small_cells.csv", index=False)
    return src


def test_export_masks_small_counts_and_their_complements():
    from koges_fruit_t2dm.export import check_export, write_export
    with tempfile.TemporaryDirectory() as tmp:
        src = _emit_dir_for_export(Path(tmp))
        dst = Path(tmp) / "export"
        s = write_export(src, dst, 5)
        assert s["qa"]["ok"], s["qa"]
        t1 = pd.read_csv(dst / "primary" / "table1_descriptives.csv", dtype=str, keep_default_na=False)
        assert t1.loc[0, "missing"] == "<5" and t1.loc[1, "missing"] == "<5"
        assert t1.loc[0, "n_valid"] == "masked" and t1.loc[1, "n_valid"] == "masked"
        assert t1.loc[2, "missing"] == "0" or t1.loc[2, "missing"] == "masked"
        assert "masked" not in set(t1.n_total)
        assert t1.loc[0, "mean"] == "24.1"
        t3 = pd.read_csv(dst / "primary" / "table3_components.csv", dtype=str, keep_default_na=False)
        assert t3.loc[1, "n_q5"] == "<5" and t3.loc[1, "events_q5"] == "<5"
        assert t3.loc[2, "n_q5"] == "masked" and t3.loc[2, "events_q5"] == "masked"
        assert t3.hr.tolist() == ["1.5", "2.5", "1.2"] and t3.loc[1, "n"] == "10"
        nums = __import__("json").loads((dst / "manuscript_numbers.json").read_text(encoding="utf-8"))
        assert nums["primary.t1.CT.bmi.missing"] == "<5" and nums["primary.x.hr"] == 2.5
        assert not (dst / "small_cells.csv").exists()
        log = pd.read_csv(dst / "masking_log.csv", dtype=str, keep_default_na=False)
        assert list(log.columns) == ["file", "row", "column", "action", "rule"]
        assert set(log.action) <= {"masked_small", "masked_complement", "review"}
        assert check_export(src, dst, 5)["ok"]
        bad = t3.copy()
        bad.loc[1, "n_q5"] = "3"
        bad.to_csv(dst / "primary" / "table3_components.csv", index=False)
        assert not check_export(src, dst, 5)["ok"]


def test_figures_read_values_from_tables():
    try:
        import matplotlib
    except ImportError:
        print("    (matplotlib not installed; figure test skipped)")
        return
    from koges_fruit_t2dm import figures
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "run" / "primary"
        src.mkdir(parents=True)
        flow = [("CT", "enrolled", 100, None), ("CT", "two_valid_ffqs", 80, 20),
                ("CT", "analytic", 80, 0), ("CT", "complete_case_model2", 70, 10)]
        pd.DataFrame(flow, columns=["cohort", "step", "n", "excluded"]).to_csv(src / "flow.csv", index=False)
        pd.DataFrame([dict(group="CT", model="M2", quintile=5, hr=0.8, lcl=0.6, ucl=1.1, n=70, events=9)]) \
            .to_csv(src / "table2_models.csv", index=False)
        pd.DataFrame([dict(subgroup="overall", setting="Urban", hr=0.7, lcl=0.5, ucl=0.95, n=30, events=6)]) \
            .to_csv(src / "table3.csv", index=False)
        out = Path(tmp) / "fig"
        assert figures.main(["--emit-dir", str(Path(tmp) / "run"), "--out", str(out)]) == 0
        v = pd.read_csv(out / "figure2_values_primary.csv")
        assert list(v.label) == ["CT", "Urban (CT + AS-Ansan)"] and v.hr.tolist() == [0.8, 0.7]
        assert (out / "figure1_flow_primary.pdf").exists() and (out / "figure2_forest_primary.png").exists()


def test_figure1_joins_hidden_flow_steps_from_visible_sizes_only():
    from koges_fruit_t2dm import figures
    flow = pd.DataFrame([("AS", "enrolled", 1000, None), ("AS", "two_valid_ffqs", 800, 200),
                         ("AS", "no_reported_cancer", 700, 100),
                         ("AS", "energy_within_bounds", "masked", "masked"),
                         ("AS", "ffq_a_within_cap", 650, "masked"),
                         ("AS", "ffq_b_date_valid_if_capped", 650, 0), ("AS", "analytic", 650, 0)],
                        columns=["cohort", "step", "n", "excluded"]).set_index("step")
    boxes = figures.exclusion_boxes(flow)
    assert boxes == [("Without two valid FFQs", 200, False), ("Reported cancer", 100, False),
                     ("Energy intake out of range or FFQ A above 50 servings/week", 50.0, True)]
    shown = flow.copy()
    shown.loc["energy_within_bounds", ["n", "excluded"]] = [680, 20]
    shown.loc["ffq_a_within_cap", "excluded"] = 30
    assert [b[1] for b in figures.exclusion_boxes(shown)] == [200, 100, 20, 30]
    open_run = flow.copy()
    open_run.loc["ffq_a_within_cap", "n"] = "masked"
    open_run.loc["ffq_b_date_valid_if_capped", "n"] = "masked"
    open_run.loc["analytic", "n"] = "masked"
    assert [b[1] for b in figures.exclusion_boxes(open_run)][2:] == ["masked", "masked"]
    t1 = pd.DataFrame([dict(group="Urban", variable="age", n_total=900), dict(group="Rural", variable="age",
                                                                               n_total=300)])
    t3 = pd.DataFrame([dict(subgroup="overall", setting="Urban", n=400, events=40),
                       dict(subgroup="overall", setting="Rural", n=100, events=20)])
    rows = figures.setting_rows(t1, t3)
    assert [(r["setting"], r["analytic_n"], r["hr_n"], r["hr_events"]) for r in rows] == \
        [("Urban", 900, 400, 40), ("Rural", 300, 100, 20)]
    assert "AS: waves 1 and 3" in figures._wave_note() and "CT and NC: waves 1 and 2" in figures._wave_note()


def test_p28_float_variants_of_one_intake_share_a_quintile():
    st = dict(PRIMARY)
    items = pd.DataFrame([[0.1, 0.2] + [0.0] * 10, [0.3] + [0.0] * 11], columns=X.FRUIT_NAMES)
    t = X.total(items, st, "AS")
    assert (0.1 + 0.2) != 0.3 and t.iloc[0] == t.iloc[1] == 0.3
    a = pd.Series([0.1 + 0.2, 0.3, 1.1])
    b = pd.Series([0.4, 0.2 + 0.2, 0.7 + 0.6])
    avg = X.average_two(a, b, st)
    assert avg.iloc[0] == avg.iloc[1] == 0.35 and avg.iloc[2] == 1.2
    rng = np.random.default_rng(11)
    exact = pd.Series(rng.integers(0, 400, 3000) / 20)
    noisy = exact + rng.choice([-1e-13, 0.0, 1e-13], len(exact))
    noisy.iloc[:10] = noisy.iloc[:10] + 3e-15
    q1, q2 = X.quintiles(exact, 20), X.quintiles(noisy, 20)
    assert q1.eq(q2).all()
    assert exact.groupby(exact).apply(lambda v: q1[v.index].nunique()).max() == 1


def test_p28_value_equal_to_a_cut_goes_to_the_lower_quintile_and_order_is_irrelevant():
    x = pd.Series(np.repeat(np.arange(1, 11) / 2, 10))
    cuts = X.percentile_cuts(x, 20)
    q = X.quintiles(x, 20)
    for k, c in enumerate(cuts, start=1):
        at = x.eq(float(c / 20))
        if at.any():
            assert q[at].eq(k).all()
    np_cuts = np.quantile(x.to_numpy(), [0.2, 0.4, 0.6, 0.8])
    assert np.allclose([float(c / 20) for c in cuts], np_cuts)
    perm = x.sample(frac=1, random_state=5)
    assert X.quintiles(perm, 20).sort_index().eq(q).all()
    t = X.cutpoints(x, q, 20)
    assert list(t.kind[:4]) == ["percentile_cut"] * 4 and t.loc[0, "value"] == float(cuts[0] / 20)


def test_p28_sparse_bands_nonfinite_and_wrong_scale_are_refused():
    for bad, per in ((pd.Series([0.0] * 80 + [1.0, 2.0, 3.0, 4.0, 5.0]), 20),
                     (pd.Series([1.0, 2.0, np.inf, 3.0, 4.0, 5.0]), 20),
                     (pd.Series([0.01, 0.02, 0.03, 0.04, 0.05, 0.06]), 20)):
        try:
            X.quintiles(bad, per)
            raise AssertionError("must be refused")
        except ValueError:
            pass


def test_p28_pooled_quintiles_use_the_same_rule():
    from koges_fruit_t2dm.analysis import combine
    rng = np.random.default_rng(2)
    frames = {}
    for c, n in (("CT", 600), ("AS", 200), ("NC", 300)):
        d = pd.DataFrame({"exposure": rng.integers(0, 300, n) / 20, "followed": True,
                          "age": 50.0, "male": 1, "urban": int(c == "CT"), "cohort": c},
                         index=[f"{c}{i}" for i in range(n)])
        d["q"] = X.quintiles(d.exposure, 20)
        frames[c] = d
    a = combine(frames, dict(PRIMARY))
    assert a.gq.eq(X.quintiles(a.exposure, 20)).all()
    assert a.exposure.groupby(a.exposure).apply(lambda v: a.gq[v.index].nunique()).max() == 1


def test_p29_split_at_ffq_b_counts_each_person_once():
    from statsmodels.duration.hazard_regression import PHReg
    from koges_fruit_t2dm.diagnostics import time_updated
    rng = np.random.default_rng(4)
    n = 1500
    x = rng.integers(0, 400, n) / 20
    d = pd.DataFrame({"exposure": x, "ffq_a": x, "z": rng.normal(size=n)},
                     index=[f"P{i}" for i in range(n)])
    d["q"] = X.quintiles(d.exposure, 20)
    d["t_b"] = 48.0
    d["time"] = rng.integers(1, 120, n).astype(float)
    d.loc[d.index[:300], "time"] = 48.0
    d["event"] = (rng.random(n) < 0.4).astype(int)
    d["in_cc"] = True
    log = FitLog()
    out = time_updated({"AS": d}, ["z"], settings_for("S11_timing_time_updated"), "S11", log)
    r = out.loc[out.cohort.eq("AS")].iloc[0]
    terms = [f"q{k}" for k in range(2, 6)] + ["z"]
    dm = pd.concat([pd.DataFrame({f"q{k}": d.q.eq(k).astype(float) for k in range(2, 6)}), d[["z"]]], axis=1)
    ref = PHReg(d.time, dm[terms], status=d.event, ties="efron").fit(disp=False)
    assert math.isclose(r.hr, math.exp(ref.params[3]), rel_tol=1e-6), (r.hr, math.exp(ref.params[3]))
    parts = ["events_before_ffq_b_month", "events_in_ffq_b_month", "events_after_ffq_b_month",
             "events_ffq_b_date_unavailable"]
    assert sum(int(r[p]) for p in parts) == int(d.event.sum())


def test_p30_unregistered_output_column_stops_the_run():
    from koges_fruit_t2dm.outputs import Emitter
    with tempfile.TemporaryDirectory() as tmp:
        em = Emitter(Path(tmp) / "out")
        em.table("primary", "flow", pd.DataFrame({"cohort": ["AS"], "step": ["x"], "n": [10], "excluded": [3]}))
        assert any(f["column"] == "excluded" for f in em.flags)
        try:
            em.table("primary", "x", pd.DataFrame({"people_dropped": [3]}))
            raise AssertionError("an unregistered column must stop the run")
        except ValueError:
            pass


def _flow_pack(root: Path, excluded_at_cap: int) -> Path:
    src = root / "internal"
    (src / "S06").mkdir(parents=True)
    pre, cap = 1200, 1200 - excluded_at_cap
    flow = [("AS", "enrolled", 2000, None), ("AS", "two_valid_ffqs", 1500, 500),
            ("AS", "energy_within_bounds", pre, 300), ("AS", "ffq_a_within_cap", cap, excluded_at_cap),
            ("AS", "ffq_b_date_valid_if_capped", cap, 0), ("AS", "analytic", cap, 0),
            ("AS", "positive_follow_up", cap, 0), ("AS", "complete_case_model2", cap - 100, 100),
            ("AS", "ffq_b_above_cap_censored", 40, None)]
    pd.DataFrame(flow, columns=["cohort", "step", "n", "excluded"]).to_csv(src / "S06" / "flow.csv", index=False)
    per_q = [cap // 5] * 4 + [cap - 4 * (cap // 5)]
    cc_q = [(cap - 100) // 5] * 4 + [(cap - 100) - 4 * ((cap - 100) // 5)]
    t2 = [("S06", "AS", k + 1, per_q[k], 30, cc_q[k], 25, 1000.0, 25.0, 1.0) for k in range(5)]
    pd.DataFrame(t2, columns=["scenario", "group", "quintile", "analytic_n", "analytic_events", "cc_n",
                              "cc_events", "cc_person_years", "cc_ir_per_1000py", "exposure_median"]) \
        .to_csv(src / "S06" / "table2_counts.csv", index=False)
    return src


def test_p30_flow_exclusion_count_is_masked_and_not_recoverable_from_table2():
    from koges_fruit_t2dm.export import check_export, write_export
    for excluded in (1, 3):
        with tempfile.TemporaryDirectory() as tmp:
            src = _flow_pack(Path(tmp), excluded)
            dst = Path(tmp) / "export"
            s = write_export(src, dst, 5)
            assert s["qa"]["ok"], s["qa"]
            f = pd.read_csv(dst / "S06" / "flow.csv", dtype=str, keep_default_na=False)
            row = f.index[f.step.eq("ffq_a_within_cap")][0]
            assert f.loc[row, "excluded"] == "<5"
            assert f.loc[f.step.eq("energy_within_bounds"), "n"].iloc[0] == "masked"
            assert f.loc[f.step.eq("analytic"), "n"].iloc[0] == str(1200 - excluded)
            t2 = pd.read_csv(dst / "S06" / "table2_counts.csv", dtype=str, keep_default_na=False)
            assert "masked" not in set(t2.analytic_n)
            f.loc[f.step.eq("energy_within_bounds"), "n"] = "1200"
            f.to_csv(dst / "S06" / "flow.csv", index=False)
            qa = check_export(src, dst, 5)
            assert not qa["ok"]


def test_p30_cross_file_sum_cannot_pin_a_masked_cell():
    from koges_fruit_t2dm.export import Pack, determined, relations
    with tempfile.TemporaryDirectory() as tmp:
        src = _flow_pack(Path(tmp), 3)
        from koges_fruit_t2dm.export import _load
        pk = Pack(_load(src))
        eqs, _, _ = relations(pk)
        rel = "S06/flow.csv"
        d = pk.tables[rel]
        cap = int(d.index[d.step.eq("ffq_a_within_cap")][0])
        an = int(d.index[d.step.eq("analytic")][0])
        assert any({c[0] for c, _ in eq} == {rel, "S06/table2_counts.csv"} for eq in eqs)
        masked = {(rel, cap, "excluded"): "masked_small", (rel, cap, "n"): "masked_complement"}
        assert (rel, cap, "excluded") in determined(pk, eqs, masked, 5)
        assert an != cap


if __name__ == "__main__":
    tests =[(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    bad = 0
    for name, fn in tests:
        try:
            fn()
            print("ok ", name)
        except Exception as e:
            bad += 1
            print("BAD", name, type(e).__name__, e)
    print(f"\n{len(tests) - bad}/{len(tests)} passed")
    sys.exit(1 if bad else 0)
