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
        "energy": 2000.0, "male": 1.0,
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
    X.quintiles = lambda x: pd.Series(1, index=x.index)
    try:
        return select(frame, st, cov)
    finally:
        X.quintiles = real


def test_quintiles_keep_ties_together_and_ignore_row_order():
    rng = np.random.default_rng(3)
    x = pd.Series(rng.integers(0, 40, 1000).astype(float),
                  index=pd.Index([f"P{i}" for i in range(1000)]))
    q = X.quintiles(x)
    assert sorted(q.unique()) == [1, 2, 3, 4, 5]
    assert x.groupby(x).apply(lambda v: q[v.index].nunique()).max() == 1
    assert (x.groupby(q).max().to_numpy()[:-1] < x.groupby(q).min().to_numpy()[1:]).all()
    shuffled = x.sample(frac=1, random_state=1)
    shuffled.index = [f"R{i}" for i in range(1000)]
    assert X.quintiles(shuffled).value_counts().sort_index().tolist() == \
        q.value_counts().sort_index().tolist()
    try:
        X.quintiles(pd.Series([1.0, 2.0, 2.0, 3.0, 3.0]))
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
