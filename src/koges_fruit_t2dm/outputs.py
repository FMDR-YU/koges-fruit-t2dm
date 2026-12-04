from __future__ import annotations

import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

COUNT_HINTS = ("n", "events", "count", "cc_n", "cc_events", "analytic_n", "analytic_events",
               "n_q5", "events_q5", "n_quintile", "events_quintile", "n_valid", "missing",
               "n_total", "complete_cases")


def _is_count(col: str) -> bool:
    return col in COUNT_HINTS or col.startswith(("n_", "events_")) or col.endswith(("_n", "_events"))


class Emitter:
    def __init__(self, emit_dir: str | Path, small_cell: int = 5):
        self.root = Path(emit_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        if any(self.root.iterdir()):
            raise SystemExit("emit-dir must be empty (outputs are never overwritten)")
        self.small_cell = small_cell
        self.files: list[dict] = []
        self.flags: list[dict] = []

    def table(self, scenario: str, name: str, df: pd.DataFrame) -> None:
        if df is None or len(df) == 0:
            return
        folder = self.root / scenario
        folder.mkdir(exist_ok=True)
        path = folder / f"{name}.csv"
        df.to_csv(path, index=False, float_format="%.6g", encoding="utf-8", lineterminator="\n")
        self.files.append({"file": f"{scenario}/{name}.csv", "rows": int(len(df)),
                           "columns": list(map(str, df.columns))})
        for col in df.columns:
            if not _is_count(str(col)):
                continue
            v = pd.to_numeric(df[col], errors="coerce")
            bad = v.gt(0) & v.lt(self.small_cell)
            for i in np.flatnonzero(bad.to_numpy()):
                self.flags.append({"file": f"{scenario}/{name}.csv", "row": int(i) + 2,
                                   "column": str(col), "value": int(v.iat[i])})

    def json(self, name: str, obj) -> None:
        path = self.root / name
        path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_default), encoding="utf-8",
                        newline="\n")
        self.files.append({"file": name})

    def finish(self, manifest: dict) -> None:
        if self.flags:
            pd.DataFrame(self.flags).to_csv(self.root / "small_cells.csv", index=False, lineterminator="\n")
            self.files.append({"file": "small_cells.csv", "rows": len(self.flags)})
        manifest["outputs"] = self.files
        manifest["small_cell_threshold"] = self.small_cell
        manifest["small_cell_flags"] = len(self.flags)
        (self.root / "manifest.json").write_text(
            json.dumps(manifest, indent=1, ensure_ascii=False, default=_default), encoding="utf-8",
            newline="\n")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def environment() -> dict:
    import lifelines
    import scipy
    import statsmodels
    from . import __version__
    return {"package": __version__, "python": platform.python_version(),
            "pandas": pd.__version__, "numpy": np.__version__, "lifelines": lifelines.__version__,
            "statsmodels": statsmodels.__version__, "scipy": scipy.__version__,
            "run_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d")}


def _put(out: dict, key: str, value) -> None:
    if value is None:
        return
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return
        value = float(value)
    elif isinstance(value, (np.integer,)):
        value = int(value)
    elif isinstance(value, (np.bool_,)):
        value = bool(value)
    out[key] = value


def flatten(out: dict, prefix: str, df: pd.DataFrame, keys: list[str], values: list[str],
            sources: dict | None = None, file: str | None = None, where=None) -> None:
    if df is None or len(df) == 0:
        return
    keep = np.ones(len(df), bool) if where is None else np.asarray(where, bool)
    for pos, r in enumerate(df.to_dict("records")):
        if not keep[pos]:
            continue
        stem = ".".join([prefix] + [str(r[k]) for k in keys if k in r and r[k] is not None
                                    and not (isinstance(r[k], float) and math.isnan(r[k]))])
        for v in values:
            if v in r:
                key = f"{stem}.{v}"
                _put(out, key, r[v])
                if sources is not None and file and key in out:
                    sources[key] = {"file": file, "row": pos + 2, "column": v}
