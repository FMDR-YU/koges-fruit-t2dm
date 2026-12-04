from __future__ import annotations

import csv
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd


class InputError(ValueError):
    pass


def _norm_id(s: pd.Series) -> pd.Series:
    x = s.astype("string").str.strip()
    return x.str.replace(r"\.0$", "", regex=True)


def check_unique(index: pd.Index, where: str) -> None:
    if index.isna().any() or (index == "").any():
        raise InputError(f"Missing participant key in {where}")
    if not index.is_unique:
        dup = int(index.duplicated().sum())
        raise InputError(f"Duplicated participant key in {where} ({dup} duplicates)")


class Source:

    def __init__(self, inp: dict):
        self.kind = inp["kind"]
        self.id_column = str(inp["id_column"]).upper()
        self.encoding = inp.get("encoding", "utf-8-sig")
        self.chunksize = int(inp.get("sas_chunksize", 20000))
        if self.kind == "csv_dir":
            self.root = Path(inp["data_dir"])
            if not self.root.is_dir():
                raise InputError("data_dir is not a folder")
        else:
            self.files = {k.upper(): ([v] if isinstance(v, str) else list(v))
                          for k, v in inp["files"].items()}
        self._headers: dict[str, dict] = {}
        self._ambiguous: dict[str, set] = {}
        self._ids: dict[str, pd.Index] = {}
        self.read_log: list[dict] = []

    def _paths(self, wave: str) -> list[Path]:
        if self.kind == "csv_dir":
            return sorted(p for p in self.root.glob(f"{wave.lower()}_*.csv") if p.is_file())
        return [Path(p) for p in self.files.get(wave.upper(), [])]

    @staticmethod
    def _columns(path: Path, encoding: str) -> list[str]:
        suf = path.suffix.lower()
        if suf == ".parquet":
            import pyarrow.parquet as pq
            return list(pq.read_schema(path).names)
        if suf == ".sas7bdat":
            it = pd.read_sas(path, format="sas7bdat", encoding=encoding, chunksize=1)
            cols = list(next(iter(it)).columns)
            it.close()
            return cols
        sep = "\t" if suf in (".tsv", ".txt") else ","
        with path.open(encoding=encoding, newline="") as f:
            return next(csv.reader(f, delimiter=sep))

    def headers(self, wave: str) -> dict:
        w = wave.upper()
        if w not in self._headers:
            result: dict = {}
            for p in self._paths(w):
                for raw in self._columns(p, self.encoding):
                    key = str(raw).strip().upper()
                    if key == self.id_column:
                        continue
                    if key in result and self.kind == "csv_dir":
                        self._ambiguous.setdefault(w, set()).add(key)
                    result.setdefault(key, (p, raw))
            self._headers[w] = result
        return self._headers[w]

    def locate(self, wave: str, name: str) -> str | None:
        h = self.headers(wave)
        for k in (f"{wave}_{name}".upper(), name.upper()):
            if k in h:
                if k in self._ambiguous.get(wave.upper(), ()):
                    raise InputError(f"Variable {k} appears in more than one {wave} file")
                return k
        return None

    def has_wave(self, wave: str) -> bool:
        return bool(self._paths(wave.upper()))

    def _read_file(self, path: Path, raw_cols: list[str]) -> pd.DataFrame:
        suf = path.suffix.lower()
        id_raw = next(c for c in self._columns(path, self.encoding)
                      if str(c).strip().upper() == self.id_column)
        cols = [id_raw, *raw_cols]
        if suf == ".parquet":
            df = pd.read_parquet(path, columns=cols)
        elif suf == ".sas7bdat":
            parts = []
            with pd.read_sas(path, format="sas7bdat", encoding=self.encoding,
                             chunksize=self.chunksize) as it:
                for chunk in it:
                    parts.append(chunk[cols])
            df = pd.concat(parts, ignore_index=True)
        else:
            sep = "\t" if suf in (".tsv", ".txt") else ","
            df = pd.read_csv(path, sep=sep, usecols=cols, dtype={id_raw: "string"},
                             encoding=self.encoding, low_memory=False)
        df.index = pd.Index(_norm_id(df.pop(id_raw)), name="ID")
        check_unique(df.index, f"{path.name}")
        self.read_log.append({"file": path.name, "rows": int(len(df)), "columns": len(raw_cols)})
        return df

    def ids(self, wave: str) -> pd.Index:
        if wave.upper() in self._ids:
            return self._ids[wave.upper()]
        paths = self._paths(wave.upper())
        if not paths:
            raise InputError(f"No input files for wave {wave}")
        first = paths[0]
        if self.kind == "csv_dir":
            exam = [p for p in paths if "_01_" in p.name.lower()]
            first = exam[0] if exam else first
        self._ids[wave.upper()] = self._read_file(first, []).index
        return self._ids[wave.upper()]

    def read(self, wave: str, keys: list[str]) -> pd.DataFrame:
        h = self.headers(wave)
        by_file: dict[Path, dict] = {}
        for k in dict.fromkeys(keys):
            p, raw = h[k]
            by_file.setdefault(p, {})[raw] = k
        out = pd.DataFrame(index=self.ids(wave))
        for p, colmap in by_file.items():
            df = self._read_file(p, list(colmap)).rename(columns=colmap)
            extra = df.index.difference(out.index)
            if len(extra):
                raise InputError(f"{p.name}: {len(extra)} keys not in the {wave} examinee list")
            out = out.join(df, how="left", validate="one_to_one")
        return out


class Wave:

    def __init__(self, source: Source, wave: str, names: list[str]):
        from .normalize import clean
        self.w = wave.upper()
        self.cohort = self.w[:2]
        self.number = int(self.w[2:])
        self.source = source
        self._clean = clean
        found = {n: source.locate(self.w, n) for n in dict.fromkeys(names)}
        self.missing_names = sorted(n for n, k in found.items() if k is None)
        self.keys = {n: k for n, k in found.items() if k is not None}
        self.data = source.read(self.w, list(self.keys.values()))
        self.data.index.name = "ID"

    @cached_property
    def index(self) -> pd.Index:
        return self.data.index

    def blank(self) -> pd.Series:
        return pd.Series(np.nan, index=self.index, dtype=float)

    def has(self, name: str) -> bool:
        return name in self.keys

    def val(self, *names, allowed=None, bounds=None, required=False) -> pd.Series:
        for n in names:
            if n in self.keys:
                return self._clean(self.data[self.keys[n]], allowed=allowed, bounds=bounds)
        if required:
            raise InputError(f"Required variable absent in {self.w}: {' / '.join(names)}")
        return self.blank()

    def yes(self, names) -> pd.Series:
        rows = [self.val(n, allowed=[1, 2]) for n in names]
        if not rows:
            return pd.Series(False, index=self.index)
        return pd.concat(rows, axis=1).eq(2).any(axis=1)

    def answered(self, names) -> pd.Series:
        rows = [self.val(n, allowed=[1, 2]) for n in names]
        if not rows:
            return pd.Series(False, index=self.index)
        return pd.concat(rows, axis=1).notna().any(axis=1)

    def month(self) -> pd.Series:
        from .normalize import month_index
        for n in ("EDATE", f"EDATE{self.number}"):
            if n in self.keys:
                return month_index(self.data[self.keys[n]])
        return self.blank()
