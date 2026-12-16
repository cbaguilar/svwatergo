"""Shared PLC path/site/label helpers for analytics scripts."""
from __future__ import annotations

import glob
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd


def _default_globs_twin(globs: Sequence[str] | None) -> List[str]:
    return list(globs) if globs else ["data/raw/plc/*/date=*/data.parquet"]

def _expand(globs: Sequence[str]) -> List[Path]:
    out: List[Path] = []
    for g in globs:
        out.extend(Path(p) for p in sorted(glob.glob(g, recursive=True)))
    return sorted(set(out))

def _site_from_path(path: Path) -> str:
    parts = path.parts
    if "plc" not in parts:
        return ""
    i = parts.index("plc")
    if i + 1 >= len(parts):
        return ""
    raw = parts[i + 1].strip().lower()
    return raw.split("=", 1)[1] if raw.startswith("site=") else raw

def _as_binary(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.astype(int)
    x = pd.to_numeric(s, errors="coerce")
    return (x.fillna(0.0) > 0).astype(int)

def _default_globs_plc(input_globs: Optional[Sequence[str]]) -> List[str]:
    if input_globs:
        return list(input_globs)
    return ["data/raw/plc/*/date=*/data.parquet"]
