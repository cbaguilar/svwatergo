"""Shared plotting/table-label helpers for analytics scripts."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from python.analytics.site_alias import alias_site_names


def _parse_label_map(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for part in str(text or "").split(","):
        part = part.strip()
        if not part or "=" not in part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out

def _sanitize_label(text: str) -> str:
    s = str(text)
    replacements = [
        ("pryor_farms", "Site C"),
        ("pryorfarm", "Site C"),
        ("pryor farms", "Site C"),
        ("santa_teresa", "Site B"),
        ("santateresa", "Site B"),
        ("santa teresa", "Site B"),
        ("bluerock", "Site A"),
    ]
    lower = s.lower()
    for old, new in replacements:
        if old in lower:
            idx = lower.find(old)
            s = s[:idx] + new + s[idx + len(old) :]
            lower = s.lower()
    return s

def _apply_labels(df: pd.DataFrame, *, train_col: str, eval_col: str, label_map: Dict[str, str]) -> pd.DataFrame:
    out = df.copy()
    out[train_col] = out[train_col].astype(str).map(lambda x: _sanitize_label(label_map.get(x, x)))
    out[eval_col] = out[eval_col].astype(str).map(lambda x: _sanitize_label(label_map.get(x, x)))
    return out

def _drop_all_na_axes(data: pd.DataFrame) -> pd.DataFrame:
    keep_rows = ~data.isna().all(axis=1)
    keep_cols = ~data.isna().all(axis=0)
    return data.loc[keep_rows, keep_cols]

def _axis_limits(df: pd.DataFrame, cols: list[str], q0: float, q1: float):
    x0, x1 = np.percentile(pd.to_numeric(df[cols[0]], errors="coerce").dropna(), [q0, q1])
    y0, y1 = np.percentile(pd.to_numeric(df[cols[1]], errors="coerce").dropna(), [q0, q1])
    if len(cols) >= 3:
        z0, z1 = np.percentile(pd.to_numeric(df[cols[2]], errors="coerce").dropna(), [q0, q1])
        return float(x0), float(x1), float(y0), float(y1), float(z0), float(z1)
    return float(x0), float(x1), float(y0), float(y1), None, None

def _is_categorical(series: pd.Series, categorical_max_unique: int) -> bool:
    if not pd.api.types.is_numeric_dtype(series):
        return True
    return 0 < int(series.nunique(dropna=True)) <= int(categorical_max_unique)

def _state_label_for_value(col: str, value: object) -> str:
    col_l = str(col).lower()
    if not (col_l.startswith("state__") or col_l == "state"):
        return alias_site_names(str(value))
    try:
        iv = int(float(value))
    except Exception:
        return alias_site_names(str(value))
    labels = {
        0: "0 RO Off",
        1: "1 EStop Pressed",
        2: "2 RO Running",
        3: "3 Standby",
        4: "4 Feed Flush",
        5: "5 Permeate Flush",
        8: "8 MMF Flush",
    }
    return labels.get(iv, alias_site_names(str(iv)))
