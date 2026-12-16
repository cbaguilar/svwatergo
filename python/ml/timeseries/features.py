"""Timeseries feature selection, time-cyclic features, and mixed-task prep."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .results import TIME_CYC_COLUMNS

try:
    from python.analytics.window_features.specs import PIPELINES
except ImportError:  # direct script/package edge
    from window_features.specs import PIPELINES


def _parse_duration_seconds(text: str) -> int:
    s = str(text).strip().lower()
    if not s:
        raise ValueError("Duration is empty")
    mult = 1
    if s.endswith("ms"):
        return max(1, int(round(float(s[:-2]) / 1000.0)))
    if s.endswith("s"):
        mult = 1
        s = s[:-1]
    elif s.endswith("m"):
        mult = 60
        s = s[:-1]
    elif s.endswith("h"):
        mult = 3600
        s = s[:-1]
    elif s.endswith("d"):
        mult = 86400
        s = s[:-1]
    return int(round(float(s) * mult))

def _infer_sample_period_seconds(ts: pd.Series) -> float:
    if pd.api.types.is_datetime64_any_dtype(ts):
        v = ts.astype("int64").to_numpy(dtype=np.int64)
        diffs = np.diff(v)
        diffs = diffs[diffs > 0]
        if diffs.size == 0:
            raise ValueError("Cannot infer sample period from datetime timestamp column")
        return float(np.median(diffs) / 1e9)
    vals = pd.to_numeric(ts, errors="coerce").to_numpy(dtype=np.float64)
    diffs = np.diff(vals)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if diffs.size == 0:
        raise ValueError("Cannot infer sample period from numeric timestamp column")
    return float(np.median(diffs))

def _time_seconds(ts: pd.Series) -> np.ndarray:
    if pd.api.types.is_datetime64_any_dtype(ts):
        return (ts.astype("int64").to_numpy(dtype=np.float64) / 1e9)
    return pd.to_numeric(ts, errors="coerce").to_numpy(dtype=np.float64)

def _add_time_cyc_features(df: pd.DataFrame, *, timestamp_col: str) -> pd.DataFrame:
    out = df.copy()
    if timestamp_col not in out.columns:
        return out
    ts = out[timestamp_col]
    if not pd.api.types.is_datetime64_any_dtype(ts):
        ts_try = pd.to_datetime(ts, errors="coerce", utc=True)
        if ts_try.notna().mean() <= 0.9:
            return out
        out[timestamp_col] = ts_try
        ts = out[timestamp_col]

    hour = ts.dt.hour.astype("float64")
    minute = ts.dt.minute.astype("float64")
    second = ts.dt.second.astype("float64")
    sec_of_day = (hour * 3600.0) + (minute * 60.0) + second
    frac_day = sec_of_day / 86400.0
    dow = ts.dt.dayofweek.astype("float64")
    frac_week = dow / 7.0

    out["time_hour_sin"] = np.sin(2.0 * np.pi * frac_day).astype(np.float32)
    out["time_hour_cos"] = np.cos(2.0 * np.pi * frac_day).astype(np.float32)
    out["time_dow_sin"] = np.sin(2.0 * np.pi * frac_week).astype(np.float32)
    out["time_dow_cos"] = np.cos(2.0 * np.pi * frac_week).astype(np.float32)
    return out

def _is_excluded_auto_feature(col: str) -> bool:
    c = str(col).strip().lower()
    if not c:
        return True
    if c == "powermeter":
        return True
    if c.startswith("total"):
        return True
    if c.startswith("daily"):
        return True
    return False

def _select_auto_feature_columns(
    df: pd.DataFrame,
    *,
    timestamp_col: str,
    group_col: str,
) -> Tuple[List[str], List[str]]:
    blocked = {str(timestamp_col)}
    if group_col:
        blocked.add(str(group_col))

    cols: List[str] = []
    excluded: List[str] = []
    for c in df.columns:
        cs = str(c)
        if cs in blocked:
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        if _is_excluded_auto_feature(cs):
            excluded.append(cs)
            continue
        cols.append(cs)
    return cols, excluded

def _is_binary_like_series(s: pd.Series) -> bool:
    vals = pd.to_numeric(s, errors="coerce").dropna()
    if len(vals) == 0:
        return False
    uniq = np.unique(vals.to_numpy(dtype=np.float64))
    return bool(np.all(np.isin(uniq, np.asarray([0.0, 1.0], dtype=np.float64))))

def _prepare_mixed_task_frame(
    df: pd.DataFrame,
    *,
    selected_cols: Sequence[str],
    state_col: str = "state",
    word_cols: Sequence[str] = ("alarmword", "warnword0", "warnword1"),
    word_num_bits: int = 16,
    spec: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    out = df.copy()
    if spec is None:
        sel = [str(c) for c in selected_cols]
        reg_cols: List[str] = []
        binary_cols: List[str] = []
        time_cols: List[str] = [c for c in sel if c in TIME_CYC_COLUMNS]
        use_state_col = str(state_col) if str(state_col) in sel else ""
        use_word_cols = [c for c in word_cols if c in sel]
        for c in sel:
            if c in time_cols or c in use_word_cols or c == use_state_col:
                continue
            if _is_binary_like_series(out[c]):
                binary_cols.append(c)
            else:
                reg_cols.append(c)
        state_classes: List[int] = []
        if use_state_col:
            s = pd.to_numeric(out[use_state_col], errors="coerce").dropna().astype(int)
            state_classes = sorted(s.unique().tolist())
        spec = {
            "input_feature_cols": [],
            "reg_target_cols": reg_cols,
            "binary_target_cols": binary_cols,
            "time_feature_cols": time_cols,
            "state_target_col": use_state_col,
            "state_classes": state_classes,
            "word_cols": use_word_cols,
            "word_num_bits": int(word_num_bits),
            "mixed_targets": True,
        }
    else:
        spec = dict(spec)
        spec["reg_target_cols"] = [
            str(c) for c in spec.get("reg_target_cols", [])
            if str(c) not in TIME_CYC_COLUMNS
        ]
        spec["binary_target_cols"] = [
            str(c) for c in spec.get("binary_target_cols", [])
            if str(c) not in TIME_CYC_COLUMNS
        ]
        if str(spec.get("state_target_col", "")).strip() in TIME_CYC_COLUMNS:
            spec["state_target_col"] = ""

    input_cols: List[str] = []
    for c in spec.get("reg_target_cols", []):
        if c in out.columns:
            input_cols.append(str(c))
    for c in spec.get("binary_target_cols", []):
        if c in out.columns:
            input_cols.append(str(c))
    for c in spec.get("input_only_feature_cols", []):
        if c in out.columns:
            input_cols.append(str(c))
    for c in spec.get("time_feature_cols", []):
        if c in out.columns:
            input_cols.append(str(c))

    state_onehot_cols: List[str] = []
    state_target_col = str(spec.get("state_target_col", "")).strip()
    state_classes = [int(x) for x in spec.get("state_classes", [])]
    if state_target_col and state_target_col in out.columns:
        state_ser = pd.to_numeric(out[state_target_col], errors="coerce")
        for cls in state_classes:
            col = f"{state_target_col}__onehot_{int(cls)}"
            out[col] = (state_ser == int(cls)).astype(np.float32)
            state_onehot_cols.append(col)
            input_cols.append(col)

    word_bit_cols: List[str] = []
    for word_col in [str(c) for c in spec.get("word_cols", [])]:
        if word_col not in out.columns:
            continue
        vals = pd.to_numeric(out[word_col], errors="coerce").fillna(0).astype(np.int64)
        for bit in range(int(spec.get("word_num_bits", 16))):
            col = f"{word_col}__bit_{int(bit):02d}"
            out[col] = ((vals.to_numpy(dtype=np.int64) >> int(bit)) & 1).astype(np.float32)
            word_bit_cols.append(col)
            input_cols.append(col)

    spec["input_feature_cols"] = input_cols
    spec["input_only_feature_cols"] = [
        str(c) for c in list(spec.get("input_only_feature_cols", []))
    ]
    spec["state_onehot_input_cols"] = state_onehot_cols
    spec["word_bit_input_cols"] = word_bit_cols
    return out, spec

def resolve_timeseries_feature_columns(
    df: pd.DataFrame,
    *,
    timestamp_col: str,
    group_col: str,
    feature_cols: Optional[Sequence[str]] = None,
    feature_preset: str = "auto",
    site: str = "",
) -> Tuple[List[str], List[str]]:
    preset = str(feature_preset).strip().lower() or "auto"
    if feature_cols:
        cols = [str(c) for c in feature_cols if str(c) in df.columns]
        missing = [str(c) for c in feature_cols if str(c) not in df.columns]
        if missing:
            raise ValueError(f"feature_cols missing from dataframe: {', '.join(missing)}")
        return cols, []

    if preset == "auto":
        return _select_auto_feature_columns(
            df,
            timestamp_col=timestamp_col,
            group_col=group_col,
        )

    site_key = str(site).strip().lower()
    if not site_key:
        raise ValueError(f"feature_preset={preset!r} requires --site")

    if preset == "raw":
        expected = expected_plc_raw_feature_columns(site=site_key)
    elif preset == "window":
        expected = expected_plc_window_feature_columns(site=site_key)
    else:
        raise ValueError(f"Unsupported feature_preset: {feature_preset!r}")

    cols = [c for c in expected if c in df.columns]
    missing = [c for c in expected if c not in df.columns]
    if not cols:
        raise ValueError(
            f"feature_preset={preset!r} resolved no columns for site={site_key}. "
            f"Expected examples: {', '.join(expected[:8])}"
        )
    return cols, missing

def expected_plc_window_feature_columns(
    *,
    site: str,
    include_last: bool = False,
    include_transition_age: bool = True,
) -> List[str]:
    try:
        from python.analytics.window_features.specs import PIPELINES  # type: ignore
    except Exception as e:
        raise RuntimeError(
            f"Unable to import PLC window feature specs: {e}. "
            "Expected module: python.analytics.window_features.specs"
        ) from e

    site_key = str(site).strip().lower()
    spec = PIPELINES.get(site_key)
    if spec is None:
        raise ValueError(f"Unknown site {site!r}. Known sites: {sorted(PIPELINES)}")

    cols: List[str] = []
    for c in sorted(spec.continuous):
        cols.append(f"{c}__mean_tw")
        cols.append(f"{c}__d1")
        if include_last:
            cols.append(f"{c}__last")
    for b in sorted(spec.boolean):
        cols.append(f"{b}__duty")
        cols.append(f"{b}__transitions")
        if include_last:
            cols.append(f"{b}__last")
    for d in sorted(spec.discrete):
        cols.append(f"{d}__mode_tw")
        cols.append(f"{d}__transitions")
        if include_last:
            cols.append(f"{d}__last")

    if include_transition_age:
        cols.extend(
            [
                "state__sec_since_transition",
                "ropumprun__sec_since_transition",
                "deliveryrun__sec_since_transition",
            ]
        )
    return cols

def expected_plc_raw_feature_columns(*, site: str) -> List[str]:
    try:
        from python.analytics.window_features.specs import PIPELINES  # type: ignore
    except Exception as e:
        raise RuntimeError(
            f"Unable to import PLC specs: {e}. "
            "Expected module: python.analytics.window_features.specs"
        ) from e

    site_key = str(site).strip().lower()
    spec = PIPELINES.get(site_key)
    if spec is None:
        raise ValueError(f"Unknown site {site!r}. Known sites: {sorted(PIPELINES)}")
    return sorted(list(spec.continuous) + list(spec.boolean) + list(spec.discrete))

def _log_progress(msg: str) -> None:
    print(msg, flush=True)
