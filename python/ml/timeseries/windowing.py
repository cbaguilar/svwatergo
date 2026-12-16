"""Window indexing, time splits, and forecast metrics."""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .features import _time_seconds


def _build_end_indices(
    df: pd.DataFrame,
    *,
    timestamp_col: str,
    group_col: str,
    lookback: int,
    horizon_steps: int,
    stride: int,
    max_gap_seconds: float,
) -> Tuple[np.ndarray, np.ndarray]:
    times = _time_seconds(df[timestamp_col])
    groups = df[group_col].astype(str).to_numpy() if group_col else np.array(["__all__"] * len(df), dtype=object)

    out_idx: List[int] = []
    out_t: List[float] = []
    start = 0
    n = len(df)
    while start < n:
        g = groups[start]
        end = start + 1
        while end < n and groups[end] == g:
            end += 1

        seg_start = start
        if max_gap_seconds > 0:
            for i in range(start + 1, end):
                if not np.isfinite(times[i - 1]) or not np.isfinite(times[i]) or (times[i] - times[i - 1]) > max_gap_seconds:
                    _append_segment_indices(out_idx, out_t, times, seg_start, i, lookback, horizon_steps, stride)
                    seg_start = i
        _append_segment_indices(out_idx, out_t, times, seg_start, end, lookback, horizon_steps, stride)
        start = end

    if not out_idx:
        raise ValueError("No training samples constructed. Lower --lookback/--horizon or verify timestamp continuity.")
    return np.asarray(out_idx, dtype=np.int64), np.asarray(out_t, dtype=np.float64)

def _append_segment_indices(
    out_idx: List[int],
    out_t: List[float],
    times: np.ndarray,
    seg_start: int,
    seg_end: int,
    lookback: int,
    horizon_steps: int,
    stride: int,
) -> None:
    first_end = seg_start + lookback - 1
    last_end = seg_end - horizon_steps - 1
    if last_end < first_end:
        return
    for e in range(first_end, last_end + 1, max(1, stride)):
        out_idx.append(e)
        out_t.append(float(times[e + horizon_steps]))

def _split_by_time(times: np.ndarray, train_frac: float, val_frac: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(times)
    n = len(order)
    if n < 3:
        raise ValueError("Need at least 3 generated samples to build train/val/test splits")

    n_train = max(1, int(math.floor(n * train_frac)))
    n_val = max(1, int(math.floor(n * val_frac)))
    if n_train + n_val > n - 1:
        overflow = (n_train + n_val) - (n - 1)
        reduce_val = min(overflow, max(0, n_val - 1))
        n_val -= reduce_val
        overflow -= reduce_val
        if overflow > 0:
            n_train = max(1, n_train - overflow)

    tr = order[:n_train]
    va = order[n_train : n_train + n_val]
    te = order[n_train + n_val :]
    if va.size == 0 or te.size == 0:
        raise ValueError("Unable to create non-empty val/test split. Lower lookback/horizon or add more data.")
    return tr.astype(np.int64), va.astype(np.int64), te.astype(np.int64)

def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    mse = float(np.mean(np.square(err)))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    yt = y_true.reshape(-1)
    yp = y_pred.reshape(-1)
    y_mean = float(np.mean(yt))
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - y_mean) ** 2))
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}

def _compute_per_feature_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    feature_names: Sequence[str],
) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    if y_true.ndim != 2 or y_pred.ndim != 2:
        raise ValueError("Per-feature metrics expect 2D arrays shaped [samples, features]")
    for i, c in enumerate(feature_names):
        out[str(c)] = _compute_metrics(
            y_true[:, i : i + 1].astype(np.float32),
            y_pred[:, i : i + 1].astype(np.float32),
        )
    return out
