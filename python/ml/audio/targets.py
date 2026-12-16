"""Target coercion for binary, multiclass, multilabel, and regression audio tasks."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def coerce_target(
    df: pd.DataFrame,
    *,
    target_col: str,
    task: str,
    positive_label: str,
) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
    out = df.copy()
    requested_target_col = str(target_col)
    if requested_target_col not in out.columns:
        cols = [str(c) for c in out.columns]
        lower_to_col = {c.lower(): c for c in cols}
        candidates = [requested_target_col]
        normalized = requested_target_col.replace("___", "__")
        if normalized not in candidates:
            candidates.append(normalized)
        mode_tw_alias = re.sub(r"__([A-Za-z0-9]+)__tw$", r"__\1_tw", requested_target_col)
        if mode_tw_alias not in candidates:
            candidates.append(mode_tw_alias)
        normalized_alias = re.sub(r"__([A-Za-z0-9]+)__tw$", r"__\1_tw", normalized)
        if normalized_alias not in candidates:
            candidates.append(normalized_alias)

        resolved = None
        for cand in candidates:
            if cand in out.columns:
                resolved = cand
                break
            hit = lower_to_col.get(cand.lower())
            if hit is not None:
                resolved = hit
                break
        if resolved is None:
            raise ValueError(f"Target column not found: {requested_target_col}")
        target_col = str(resolved)

    y_meta: Dict[str, Any] = {"target_col": target_col, "task": task}
    if task == "binary":
        ser = out[target_col]
        if pd.api.types.is_numeric_dtype(ser):
            y = pd.to_numeric(ser, errors="coerce")
            mask = y.notna()
            out = out[mask].reset_index(drop=True)
            y = (y[mask].astype(int) > 0).astype("int64").to_numpy()
            y_meta["positive_rule"] = f"{target_col} > 0"
        else:
            s = ser.astype(str)
            mask = ser.notna()
            out = out[mask].reset_index(drop=True)
            y = (s[mask].str.lower() == str(positive_label).lower()).astype("int64").to_numpy()
            y_meta["positive_label"] = positive_label
        return out, y, y_meta

    s = out[target_col].astype("string")
    mask = s.notna()
    out = out[mask].reset_index(drop=True)
    s = s[mask].astype(str)
    classes = sorted(s.unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y = np.asarray([class_to_idx[v] for v in s.tolist()], dtype=np.int64)
    y_meta["classes"] = classes
    return out, y, y_meta


def coerce_multilabel_target(
    df: pd.DataFrame,
    *,
    target_cols: List[str],
    positive_threshold: float,
) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
    out = df.copy()
    if not target_cols:
        raise ValueError("multilabel target_cols cannot be empty")
    missing = [c for c in target_cols if c not in out.columns]
    if missing:
        raise ValueError(f"Missing multilabel target columns: {', '.join(missing)}")
    y_cols: List[np.ndarray] = []
    keep_mask = np.ones(len(out), dtype=bool)
    for c in target_cols:
        s = pd.to_numeric(out[c], errors="coerce")
        keep_mask &= s.notna().to_numpy()
        y_cols.append(np.clip(s.to_numpy(dtype=np.float32), 0.0, 1.0))
    if int(keep_mask.sum()) <= 0:
        raise ValueError("No valid rows for multilabel target after coercion")
    out = out.loc[keep_mask].reset_index(drop=True)
    Y = np.stack([col[keep_mask] for col in y_cols], axis=1).astype(np.float32)
    y_meta: Dict[str, Any] = {
        "task": "multilabel",
        "target_cols": [str(c) for c in target_cols],
        "target_mode": "soft_duty",
        "value_range": [0.0, 1.0],
        "positive_rule_for_metrics": f"value >= {float(positive_threshold)}",
        "classes": [str(c) for c in target_cols],
    }
    return out, Y, y_meta


def coerce_multiregression_target(
    df: pd.DataFrame,
    *,
    target_cols: List[str],
) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
    out = df.copy()
    if not target_cols:
        raise ValueError("multiregression target_cols cannot be empty")
    missing = [c for c in target_cols if c not in out.columns]
    if missing:
        raise ValueError(f"Missing multiregression target columns: {', '.join(missing)}")
    y_cols: List[np.ndarray] = []
    keep_mask = np.ones(len(out), dtype=bool)
    for c in target_cols:
        s = pd.to_numeric(out[c], errors="coerce")
        keep_mask &= s.notna().to_numpy()
        y_cols.append(np.clip(s.to_numpy(dtype=np.float32), 0.0, 1.0))
    if int(keep_mask.sum()) <= 0:
        raise ValueError("No valid rows for multiregression target after coercion")
    out = out.loc[keep_mask].reset_index(drop=True)
    Y = np.stack([col[keep_mask] for col in y_cols], axis=1).astype(np.float32)
    y_meta: Dict[str, Any] = {
        "task": "multiregression",
        "target_cols": [str(c) for c in target_cols],
        "classes": [str(c) for c in target_cols],
        "value_range": [0.0, 1.0],
    }
    return out, Y, y_meta
