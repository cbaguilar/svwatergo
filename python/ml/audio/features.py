"""Feature-column selection helpers for audio auxiliary targets."""
from __future__ import annotations

import re
from typing import List, Optional

import pandas as pd


def select_aux_window_feature_columns(
    df: pd.DataFrame,
    *,
    target_col: str,
    target_cols: Optional[List[str]],
    split_col: str,
    dataset_id_col: str,
    split_manifest_id_col: str,
    explicit_cols: Optional[List[str]],
) -> List[str]:
    # Mirror window_pca defaults for monotonic/counter-ish columns and extend
    # with time-like fields that can leak ordering/session position.
    default_exclude_regex = [
        r"^total",
        r"^daily",
        r"^powermeter__(?!d1$)",
        r"__last$",
        r"(^|__)time($|__|_)",
        r"(^|__)timestamp($|__|_)",
        r"(^|__)date($|__|_)",
        r"(^|__)hour($|__|_)",
        r"(^|__)minute($|__|_)",
        r"(^|__)second($|__|_)",
        r"(^|__)elapsed($|__|_)",
        r"(^|__)uptime($|__|_)",
        r"(^|__)age($|__|_)",
        r"(^|__)seq($|__|_)",
        r"(^|__)index($|__|_)",
    ]
    excl_regs = [re.compile(p, flags=re.IGNORECASE) for p in default_exclude_regex]

    if explicit_cols:
        missing = [c for c in explicit_cols if c not in df.columns]
        if missing:
            raise ValueError(f"aux_pca_feature_cols missing columns: {', '.join(missing)}")
        cols = list(explicit_cols)
    else:
        cols = []
        excluded = {
            str(target_col),
            str(split_col),
            str(dataset_id_col),
            str(split_manifest_id_col),
            "mel_shard_local_index",
        }
        excluded.update(str(c) for c in (target_cols or []))
        for c in df.columns:
            cs = str(c)
            if cs in excluded:
                continue
            lc = cs.lower()
            if "label" in lc or lc.endswith("_duty"):
                continue
            if any(r.search(cs) for r in excl_regs):
                continue
            if pd.api.types.is_numeric_dtype(df[c]):
                cols.append(cs)
    if not cols:
        raise ValueError("No numeric window feature columns available for aux PCA target.")
    keep: List[str] = []
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce")
        if int(s.notna().sum()) <= 0:
            continue
        if float(s.std(skipna=True)) <= 0.0:
            continue
        keep.append(str(c))
    if not keep:
        raise ValueError("All aux PCA feature columns were empty or constant.")
    return keep
