"""Multitask embedding loading, target coercion, and PLC-PCA target prep."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from sklearn.decomposition import PCA
except Exception as e:
    raise RuntimeError("Missing scikit-learn. Install: pip install scikit-learn") from e


def _load_precomputed_embeddings(
    *,
    embeddings_npz: Optional[Sequence[Path]],
    embeddings_key: str,
    expected_rows: int,
    dataset_row_counts: Optional[Sequence[int]],
) -> Optional[np.ndarray]:
    paths = [Path(p) for p in (embeddings_npz or [])]
    if not paths:
        return None
    emb_key = str(embeddings_key or "embeddings").strip() or "embeddings"
    if len(paths) == 1:
        z = np.load(str(paths[0]))
        if emb_key not in z.files:
            raise ValueError(f"Embeddings key {emb_key!r} not found in {paths[0]}. Available: {list(z.files)}")
        X_emb = np.asarray(z[emb_key], dtype=np.float32)
        if int(X_emb.shape[0]) != int(expected_rows):
            raise ValueError(
                f"embeddings_npz row mismatch: rows={int(X_emb.shape[0])} expected={int(expected_rows)}. "
                "Use the same dataset rows as the embedding cache."
            )
        print(f"[embed] using precomputed npz -> {paths[0]} key={emb_key} shape={tuple(X_emb.shape)}", flush=True)
        return X_emb

    counts = [int(x) for x in (dataset_row_counts or [])]
    if len(counts) != len(paths):
        raise ValueError("dataset_row_counts must match embeddings_npz when multiple embedding caches are provided")
    chunks: List[np.ndarray] = []
    for pth, n_rows in zip(paths, counts):
        z = np.load(str(pth))
        if emb_key not in z.files:
            raise ValueError(f"Embeddings key {emb_key!r} not found in {pth}. Available: {list(z.files)}")
        chunk = np.asarray(z[emb_key], dtype=np.float32)
        if int(chunk.shape[0]) != int(n_rows):
            raise ValueError(
                f"embeddings_npz row mismatch for {pth}: rows={int(chunk.shape[0])} expected={int(n_rows)}"
            )
        chunks.append(chunk)
        print(f"[embed] using precomputed npz -> {pth} key={emb_key} shape={tuple(chunk.shape)}", flush=True)
    X_emb = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
    if int(X_emb.shape[0]) != int(expected_rows):
        raise ValueError(
            f"Concatenated embeddings row mismatch: rows={int(X_emb.shape[0])} expected={int(expected_rows)}"
        )
    return X_emb

def _coerce_binary_targets(
    df: pd.DataFrame,
    *,
    target_cols: Sequence[str],
    positive_threshold: float,
    positive_label: str,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    cols = [str(c).strip() for c in target_cols if str(c).strip()]
    if not cols:
        raise ValueError("target_cols cannot be empty")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing target columns: {', '.join(missing)}")

    Y = np.zeros((len(df), len(cols)), dtype=np.float32)
    for j, c in enumerate(cols):
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            v = pd.to_numeric(s, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            y = (v >= float(positive_threshold)).astype(np.float32)
        else:
            lab = str(positive_label).strip().lower()
            y = s.astype(str).str.strip().str.lower().eq(lab).astype(np.float32).to_numpy()
        Y[:, j] = y
    return Y, {"task": "multilabel", "target_cols": cols, "positive_threshold": float(positive_threshold)}

def _coerce_multiregression_targets(
    df: pd.DataFrame,
    *,
    target_cols: Sequence[str],
) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
    cols = [str(c).strip() for c in target_cols if str(c).strip()]
    if not cols:
        raise ValueError("target_cols cannot be empty for multiregression")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing multiregression target columns: {', '.join(missing)}")
    out = df.copy()
    y_cols: List[np.ndarray] = []
    keep_mask = np.ones(len(out), dtype=bool)
    for c in cols:
        s = pd.to_numeric(out[c], errors="coerce")
        keep_mask &= s.notna().to_numpy()
        y_cols.append(s.to_numpy(dtype=np.float32))
    if int(keep_mask.sum()) <= 0:
        raise ValueError("No valid rows for multiregression target after coercion")
    out = out.loc[keep_mask].reset_index(drop=True)
    Y = np.stack([col[keep_mask] for col in y_cols], axis=1).astype(np.float32)
    return out, Y, {"task": "multiregression", "target_cols": cols, "classes": cols}

def _select_plc_feature_columns(
    df: pd.DataFrame,
    *,
    target_cols: Sequence[str],
    split_col: str,
    dataset_id_col: str,
    split_manifest_id_col: str,
    explicit_cols: Optional[Sequence[str]],
    include_duty_cols: bool,
) -> List[str]:
    default_exclude_regex = [
        # Counter/time-like leak-prone columns.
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
        # Segment/source metadata (non-physical, often leak source/session details).
        r"^source_",
        r"^segment_",
        r"^window_seconds$",
        r"^n_rows$",
        # State/proxy features that are too close to targets.
        r"^state_",
        r"^state__",
        r"^warnword",
        r"^overlap_s_",
        r"^quiet_full$",
        r"^is_transition_segment$",
        r"^transition_count$",
        r"run__transitions$",
        r"__transitions$",
    ]
    excl_regs = [re.compile(p, flags=re.IGNORECASE) for p in default_exclude_regex]

    if explicit_cols:
        cols = [str(c).strip() for c in explicit_cols if str(c).strip()]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"aux_pca_feature_cols missing columns: {', '.join(missing)}")
        keep = []
        for c in cols:
            s = pd.to_numeric(df[c], errors="coerce")
            if int(s.notna().sum()) <= 0:
                continue
            if float(s.std(skipna=True)) <= 0.0:
                continue
            keep.append(c)
        if not keep:
            raise ValueError("Explicit aux PLC feature list had no valid non-constant numeric columns")
        return keep

    excluded = {
        str(split_col),
        str(dataset_id_col),
        str(split_manifest_id_col),
        "mel_shard_local_index",
    }
    excluded.update(str(c) for c in target_cols)

    cols: List[str] = []
    for c in df.columns:
        cs = str(c)
        if cs in excluded:
            continue
        lc = cs.lower()
        if "label" in lc:
            continue
        if (not include_duty_cols) and lc.endswith("_duty"):
            continue
        if any(r.search(cs) for r in excl_regs):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            s = pd.to_numeric(df[c], errors="coerce")
            if int(s.notna().sum()) <= 0:
                continue
            if float(s.std(skipna=True)) <= 0.0:
                continue
            cols.append(cs)
    if not cols:
        raise ValueError("No valid numeric PLC columns for aux PCA")
    return cols

def _fit_pca_targets(
    X: np.ndarray,
    idx_train: np.ndarray,
    *,
    n_components: int,
    variance_ratio: float,
    random_state: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    Xf = np.asarray(X, dtype=np.float32)
    if Xf.ndim != 2:
        Xf = Xf.reshape(Xf.shape[0], -1)
    mu = Xf[idx_train].mean(axis=0, keepdims=True)
    sd = Xf[idx_train].std(axis=0, keepdims=True)
    sd = np.where(sd > 0, sd, 1.0)
    Xn = ((Xf - mu) / sd).astype(np.float32, copy=False)

    var_ratio = float(variance_ratio)
    if var_ratio > 0.0 and var_ratio <= 1.0:
        pca = PCA(n_components=var_ratio, svd_solver="full", random_state=int(random_state))
    else:
        n_max = int(min(int(n_components), Xn[idx_train].shape[0], Xn[idx_train].shape[1]))
        if n_max < 1:
            raise ValueError("Not enough rows/features to fit PCA")
        pca = PCA(n_components=n_max, random_state=int(random_state))
    pca.fit(Xn[idx_train])
    Z = pca.transform(Xn).astype(np.float32, copy=False)
    meta = {
        "mean": mu.squeeze(0).astype(np.float32),
        "std": sd.squeeze(0).astype(np.float32),
        "components": np.asarray(pca.components_, dtype=np.float32),
        "explained_variance": np.asarray(getattr(pca, "explained_variance_", []), dtype=np.float32),
        "explained_variance_ratio": np.asarray(getattr(pca, "explained_variance_ratio_", []), dtype=np.float32),
        "n_components": int(Z.shape[1]),
        "variance_ratio_captured": float(np.sum(getattr(pca, "explained_variance_ratio_", np.asarray([], dtype=np.float64)))),
    }
    return Z, meta

def _combo_label(bits: np.ndarray, target_cols: Sequence[str]) -> str:
    cols = [str(c) for c in target_cols]
    vals = [int(v) for v in np.asarray(bits).astype(int).tolist()]
    if len(cols) == 2:
        c0 = cols[0].lower()
        c1 = cols[1].lower()
        if "ropumprun" in c0 and "deliveryrun" in c1:
            p0 = "producing" if vals[0] == 1 else "not_producing"
            p1 = "delivering" if vals[1] == 1 else "not_delivering"
            return f"{p0}|{p1}"
    return "|".join(f"{c}={v}" for c, v in zip(cols, vals))
