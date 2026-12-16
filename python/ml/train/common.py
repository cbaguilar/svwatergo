"""Shared helpers for audio/PLC dataset preparation and training.

Keeping these in one place prevents subtle drift between the PCA/SVM,
Tiny-CNN, pretrained-embedding, and analysis code paths.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def sample_rows(df: pd.DataFrame, limit: int, mode: str) -> pd.DataFrame:
    if limit <= 0 or limit >= len(df):
        return df
    if mode == "random":
        return df.sample(n=limit, random_state=42)
    return df.head(limit)


def load_mels_from_manifest_rows(df: pd.DataFrame) -> np.ndarray:
    missing = [c for c in ("mel_shard_path", "mel_shard_local_index") if c not in df.columns]
    if missing:
        raise ValueError(f"Manifest missing mel columns: {', '.join(missing)}")
    grouped = df.groupby("mel_shard_path", sort=False)
    chunks: List[np.ndarray] = []
    for shard_path, group in grouped:
        with np.load(str(shard_path)) as archive:
            key = "mel" if "mel" in archive.files else archive.files[0]
            mel = archive[key]
        idx = group["mel_shard_local_index"].astype(int).to_numpy()
        chunks.append(mel[idx])
    if not chunks:
        raise ValueError("No mel chunks loaded from dataset rows.")
    X = np.concatenate(chunks, axis=0)
    if X.ndim != 3:
        raise ValueError(f"Expected 3D mel tensor, got {X.shape}")
    return X


def coerce_audio_path_column(
    df: pd.DataFrame,
    audio_path_col: str,
    *,
    require_all: bool = True,
) -> pd.Series:
    col = str(audio_path_col).strip()
    if col and col in df.columns:
        s = df[col].astype("string")
    else:
        fallback = next(
            (c for c in ("segment_path", "audio_path", "wav_path", "path") if c in df.columns),
            None,
        )
        if fallback is None:
            raise ValueError(
                "No audio path column found. Pass audio_path_col and ensure dataset has path strings."
            )
        s = df[fallback].astype("string")
    mask = s.notna() & (s.astype(str).str.len() > 0)
    n_valid = int(mask.sum())
    if require_all and n_valid != len(df):
        raise ValueError("Dataset contains empty audio paths; cannot build mel training input")
    if n_valid <= 0:
        raise ValueError("No non-empty audio paths in dataset")
    return s.astype(str)


def resolve_state_unknown_col(columns: Sequence[Any], requested: str) -> Optional[str]:
    cols = [str(c) for c in columns]
    req = str(requested or "").strip()
    candidates: List[str] = []
    for x in (req, "state_unknown", "state__unknown", "unknown_state", "stateunknown"):
        xs = str(x).strip()
        if xs and xs not in candidates:
            candidates.append(xs)
    for cand in candidates:
        if cand in cols:
            return cand
    lower_to_col = {c.lower(): c for c in cols}
    for cand in candidates:
        hit = lower_to_col.get(cand.lower())
        if hit:
            return hit
    return None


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


def normalize_split_value(v: Any) -> str:
    s = str(v).strip().lower()
    if s in {"train", "training"}:
        return "train"
    if s in {"test", "testing"}:
        return "test"
    if s in {"val", "valid", "validation", "eval"}:
        return "val"
    return s


def normalize_primary_class_alias(v: str) -> str:
    return str(v).strip()


def attach_split_labels(
    df: pd.DataFrame,
    *,
    split_manifest_df: Optional[pd.DataFrame],
    split_col: str,
    dataset_id_col: str,
    split_manifest_id_col: str,
) -> Tuple[pd.DataFrame, Optional[pd.Series], str]:
    out = df.copy()

    if split_manifest_df is not None:
        sm = split_manifest_df.copy()
        if split_col not in sm.columns:
            raise ValueError(f"Split manifest missing split column: {split_col}")

        if dataset_id_col in out.columns and split_manifest_id_col in sm.columns:
            keep = sm[[split_manifest_id_col, split_col]].drop_duplicates(
                subset=[split_manifest_id_col], keep="last"
            )
            out = out.merge(
                keep.rename(columns={split_manifest_id_col: dataset_id_col, split_col: "__split"}),
                on=dataset_id_col,
                how="left",
            )
            return out, out["__split"], "manifest"

        fallback_keys = ["segment_path", "segment_start_ts_utc", "segment_end_ts_utc"]
        if all(c in out.columns for c in fallback_keys) and all(c in sm.columns for c in fallback_keys):
            keep = sm[fallback_keys + [split_col]].drop_duplicates(subset=fallback_keys, keep="last")
            out = out.merge(
                keep.rename(columns={split_col: "__split"}),
                on=fallback_keys,
                how="left",
            )
            return out, out["__split"], "manifest_fallback_segment_keys"

        raise ValueError(
            "Could not join split manifest. Need either matching ID columns "
            f"({dataset_id_col}, {split_manifest_id_col}) or fallback keys {fallback_keys}."
        )

    if split_col in out.columns:
        return out, out[split_col], "dataset"
    return out, None, "random"


def build_stratify_labels(
    *,
    df: pd.DataFrame,
    y: np.ndarray,
    split_stratify_col: str,
    task: Optional[str] = None,
) -> Optional[np.ndarray]:
    col = str(split_stratify_col or "").strip()
    if col and col in df.columns:
        s = df[col].astype("string")
        if int(s.notna().sum()) == len(df):
            vals = s.astype(str).to_numpy()
            counts = pd.Series(vals).value_counts(dropna=False)
            if len(counts) > 1 and int(counts.min()) >= 2:
                return vals
    if task in ("multilabel", "multiregression"):
        return None
    y_vals = np.asarray(y)
    counts = pd.Series(y_vals).value_counts(dropna=False)
    if len(counts) > 1 and int(counts.min()) >= 2:
        return y_vals
    return None


def oversample_train_indices(
    *,
    df: pd.DataFrame,
    idx_train: np.ndarray,
    oversample_class_col: str,
    oversample_classes: Optional[Sequence[str]],
    oversample_multiplier: int,
    random_state: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    out: Dict[str, Any] = {
        "enabled": False,
        "class_col": str(oversample_class_col),
        "classes": [],
        "multiplier": int(oversample_multiplier),
        "n_train_base": int(len(idx_train)),
        "n_train_fit": int(len(idx_train)),
        "n_added": 0,
    }
    if int(oversample_multiplier) <= 1 or not oversample_classes:
        return idx_train, out

    col = str(oversample_class_col).strip()
    if not col:
        raise ValueError("oversample_class_col cannot be empty when oversampling is enabled")
    if col not in df.columns:
        raise ValueError(f"Oversample class column not found: {col}")

    classes_norm = [normalize_primary_class_alias(c) for c in oversample_classes if str(c).strip()]
    if not classes_norm:
        return idx_train, out

    s = df[col].astype("string").fillna("").astype(str)
    train_class = s.iloc[idx_train].reset_index(drop=True)
    add_idx: List[int] = []
    for klass in classes_norm:
        m = (train_class == str(klass)).to_numpy()
        hit_idx = idx_train[m]
        if len(hit_idx):
            add_idx.extend(hit_idx.tolist() * (int(oversample_multiplier) - 1))

    if not add_idx:
        out["enabled"] = True
        out["classes"] = classes_norm
        return idx_train, out

    fit_idx = np.concatenate([idx_train, np.asarray(add_idx, dtype=np.int64)], axis=0)
    rng = np.random.default_rng(int(random_state))
    rng.shuffle(fit_idx)
    out["enabled"] = True
    out["classes"] = classes_norm
    out["n_train_fit"] = int(len(fit_idx))
    out["n_added"] = int(len(fit_idx) - len(idx_train))
    return fit_idx, out
