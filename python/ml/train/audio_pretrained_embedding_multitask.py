from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .audio_pca_svm import _attach_split_labels, _coerce_target, _normalize_split_value
from .audio_pretrained_embeddings import _PannsBackend, _coerce_audio_path_column, _extract_embeddings

try:
    from sklearn.decomposition import PCA
    from sklearn.metrics import confusion_matrix
    from sklearn.metrics import f1_score, precision_score, r2_score, recall_score
except Exception as e:
    raise SystemExit("Missing scikit-learn. Install: pip install scikit-learn") from e


@dataclass(frozen=True)
class AudioPretrainedEmbeddingMultitaskResult:
    out_dir: Path
    metrics_path: Path
    model_path: Path


class AudioPretrainedEmbeddingMultitaskModelFactory:
    @staticmethod
    def build(*, in_dim: int, hidden: Sequence[int], z_dim: int, y_dim: int, plc_dim: int, drop: float):
        import torch.nn as nn  # type: ignore

        class _Model(nn.Module):
            def __init__(self, in_dim: int, hidden: List[int], z_dim: int, y_dim: int, plc_dim: int, drop: float):
                super().__init__()
                layers: List[nn.Module] = []
                d = int(in_dim)
                for h in hidden:
                    layers.extend([nn.Linear(d, int(h)), nn.ReLU(), nn.Dropout(float(drop))])
                    d = int(h)
                self.encoder = nn.Sequential(*layers) if layers else nn.Identity()
                self.z = nn.Linear(d, int(z_dim))
                self.cls = nn.Linear(int(z_dim), int(y_dim)) if int(y_dim) > 0 else None
                self.plc = nn.Linear(int(z_dim), int(plc_dim)) if int(plc_dim) > 0 else None

            def forward(self, x):
                h = self.encoder(x)
                z = self.z(h)
                y = self.cls(z) if self.cls is not None else None
                p = self.plc(z) if self.plc is not None else None
                return y, z, p

        return _Model(int(in_dim), [int(x) for x in hidden], int(z_dim), int(y_dim), int(plc_dim), float(drop))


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


def _build_confusion_payload(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    target_cols: Sequence[str],
) -> Dict[str, Any]:
    if len(y_true) <= 0:
        return {"labels": [], "matrix": [], "n_rows": 0, "per_target": {}}

    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_pred).astype(int)
    true_labels = [_combo_label(row, target_cols) for row in yt]
    pred_labels = [_combo_label(row, target_cols) for row in yp]
    labels = sorted(set(true_labels) | set(pred_labels))
    cm = confusion_matrix(true_labels, pred_labels, labels=labels)

    per_target: Dict[str, Any] = {}
    for j, c in enumerate(target_cols):
        ytj = yt[:, j]
        ypj = yp[:, j]
        cmj = confusion_matrix(ytj, ypj, labels=[0, 1])
        tn, fp, fn, tp = [int(x) for x in cmj.reshape(-1).tolist()]
        precision = float(tp / max(1, tp + fp))
        recall = float(tp / max(1, tp + fn))
        f1 = float((2.0 * precision * recall) / max(1e-12, precision + recall))
        acc = float((tp + tn) / max(1, int(len(ytj))))
        per_target[str(c)] = {
            "labels": [0, 1],
            "matrix": cmj.tolist(),
            "accuracy": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(np.sum(ytj == 1)),
        }

    return {
        "labels": labels,
        "matrix": cm.tolist(),
        "n_rows": int(len(yt)),
        "per_target": per_target,
    }


def _plot_confusion_png(
    *,
    labels: Sequence[str],
    matrix: Sequence[Sequence[int]],
    title: str,
    out_png: Path,
) -> bool:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return False
    if not labels:
        return False
    cm = np.asarray(matrix, dtype=np.int64)
    if cm.size == 0:
        return False
    fig, ax = plt.subplots(1, 1, figsize=(6.8, 5.8), constrained_layout=True)
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(str(title))
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=8, color="black")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return True


def _r2_payload(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.size == 0:
        return {"r2_mean": None, "r2_per_component": []}
    if yt.ndim == 1:
        yt = yt.reshape(-1, 1)
        yp = yp.reshape(-1, 1)
    per = []
    for j in range(int(yt.shape[1])):
        try:
            per.append(float(r2_score(yt[:, j], yp[:, j])))
        except Exception:
            per.append(float("nan"))
    finite = [v for v in per if np.isfinite(v)]
    mean = float(np.mean(finite)) if finite else float("nan")
    return {
        "r2_mean": (mean if np.isfinite(mean) else None),
        "r2_per_component": [float(v) if np.isfinite(v) else None for v in per],
    }


def _metrics_multiregression(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_cols: Sequence[str],
) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size <= 0:
        return {}
    if yt.ndim == 1:
        yt = yt.reshape(-1, 1)
        yp = yp.reshape(-1, 1)
    per_target: Dict[str, Any] = {}
    maes: List[float] = []
    rmses: List[float] = []
    r2s: List[float] = []
    cols = [str(c) for c in target_cols]
    for j in range(int(yt.shape[1])):
        name = cols[j] if j < len(cols) else f"target_{j + 1}"
        err = yp[:, j] - yt[:, j]
        mae = float(np.mean(np.abs(err))) if len(err) else 0.0
        rmse = float(np.sqrt(np.mean(np.square(err)))) if len(err) else 0.0
        try:
            r2 = float(r2_score(yt[:, j], yp[:, j]))
        except Exception:
            r2 = float("nan")
        per_target[str(name)] = {
            "mae": mae,
            "rmse": rmse,
            "r2": (r2 if np.isfinite(r2) else None),
        }
        maes.append(mae)
        rmses.append(rmse)
        if np.isfinite(r2):
            r2s.append(r2)
    return {
        "per_target": per_target,
        "mae_mean": float(np.mean(maes)) if maes else 0.0,
        "rmse_mean": float(np.mean(rmses)) if rmses else 0.0,
        "r2_mean": float(np.mean(r2s)) if r2s else None,
        "n_rows": int(yt.shape[0]),
    }


def _named_values(values: Sequence[Any], names: Sequence[str], *, default_prefix: str = "target") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for i, v in enumerate(values):
        if i < len(names) and str(names[i]).strip():
            k = str(names[i]).strip()
        else:
            k = f"{default_prefix}_{i + 1}"
        out[k] = v
    return out


def _paired_contrastive_loss(
    audio_plc: "torch.Tensor",
    target_plc: "torch.Tensor",
    *,
    temperature: float,
) -> "torch.Tensor":
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    if audio_plc.ndim != 2 or target_plc.ndim != 2:
        raise ValueError("contrastive inputs must be 2D tensors")
    if audio_plc.shape != target_plc.shape:
        raise ValueError("contrastive inputs must have same shape")
    n = int(audio_plc.shape[0])
    if n <= 1:
        return torch.tensor(0.0, device=audio_plc.device, dtype=audio_plc.dtype)

    a = F.normalize(audio_plc, p=2, dim=1)
    b = F.normalize(target_plc, p=2, dim=1)
    logits = torch.matmul(a, b.T) / float(max(1e-6, temperature))
    labels = torch.arange(n, device=audio_plc.device, dtype=torch.long)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def fit_audio_pretrained_embedding_multitask(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    task_mode: str = "multiclass",
    target_col: str = "primary_class",
    target_cols: Optional[Sequence[str]] = None,
    positive_threshold: float = 0.5,
    positive_label: str = "on",
    split_manifest_df: Optional[pd.DataFrame] = None,
    split_col: str = "split",
    dataset_id_col: str = "sample_id",
    split_manifest_id_col: str = "sample_id",
    audio_path_col: str = "segment_path",
    embeddings_npz: Optional[Sequence[Path]] = None,
    dataset_row_counts: Optional[Sequence[int]] = None,
    embeddings_key: str = "embeddings",
    init_model_path: Optional[Path] = None,
    random_state: int = 42,
    target_seconds: float = 10.0,
    extract_batch_size: int = 16,
    extract_num_workers: int = 0,
    extract_log_every: int = 0,
    encoder_hidden: str = "512,256",
    latent_dim: int = 64,
    encoder_dropout: float = 0.2,
    epochs: int = 40,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    eval_every: int = 5,
    multilabel_pos_weight: bool = True,
    main_task_weight: float = 1.0,
    aux_plc_pca: bool = True,
    aux_plc_feature_cols: Optional[Sequence[str]] = None,
    aux_plc_include_duty_cols: bool = False,
    aux_plc_target_mode: str = "pca",
    aux_plc_components: int = 8,
    aux_plc_variance_ratio: float = 0.0,
    aux_plc_weight: float = 0.3,
    plc_contrastive_weight: float = 0.0,
    plc_contrastive_temperature: float = 0.1,
    pann_pca_components: int = 8,
    pann_pca_variance_ratio: float = 0.0,
    pann_pca_weight: float = 1.0,
    render_plots: bool = True,
    best_model_metric: str = "auto",
    best_model_split: str = "val",
    source_filter_col: str = "",
    source_filter_values: Optional[Sequence[str]] = None,
    drop_state_unknown: bool = False,
    state_unknown_col: str = "state__unknown",
    drop_state_unknown_scope: str = "all",
) -> AudioPretrainedEmbeddingMultitaskResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    state_unknown_col_used: Optional[str] = None
    df = df.reset_index(drop=True).copy()
    full_input_rows = int(len(df))
    df["__emb_row_idx__"] = np.arange(len(df), dtype=np.int64)

    def _resolve_state_unknown_col(columns: Sequence[Any], requested: str) -> Optional[str]:
        cols = [str(c) for c in columns]
        req = str(requested or "").strip()
        cands: List[str] = []
        for x in (req, "state__unknown", "state_unknown", "unknown_state", "stateunknown"):
            xs = str(x).strip()
            if xs and xs not in cands:
                cands.append(xs)
        for cand in cands:
            if cand in cols:
                return cand
        lower_to_col = {c.lower(): c for c in cols}
        for cand in cands:
            hit = lower_to_col.get(cand.lower())
            if hit:
                return hit
        return None

    drop_unknown_scope = str(drop_state_unknown_scope).strip().lower()
    if drop_unknown_scope not in ("all", "train_only"):
        raise ValueError("drop_state_unknown_scope must be one of: all, train_only")
    if bool(drop_state_unknown) and drop_unknown_scope == "all":
        suc = str(state_unknown_col).strip()
        if not suc:
            raise ValueError("state_unknown_col cannot be empty when drop_state_unknown is enabled")
        suc_res = _resolve_state_unknown_col(df.columns, suc)
        if suc_res is None:
            print(
                f"[state_filter] scope=all requested col={suc} not found; skipping unknown-state drop",
                flush=True,
            )
        else:
            state_unknown_col_used = str(suc_res)
            before_n = int(len(df))
            su = pd.to_numeric(df[suc_res], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            keep = su < 0.5
            df = df.loc[keep].reset_index(drop=True)
            if len(df) <= 0:
                raise ValueError(f"All rows removed by drop_state_unknown using column: {suc_res}")
            if split_manifest_df is not None:
                if str(dataset_id_col) not in df.columns:
                    raise ValueError(f"Missing dataset_id_col in filtered dataset: {dataset_id_col}")
                if str(split_manifest_id_col) not in split_manifest_df.columns:
                    raise ValueError(f"Missing split_manifest_id_col in split manifest: {split_manifest_id_col}")
                keep_ids = set(df[str(dataset_id_col)].astype(str).tolist())
                split_manifest_df = split_manifest_df.loc[
                    split_manifest_df[str(split_manifest_id_col)].astype(str).isin(keep_ids)
                ].reset_index(drop=True)
            print(f"[state_filter] scope=all drop_unknown col={suc_res} rows={len(df)}/{before_n}", flush=True)

    src_filter_vals = [str(v).strip() for v in (source_filter_values or []) if str(v).strip()]
    src_filter_col = str(source_filter_col or "").strip()
    if src_filter_vals:
        if not src_filter_col:
            raise ValueError("source_filter_col must be set when source_filter_values are provided")
        if src_filter_col not in df.columns:
            raise ValueError(f"Missing source_filter_col in dataset: {src_filter_col}")
        before_n = int(len(df))
        mask = df[src_filter_col].astype(str).isin(src_filter_vals)
        df = df.loc[mask].reset_index(drop=True)
        if len(df) <= 0:
            raise ValueError(f"No rows found for {src_filter_col} in [{', '.join(src_filter_vals)}]")
        if split_manifest_df is not None:
            if str(dataset_id_col) not in df.columns:
                raise ValueError(f"Missing dataset_id_col in filtered dataset: {dataset_id_col}")
            if str(split_manifest_id_col) not in split_manifest_df.columns:
                raise ValueError(f"Missing split_manifest_id_col in split manifest: {split_manifest_id_col}")
            keep_ids = set(df[str(dataset_id_col)].astype(str).tolist())
            split_manifest_df = split_manifest_df.loc[
                split_manifest_df[str(split_manifest_id_col)].astype(str).isin(keep_ids)
            ].reset_index(drop=True)
        print(
            f"[source_filter] col={src_filter_col} values={src_filter_vals} rows={len(df)}/{before_n}",
            flush=True,
        )

    mode = str(task_mode).strip().lower()
    if mode not in ("multiclass", "multilabel", "multiregression", "plc_pca_encoder"):
        raise ValueError("task_mode must be one of: multiclass, multilabel, multiregression, plc_pca_encoder")
    is_plc_encoder = mode == "plc_pca_encoder"
    if mode == "multiclass":
        df0, y_raw, y_meta = _coerce_target(
            df,
            target_col=str(target_col),
            task="multiclass",
            positive_label=str(positive_label),
        )
        y_all = np.asarray(y_raw, dtype=np.int64)
    elif mode == "multilabel":
        cols = list(target_cols or [])
        if not cols:
            cols = ["ropumprun_duty", "deliveryrun_duty"]
        y_raw, y_meta = _coerce_binary_targets(
            df,
            target_cols=cols,
            positive_threshold=float(positive_threshold),
            positive_label=str(positive_label),
        )
        df0 = df.copy()
        y_all = np.asarray(y_raw, dtype=np.float32)
    elif mode == "multiregression":
        cols = list(target_cols or [])
        if not cols:
            cols = ["deliveryflow", "feedflow"]
        df0, y_raw, y_meta = _coerce_multiregression_targets(
            df,
            target_cols=cols,
        )
        y_all = np.asarray(y_raw, dtype=np.float32)
    else:
        df0 = df.copy()
        y_meta = {"task": "plc_pca_encoder", "target_cols": []}
        y_all = np.zeros((len(df0), 1), dtype=np.float32)
    df1, split_ser, split_source = _attach_split_labels(
        df0,
        split_manifest_df=split_manifest_df,
        split_col=str(split_col),
        dataset_id_col=str(dataset_id_col),
        split_manifest_id_col=str(split_manifest_id_col),
    )
    if split_ser is None:
        raise ValueError("Need explicit split labels. Provide split manifest or split column.")
    split_norm = split_ser.map(_normalize_split_value).astype("string")
    keep_mask = split_norm.isin(["train", "test", "val"])
    if int(keep_mask.sum()) <= 0:
        raise ValueError("No rows mapped to train/test/val")

    df2 = df1.loc[keep_mask].reset_index(drop=True)
    if mode == "multiclass":
        Y = np.asarray(y_all[np.asarray(keep_mask.to_numpy(), dtype=bool)], dtype=np.int64)
    else:
        Y = np.asarray(y_all[np.asarray(keep_mask.to_numpy(), dtype=bool)], dtype=np.float32)
    split2 = split_norm.loc[keep_mask].reset_index(drop=True)
    path_ser = _coerce_audio_path_column(df2, str(audio_path_col), require_all=False)
    emb_row_idx = df2["__emb_row_idx__"].to_numpy(dtype=np.int64, copy=False)

    idx_all = np.arange(len(df2), dtype=np.int64)
    idx_train = idx_all[split2.to_numpy() == "train"]
    idx_test = idx_all[split2.to_numpy() == "test"]
    idx_val = idx_all[split2.to_numpy() == "val"]
    if bool(drop_state_unknown) and drop_unknown_scope == "train_only":
        suc = str(state_unknown_col).strip()
        if not suc:
            raise ValueError("state_unknown_col cannot be empty when drop_state_unknown is enabled")
        suc_res = _resolve_state_unknown_col(df2.columns, suc)
        if suc_res is None:
            print(
                f"[state_filter] scope=train_only requested col={suc} not found; skipping unknown-state drop",
                flush=True,
            )
        else:
            state_unknown_col_used = str(suc_res)
            su2 = pd.to_numeric(df2[suc_res], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            keep_train = su2[idx_train] < 0.5
            before_train = int(len(idx_train))
            idx_train = idx_train[keep_train]
            print(
                f"[state_filter] scope=train_only drop_unknown col={suc_res} train_rows={len(idx_train)}/{before_train}",
                flush=True,
            )
    if len(idx_train) < 2 or len(idx_test) < 1:
        raise ValueError("Need non-empty train and test splits")

    src_col = next((c for c in ("audio_source", "source_name", "source") if c in df2.columns), None)
    src_series = (
        df2[src_col].astype("string").fillna("unknown")
        if src_col is not None
        else pd.Series(["unknown"] * len(df2), dtype="string")
    )

    emb_cache = out_dir / "embeddings_panns.npz"
    emb_key = str(embeddings_key or "embeddings").strip() or "embeddings"
    X_emb_full = _load_precomputed_embeddings(
        embeddings_npz=embeddings_npz,
        embeddings_key=emb_key,
        expected_rows=full_input_rows,
        dataset_row_counts=dataset_row_counts,
    )
    if X_emb_full is not None:
        X_emb = np.asarray(X_emb_full[emb_row_idx], dtype=np.float32, copy=False)
    else:
        backend = _PannsBackend(device="cuda")
        if emb_cache.exists():
            z = np.load(str(emb_cache))
            X_emb = np.asarray(z["embeddings"], dtype=np.float32)
            if int(X_emb.shape[0]) != int(len(path_ser)):
                print(
                    f"[embed] cache size mismatch -> {emb_cache} rows={int(X_emb.shape[0])} expected={int(len(path_ser))}; rebuilding",
                    flush=True,
                )
                X_emb = _extract_embeddings(
                    backend=backend,
                    paths=path_ser.tolist(),
                    batch_size=int(extract_batch_size),
                    target_seconds=float(target_seconds),
                    num_workers=int(extract_num_workers),
                    log_every=int(extract_log_every),
                )
                np.savez_compressed(str(emb_cache), embeddings=X_emb)
                print(f"[embed] saved cache -> {emb_cache} shape={tuple(X_emb.shape)}", flush=True)
            else:
                print(f"[embed] cache hit -> {emb_cache} shape={tuple(X_emb.shape)}", flush=True)
        else:
            print(f"[embed] cache miss -> extracting {len(path_ser)} clips", flush=True)
            X_emb = _extract_embeddings(
                backend=backend,
                paths=path_ser.tolist(),
                batch_size=int(extract_batch_size),
                target_seconds=float(target_seconds),
                num_workers=int(extract_num_workers),
                log_every=int(extract_log_every),
            )
            np.savez_compressed(str(emb_cache), embeddings=X_emb)
            print(f"[embed] saved cache -> {emb_cache} shape={tuple(X_emb.shape)}", flush=True)

    # Visualization-only PCA of the frozen input embeddings. This is no longer
    # used as a supervised target for the learned latent.
    Z_pann, pann_meta = _fit_pca_targets(
        X_emb,
        idx_train,
        n_components=int(pann_pca_components),
        variance_ratio=float(pann_pca_variance_ratio),
        random_state=int(random_state),
    )
    np.savez(
        str(out_dir / "pann_embedding_pca_model.npz"),
        mean=pann_meta["mean"],
        std=pann_meta["std"],
        components=pann_meta["components"],
        explained_variance=pann_meta["explained_variance"],
        explained_variance_ratio=pann_meta["explained_variance_ratio"],
    )

    Z_plc = None
    plc_target_mode = "pca"
    plc_meta: Dict[str, Any] = {"enabled": False}
    if bool(aux_plc_pca):
        plc_target_mode = str(aux_plc_target_mode).strip().lower()
        if plc_target_mode not in ("pca", "raw"):
            raise ValueError("aux_plc_target_mode must be one of: pca, raw")
        plc_cols = _select_plc_feature_columns(
            df2,
            target_cols=([] if is_plc_encoder else (list(y_meta.get("target_cols") or []) if mode == "multilabel" else [str(target_col)])),
            split_col=str(split_col),
            dataset_id_col=str(dataset_id_col),
            split_manifest_id_col=str(split_manifest_id_col),
            explicit_cols=aux_plc_feature_cols,
            include_duty_cols=bool(aux_plc_include_duty_cols),
        )
        X_plc = df2[plc_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        if plc_target_mode == "pca":
            Z_plc, plc_fit_meta = _fit_pca_targets(
                X_plc,
                idx_train,
                n_components=int(aux_plc_components),
                variance_ratio=float(aux_plc_variance_ratio),
                random_state=int(random_state),
            )
            np.savez(
                str(out_dir / "plc_aux_pca_model.npz"),
                target_mode=np.asarray(["pca"], dtype=object),
                mean=plc_fit_meta["mean"],
                std=plc_fit_meta["std"],
                components=plc_fit_meta["components"],
                explained_variance=plc_fit_meta["explained_variance"],
                explained_variance_ratio=plc_fit_meta["explained_variance_ratio"],
                feature_cols=np.asarray(plc_cols, dtype=object),
            )
            plc_meta = {
                "enabled": True,
                "target_mode": "pca",
                "feature_cols": plc_cols,
                "n_features": int(len(plc_cols)),
                "n_components": int(plc_fit_meta["n_components"]),
                "variance_ratio_captured": float(plc_fit_meta["variance_ratio_captured"]),
                "weight": float(aux_plc_weight),
            }
        else:
            mu = X_plc[idx_train].mean(axis=0, keepdims=True)
            sd = X_plc[idx_train].std(axis=0, keepdims=True)
            sd = np.where(sd > 0, sd, 1.0)
            Z_plc = ((X_plc - mu) / sd).astype(np.float32, copy=False)
            np.savez(
                str(out_dir / "plc_aux_pca_model.npz"),
                target_mode=np.asarray(["raw"], dtype=object),
                mean=mu.squeeze(0).astype(np.float32),
                std=sd.squeeze(0).astype(np.float32),
                feature_cols=np.asarray(plc_cols, dtype=object),
            )
            plc_meta = {
                "enabled": True,
                "target_mode": "raw",
                "feature_cols": plc_cols,
                "n_features": int(len(plc_cols)),
                "n_components": int(Z_plc.shape[1]),
                "variance_ratio_captured": None,
                "weight": float(aux_plc_weight),
            }

    try:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
        from torch.utils.data import DataLoader, TensorDataset  # type: ignore
    except Exception as e:
        raise RuntimeError("This trainer requires torch. Install: pip install torch") from e

    hidden = [int(x.strip()) for x in str(encoder_hidden).split(",") if x.strip()]
    z_dim = int(latent_dim)
    if z_dim <= 0:
        raise ValueError("latent_dim must be > 0")
    plc_dim = int(Z_plc.shape[1]) if Z_plc is not None else 0
    y_reg_mean_np: Optional[np.ndarray] = None
    y_reg_std_np: Optional[np.ndarray] = None
    if mode == "multiregression":
        y_reg_mean_np = np.asarray(np.mean(Y[idx_train], axis=0), dtype=np.float32)
        y_reg_std_np = np.asarray(np.std(Y[idx_train], axis=0), dtype=np.float32)
        y_reg_std_np = np.where(y_reg_std_np > 1e-6, y_reg_std_np, 1.0).astype(np.float32, copy=False)

    if mode == "multiclass":
        y_dim = int(len(np.unique(Y)))
    elif mode in ("multilabel", "multiregression"):
        y_dim = int(Y.shape[1])
    else:
        y_dim = 0
    model = AudioPretrainedEmbeddingMultitaskModelFactory.build(
        in_dim=int(X_emb.shape[1]),
        hidden=hidden,
        z_dim=z_dim,
        y_dim=y_dim,
        plc_dim=plc_dim,
        drop=float(encoder_dropout),
    )
    if init_model_path is not None:
        init_path = Path(init_model_path)
        if not init_path.exists():
            raise ValueError(f"init_model_path not found: {init_path}")
        import torch  # type: ignore

        obj = torch.load(str(init_path), map_location="cpu")
        if not isinstance(obj, dict) or "state_dict" not in obj:
            raise ValueError(f"Invalid multitask checkpoint bundle: {init_path}")
        model.load_state_dict(obj["state_dict"], strict=True)
        print(f"[init] loaded checkpoint -> {init_path}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"[device] embedding_multitask using {device}", flush=True)

    y_reg_mean_t: Optional["torch.Tensor"] = None
    y_reg_std_t: Optional["torch.Tensor"] = None
    if mode == "multiregression" and y_reg_mean_np is not None and y_reg_std_np is not None:
        y_reg_mean_t = torch.from_numpy(y_reg_mean_np).to(device)
        y_reg_std_t = torch.from_numpy(y_reg_std_np).to(device)

    Xt = torch.from_numpy(np.asarray(X_emb, dtype=np.float32))
    if mode == "multiclass":
        Yt = torch.from_numpy(np.asarray(Y, dtype=np.int64))
    else:
        Yt = torch.from_numpy(np.asarray(Y, dtype=np.float32))
    if Z_plc is not None:
        Zplc_t = torch.from_numpy(np.asarray(Z_plc, dtype=np.float32))
        ds_train = TensorDataset(Xt[idx_train], Yt[idx_train], Zplc_t[idx_train])
        ds_test = TensorDataset(Xt[idx_test], Yt[idx_test], Zplc_t[idx_test])
        ds_val = (
            TensorDataset(Xt[idx_val], Yt[idx_val], Zplc_t[idx_val])
            if len(idx_val)
            else TensorDataset(
                torch.zeros((0, Xt.shape[1])),
                torch.zeros((0,), dtype=Yt.dtype) if mode == "multiclass" else torch.zeros((0, Y.shape[1]), dtype=Yt.dtype),
                torch.zeros((0, Zplc_t.shape[1])),
            )
        )
    else:
        ds_train = TensorDataset(Xt[idx_train], Yt[idx_train])
        ds_test = TensorDataset(Xt[idx_test], Yt[idx_test])
        ds_val = (
            TensorDataset(Xt[idx_val], Yt[idx_val])
            if len(idx_val)
            else TensorDataset(
                torch.zeros((0, Xt.shape[1])),
                torch.zeros((0,), dtype=Yt.dtype) if mode == "multiclass" else torch.zeros((0, Y.shape[1]), dtype=Yt.dtype),
            )
        )
    train_dl = DataLoader(ds_train, batch_size=int(batch_size), shuffle=True)
    test_dl = DataLoader(ds_test, batch_size=int(batch_size), shuffle=False)
    val_dl = DataLoader(ds_val, batch_size=int(batch_size), shuffle=False)

    bce_pos_weight_np: Optional[np.ndarray] = None
    if mode == "multilabel" and bool(multilabel_pos_weight):
        y_train_np = np.asarray(Y[idx_train], dtype=np.float32)
        pos = np.sum(y_train_np >= 0.5, axis=0, dtype=np.float64)
        neg = np.sum(y_train_np < 0.5, axis=0, dtype=np.float64)
        bce_pos_weight_np = np.where(pos > 0.0, neg / np.maximum(pos, 1.0), 1.0).astype(np.float32, copy=False)
        bce_pos_weight_np = np.where(np.isfinite(bce_pos_weight_np), bce_pos_weight_np, 1.0).astype(np.float32, copy=False)
        bce_pos_weight_np = np.clip(bce_pos_weight_np, 1.0, 1e6).astype(np.float32, copy=False)
        bce = nn.BCEWithLogitsLoss(pos_weight=torch.from_numpy(bce_pos_weight_np).to(device))
    else:
        bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()
    huber = nn.SmoothL1Loss()
    optim = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay))
    main_w = float(main_task_weight)
    if main_w < 0.0:
        raise ValueError("main_task_weight must be >= 0")
    plc_con_w = float(plc_contrastive_weight)
    plc_con_temp = float(plc_contrastive_temperature)
    if plc_con_w < 0.0:
        raise ValueError("plc_contrastive_weight must be >= 0")
    if plc_con_temp <= 0.0:
        raise ValueError("plc_contrastive_temperature must be > 0")

    def _predict(dl):
        model.eval()
        y_true, y_pred = [], []
        plc_true, plc_pred = [], []
        with torch.no_grad():
            for batch in dl:
                if len(batch) == 3:
                    xb, yb, zlb = batch
                    zlb = zlb.to(device)
                else:
                    xb, yb = batch
                    zlb = None
                xb = xb.to(device)
                logits, _z, _p = model(xb)
                if mode == "multiclass":
                    yp = torch.argmax(logits, dim=1).long()
                    y_true.append(yb.numpy().astype(np.int64))
                    y_pred.append(yp.cpu().numpy().astype(np.int64))
                elif mode == "multilabel":
                    yp = (torch.sigmoid(logits) >= 0.5).float()
                    y_true.append(yb.numpy())
                    y_pred.append(yp.cpu().numpy())
                elif mode == "multiregression":
                    if y_reg_mean_t is None or y_reg_std_t is None:
                        raise RuntimeError("Missing regression normalization tensors")
                    yp = logits * y_reg_std_t + y_reg_mean_t
                    y_true.append(yb.numpy())
                    y_pred.append(yp.cpu().numpy())
                if zlb is not None and _p is not None:
                    plc_true.append(zlb.cpu().numpy())
                    plc_pred.append(_p.cpu().numpy())
        if y_true:
            yt = np.concatenate(y_true, axis=0)
            yp = np.concatenate(y_pred, axis=0)
        else:
            if mode == "multiclass":
                yt = np.zeros((0,), dtype=np.int64)
                yp = np.zeros((0,), dtype=np.int64)
            elif mode in ("multilabel", "multiregression"):
                yt = np.zeros((0, Y.shape[1]), dtype=np.float32)
                yp = np.zeros((0, Y.shape[1]), dtype=np.float32)
            else:
                yt = np.zeros((0,), dtype=np.float32)
                yp = np.zeros((0,), dtype=np.float32)
        if plc_true and plc_pred:
            zt = np.concatenate(plc_true, axis=0).astype(np.float32, copy=False)
            zp = np.concatenate(plc_pred, axis=0).astype(np.float32, copy=False)
        else:
            zt = np.zeros((0, 0), dtype=np.float32)
            zp = np.zeros((0, 0), dtype=np.float32)
        return yt, yp, zt, zp

    history: List[Dict[str, Any]] = []
    plc_target_names: List[str] = list(plc_meta.get("feature_cols") or [])
    n_epochs = int(epochs)
    eval_every = max(1, int(eval_every))
    metric_mode = str(best_model_metric).strip().lower()
    split_mode = str(best_model_split).strip().lower()
    if metric_mode == "auto":
        if bool(aux_plc_pca) and float(aux_plc_weight) > 0.0 and float(main_w) <= 0.0:
            metric_mode = "plc_pca_r2"
        elif mode in ("multilabel", "multiclass"):
            metric_mode = "macro_f1"
        else:
            metric_mode = "main_task_metric"
    if metric_mode not in ("main_task_metric", "plc_pca_r2", "macro_f1"):
        raise ValueError("best_model_metric must be one of: auto, main_task_metric, plc_pca_r2, macro_f1")
    if split_mode not in ("val", "test"):
        raise ValueError("best_model_split must be one of: val, test")
    best_ckpt_path = out_dir / "audio_pretrained_embedding_multitask_best.pt"
    best_plc_ckpt_path = out_dir / "audio_pretrained_embedding_plc_encoder_best.pt"
    best_epoch: Optional[int] = None
    best_score: Optional[float] = None
    for ep in range(1, n_epochs + 1):
        model.train()
        loss_sum = 0.0
        n_rows = 0
        for batch in train_dl:
            if len(batch) == 3:
                xb, yb, zlb = batch
                zlb = zlb.to(device)
            else:
                xb, yb = batch
                zlb = None
            xb = xb.to(device)
            yb = yb.to(device)
            optim.zero_grad(set_to_none=True)
            logits, zhat, plc_pred = model(xb)
            if mode == "multiclass":
                l_cls = ce(logits, yb.long())
            elif mode == "multilabel":
                l_cls = bce(logits, yb)
            elif mode == "multiregression":
                if y_reg_mean_t is None or y_reg_std_t is None:
                    raise RuntimeError("Missing regression normalization tensors")
                yb_norm = (yb - y_reg_mean_t) / y_reg_std_t
                l_cls = huber(logits, yb_norm)
            else:
                l_cls = torch.tensor(0.0, device=device)
            if zlb is not None and plc_pred is not None:
                l_plc = huber(plc_pred, zlb)
                l_con = _paired_contrastive_loss(plc_pred, zlb, temperature=plc_con_temp)
            else:
                l_plc = torch.tensor(0.0, device=device)
                l_con = torch.tensor(0.0, device=device)
            loss = (
                main_w * l_cls
                + float(aux_plc_weight) * l_plc
                + plc_con_w * l_con
            )
            loss.backward()
            optim.step()
            bsz = int(yb.shape[0])
            loss_sum += float(loss.detach().cpu().item()) * bsz
            n_rows += bsz

        avg_loss = float(loss_sum / max(1, n_rows))
        test_metric = None
        val_metric = None
        test_macro_f1 = None
        val_macro_f1 = None
        test_plc_r2 = None
        val_plc_r2 = None
        if ep % eval_every == 0 or ep == n_epochs:
            ytt, ypt, ztt, zpt = _predict(test_dl)
            if mode == "multiclass":
                test_metric = float(np.mean(ytt == ypt)) if len(ytt) else 0.0
                test_macro_f1 = float(f1_score(ytt, ypt, average="macro", zero_division=0)) if len(ytt) else 0.0
            elif mode == "multilabel":
                test_metric = float(np.mean(np.all(ytt == ypt, axis=1))) if len(ytt) else 0.0
                test_macro_f1 = float(f1_score(ytt.astype(int), ypt.astype(int), average="macro", zero_division=0)) if len(ytt) else 0.0
            elif mode == "multiregression":
                test_metric = float(_metrics_multiregression(y_true=ytt, y_pred=ypt, target_cols=list(y_meta.get("target_cols") or [])).get("mae_mean", 0.0))
            else:
                test_metric = None
            if ztt.size > 0 and zpt.size > 0:
                test_plc_r2 = _r2_payload(ztt, zpt).get("r2_mean")
            if len(idx_val) > 0:
                ytv, ypv, ztv, zpv = _predict(val_dl)
                if mode == "multiclass":
                    val_metric = float(np.mean(ytv == ypv)) if len(ytv) else 0.0
                    val_macro_f1 = float(f1_score(ytv, ypv, average="macro", zero_division=0)) if len(ytv) else 0.0
                elif mode == "multilabel":
                    val_metric = float(np.mean(np.all(ytv == ypv, axis=1))) if len(ytv) else 0.0
                    val_macro_f1 = float(f1_score(ytv.astype(int), ypv.astype(int), average="macro", zero_division=0)) if len(ytv) else 0.0
                elif mode == "multiregression":
                    val_metric = float(_metrics_multiregression(y_true=ytv, y_pred=ypv, target_cols=list(y_meta.get("target_cols") or [])).get("mae_mean", 0.0))
                else:
                    val_metric = None
                if ztv.size > 0 and zpv.size > 0:
                    val_plc_r2 = _r2_payload(ztv, zpv).get("r2_mean")

            score = None
            if metric_mode == "main_task_metric":
                score_raw = val_metric if (split_mode == "val" and val_metric is not None) else test_metric
                if mode == "multiregression" and score_raw is not None:
                    score = -float(score_raw)
                else:
                    score = score_raw
            elif metric_mode == "macro_f1":
                score = val_macro_f1 if (split_mode == "val" and val_macro_f1 is not None) else test_macro_f1
            elif metric_mode == "plc_pca_r2":
                score = val_plc_r2 if (split_mode == "val" and val_plc_r2 is not None) else test_plc_r2
            if score is not None:
                if (best_score is None) or (float(score) > float(best_score)):
                    best_score = float(score)
                    best_epoch = int(ep)
                    torch.save(
                        {
                            "state_dict": model.state_dict(),
                            "task_mode": str(mode),
                            "input_dim": int(X_emb.shape[1]),
                            "hidden": hidden,
                            "z_dim": int(z_dim),
                            "n_targets": int(y_dim) if mode == "multiclass" else (int(Y.shape[1]) if mode in ("multilabel", "multiregression") else 0),
                            "target_col": (str(target_col) if mode == "multiclass" else None),
                            "target_cols": (list(y_meta.get("target_cols") or []) if mode in ("multilabel", "multiregression") else []),
                            "class_names": (list(y_meta.get("classes") or []) if mode == "multiclass" else None),
                            "regression_target_mean": ([float(x) for x in y_reg_mean_np.tolist()] if y_reg_mean_np is not None else []),
                            "regression_target_std": ([float(x) for x in y_reg_std_np.tolist()] if y_reg_std_np is not None else []),
                            "pann_pca_weight": float(pann_pca_weight),
                            "aux_plc_weight": float(aux_plc_weight),
                            "plc_contrastive_weight": float(plc_con_w),
                            "plc_contrastive_temperature": float(plc_con_temp),
                            "main_task_weight": float(main_w),
                            "best_epoch": int(ep),
                            "best_score": float(score),
                            "best_model_metric": str(metric_mode),
                            "best_model_split": str(split_mode),
                        },
                        str(best_ckpt_path),
                    )
                    if bool(aux_plc_pca):
                        torch.save(
                            {
                                "bundle_type": "audio_pretrained_embedding_plc_encoder",
                                "state_dict": model.state_dict(),
                                "input_dim": int(X_emb.shape[1]),
                                "hidden": hidden,
                                "z_dim": int(z_dim),
                                "task_mode": str(mode),
                                "target_col": (str(target_col) if mode == "multiclass" else None),
                                "target_cols": (list(y_meta.get("target_cols") or []) if mode in ("multilabel", "multiregression") else []),
                                "main_task_weight": float(main_w),
                                "pann_pca_weight": float(pann_pca_weight),
                                "aux_plc_weight": float(aux_plc_weight),
                                "plc_contrastive_weight": float(plc_con_w),
                                "plc_contrastive_temperature": float(plc_con_temp),
                                "best_epoch": int(ep),
                                "best_score": float(score),
                                "best_model_metric": str(metric_mode),
                                "best_model_split": str(split_mode),
                            },
                            str(best_plc_ckpt_path),
                        )
        hrow = {
            "epoch": int(ep),
            "loss": avg_loss,
            "test_metric": test_metric,
            "val_metric": val_metric,
            "test_plc_r2": test_plc_r2,
            "val_plc_r2": val_plc_r2,
            "test_plc_pca_r2": test_plc_r2,
            "val_plc_pca_r2": val_plc_r2,
            "test_macro_f1": test_macro_f1,
            "val_macro_f1": val_macro_f1,
            "lr": float(optim.param_groups[0]["lr"]),
        }
        if plc_target_mode == "raw":
            hrow["test_plc_target_r2"] = test_plc_r2
            hrow["val_plc_target_r2"] = val_plc_r2
        history.append(hrow)
        if is_plc_encoder:
            rtxt = "NA" if test_plc_r2 is None else f"{float(test_plc_r2):.4f}"
            print(
                f"[epoch {ep:03d}/{n_epochs}] loss={avg_loss:.6f} test_plc_r2={rtxt} lr={float(optim.param_groups[0]['lr']):.6g}",
                flush=True,
            )
        else:
            if mode == "multiclass":
                metric_name = "test_acc"
                metric_value = test_metric
            elif mode == "multiregression":
                metric_name = f"{split_mode}_mae" if split_mode == "val" else "test_mae"
                metric_value = val_metric if split_mode == "val" else test_metric
            elif metric_mode == "macro_f1":
                metric_name = f"{split_mode}_macro_f1"
                metric_value = val_macro_f1 if split_mode == "val" else test_macro_f1
            elif metric_mode == "main_task_metric":
                metric_name = ("val_exact_match" if split_mode == "val" else "test_exact_match") if mode == "multilabel" else ("val_acc" if split_mode == "val" else "test_acc")
                metric_value = val_metric if split_mode == "val" else test_metric
            elif metric_mode == "plc_pca_r2":
                metric_name = f"{split_mode}_plc_r2"
                metric_value = val_plc_r2 if split_mode == "val" else test_plc_r2
            else:
                metric_name = "metric"
                metric_value = test_metric
            ttxt = "NA" if metric_value is None else f"{float(metric_value):.4f}"
            extra = ""
            if mode == "multilabel":
                exact_val = val_metric if split_mode == "val" else test_metric
                exact_txt = "NA" if exact_val is None else f"{float(exact_val):.4f}"
                extra = f" exact_match={exact_txt}"
            print(
                f"[epoch {ep:03d}/{n_epochs}] loss={avg_loss:.6f} {metric_name}={ttxt}{extra} lr={float(optim.param_groups[0]['lr']):.6g}",
                flush=True,
            )

    ytr_t, ytr_p, _ztr_t, _ztr_p = _predict(
        DataLoader(TensorDataset(Xt[idx_train], Yt[idx_train]), batch_size=int(batch_size))
    )
    yte_t, yte_p, _zte_t, _zte_p = _predict(test_dl)
    if len(idx_val):
        yva_t, yva_p, _zva_t, _zva_p = _predict(val_dl)
    else:
        if mode == "multiclass":
            yva_t, yva_p = np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)
        elif mode == "multilabel":
            yva_t, yva_p = np.zeros((0, Y.shape[1]), dtype=np.float32), np.zeros((0, Y.shape[1]), dtype=np.float32)
        else:
            yva_t, yva_p = np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    # Export PANN-PCA true vs inferred embeddings (PC1/PC2) for visualization.
    model.eval()
    z_pred_parts: List[np.ndarray] = []
    plc_pred_parts: List[np.ndarray] = []
    logits_parts: List[np.ndarray] = []
    with torch.no_grad():
        for i0 in range(0, Xt.shape[0], int(batch_size)):
            i1 = min(int(Xt.shape[0]), i0 + int(batch_size))
            xb = Xt[i0:i1].to(device)
            _logits, zhat, plc_hat = model(xb)
            if _logits is not None:
                if mode == "multiregression" and y_reg_mean_t is not None and y_reg_std_t is not None:
                    pred_raw = (_logits * y_reg_std_t + y_reg_mean_t).cpu().numpy().astype(np.float32, copy=False)
                    logits_parts.append(pred_raw)
                else:
                    logits_parts.append(_logits.cpu().numpy().astype(np.float32, copy=False))
            z_pred_parts.append(zhat.cpu().numpy().astype(np.float32, copy=False))
            if plc_hat is not None:
                plc_pred_parts.append(plc_hat.cpu().numpy().astype(np.float32, copy=False))
    Z_pann_pred = np.concatenate(z_pred_parts, axis=0) if z_pred_parts else np.zeros_like(Z_pann)
    Z_plc_pred = np.concatenate(plc_pred_parts, axis=0) if plc_pred_parts else None
    logits_all = np.concatenate(logits_parts, axis=0) if logits_parts else None

    pann_proj_path = out_dir / "pann_pca_true_vs_pred.parquet"
    pann_proj_df = df2.reset_index(drop=True).copy()
    pann_proj_df["split"] = split2.reset_index(drop=True)
    for j in range(int(Z_pann.shape[1])):
        jj = int(j + 1)
        pann_proj_df[f"pann_true_pc{jj}"] = Z_pann[:, j].astype("float64")
        pann_proj_df[f"pann_pred_pc{jj}"] = Z_pann_pred[:, j].astype("float64")
    pred_detail_path: Optional[Path] = None
    if mode == "multilabel" and logits_all is not None:
        target_cols_ml = list(y_meta.get("target_cols") or [])
        score_all = (1.0 / (1.0 + np.exp(-np.asarray(logits_all, dtype=np.float64)))).astype(np.float32)
        y_true_bin = np.asarray(Y, dtype=np.float32)
        y_pred_bin = (score_all >= 0.5).astype(np.float32)
        eps = np.float32(1e-6)
        score_clip = np.clip(score_all, eps, 1.0 - eps)
        bce_per_target = -(
            y_true_bin * np.log(score_clip) + (1.0 - y_true_bin) * np.log(1.0 - score_clip)
        ).astype(np.float32)
        conf_per_target = np.where(y_pred_bin >= 0.5, score_all, 1.0 - score_all).astype(np.float32)
        exact_match = np.all(y_true_bin == y_pred_bin, axis=1)
        error_bits = np.not_equal(y_true_bin, y_pred_bin).astype(np.float32)

        def _bits_to_label(bits_arr: np.ndarray) -> str:
            vals = [int(v) for v in np.asarray(bits_arr).astype(int).tolist()]
            return "|".join(f"{c}={v}" for c, v in zip(target_cols_ml, vals))

        true_labels = [_bits_to_label(row) for row in y_true_bin]
        pred_labels = [_bits_to_label(row) for row in y_pred_bin]
        pann_proj_df["ml__true_bits"] = ["".join(str(int(v)) for v in row) for row in y_true_bin]
        pann_proj_df["ml__pred_bits"] = ["".join(str(int(v)) for v in row) for row in y_pred_bin]
        pann_proj_df["ml__true_label"] = pd.Series(true_labels, dtype="string")
        pann_proj_df["ml__pred_label"] = pd.Series(pred_labels, dtype="string")
        pann_proj_df["ml__exact_match"] = exact_match.astype(np.int64)
        pann_proj_df["ml__error_count"] = np.sum(error_bits, axis=1).astype(np.int64)
        pann_proj_df["ml__hamming_error"] = np.mean(error_bits, axis=1).astype(np.float32)
        pann_proj_df["ml__bce_loss"] = np.mean(bce_per_target, axis=1).astype(np.float32)
        pann_proj_df["ml__pred_confidence_mean"] = np.mean(conf_per_target, axis=1).astype(np.float32)
        pann_proj_df["ml__pred_confidence_min"] = np.min(conf_per_target, axis=1).astype(np.float32)
        pann_proj_df["ml__pred_confidence_combo"] = np.prod(conf_per_target, axis=1).astype(np.float32)
        for j, col in enumerate(target_cols_ml):
            safe_col = str(col)
            pann_proj_df[f"ml__true__{safe_col}"] = y_true_bin[:, j].astype(np.int64)
            pann_proj_df[f"ml__pred__{safe_col}"] = y_pred_bin[:, j].astype(np.int64)
            pann_proj_df[f"ml__score__{safe_col}"] = score_all[:, j].astype(np.float32)
            pann_proj_df[f"ml__correct__{safe_col}"] = (1.0 - error_bits[:, j]).astype(np.int64)
            pann_proj_df[f"ml__bce__{safe_col}"] = bce_per_target[:, j].astype(np.float32)

    if mode == "multilabel":
        pred_detail_path = pann_proj_path
    elif mode == "multiregression" and logits_all is not None:
        reg_cols = list(y_meta.get("target_cols") or [])
        y_true_reg = np.asarray(Y, dtype=np.float32)
        y_pred_reg = np.asarray(logits_all, dtype=np.float32)
        for j, col in enumerate(reg_cols):
            pann_proj_df[f"reg__true__{col}"] = y_true_reg[:, j].astype(np.float32)
            pann_proj_df[f"reg__pred__{col}"] = y_pred_reg[:, j].astype(np.float32)
            pann_proj_df[f"reg__err__{col}"] = (y_pred_reg[:, j] - y_true_reg[:, j]).astype(np.float32)
    pann_proj_df.to_parquet(pann_proj_path, index=False)

    plc_proj_path: Optional[Path] = None
    plc_plot_3d_path: Optional[Path] = None
    plc_plot_multicolor_3d_path: Optional[Path] = None
    plc_plot_multicolor_pc13_path: Optional[Path] = None
    if Z_plc is not None and Z_plc_pred is not None:
        plc_proj_path = out_dir / "plc_pca_true_vs_pred.parquet"
        plc_proj_df = df2.reset_index(drop=True).copy()
        plc_proj_df["split"] = split2.reset_index(drop=True)
        for j in range(int(Z_plc.shape[1])):
            jj = int(j + 1)
            plc_proj_df[f"plc_true_pc{jj}"] = Z_plc[:, j].astype("float64")
            plc_proj_df[f"plc_pred_pc{jj}"] = Z_plc_pred[:, j].astype("float64")
        if mode == "multilabel":
            for col in (
                "ml__true_bits",
                "ml__pred_bits",
                "ml__true_label",
                "ml__pred_label",
                "ml__exact_match",
                "ml__error_count",
                "ml__hamming_error",
                "ml__bce_loss",
                "ml__pred_confidence_mean",
                "ml__pred_confidence_min",
                "ml__pred_confidence_combo",
            ):
                if col in pann_proj_df.columns:
                    plc_proj_df[col] = pann_proj_df[col]
            for col in pann_proj_df.columns:
                if col.startswith("ml__true__") or col.startswith("ml__pred__") or col.startswith("ml__score__") or col.startswith("ml__correct__") or col.startswith("ml__bce__"):
                    plc_proj_df[col] = pann_proj_df[col]
        elif mode == "multiregression":
            for col in pann_proj_df.columns:
                if col.startswith("reg__"):
                    plc_proj_df[col] = pann_proj_df[col]
        plc_proj_df.to_parquet(plc_proj_path, index=False)

        if bool(render_plots) and int(Z_plc.shape[1]) >= 3:
            try:
                import matplotlib.pyplot as plt  # type: ignore
                Z_plc_view = np.asarray(Z_plc, dtype=np.float32)
                Z_plc_pred_view = np.asarray(Z_plc_pred, dtype=np.float32)
                if str(plc_meta.get("target_mode", "pca")) == "raw":
                    pca_vis = PCA(n_components=3, random_state=int(random_state))
                    pca_vis.fit(Z_plc_view)
                    Z_plc_view = pca_vis.transform(Z_plc_view).astype(np.float32, copy=False)
                    Z_plc_pred_view = pca_vis.transform(Z_plc_pred_view).astype(np.float32, copy=False)

                src_vals = src_series.astype(str).fillna("unknown").to_numpy()
                src_labels = sorted(set(src_vals.tolist()))
                palette = plt.cm.tab20(np.linspace(0.0, 1.0, max(1, len(src_labels))))
                src_color = {lab: palette[i] for i, lab in enumerate(src_labels)}

                fig = plt.figure(figsize=(12.2, 5.2), constrained_layout=True)
                ax_t = fig.add_subplot(1, 2, 1, projection="3d")
                ax_p = fig.add_subplot(1, 2, 2, projection="3d")

                for lab in src_labels:
                    m = src_vals == lab
                    if int(np.sum(m)) <= 0:
                        continue
                    ax_t.scatter(
                        Z_plc_view[m, 0],
                        Z_plc_view[m, 1],
                        Z_plc_view[m, 2],
                        s=7,
                        alpha=0.38,
                        c=[src_color[lab]],
                        label=str(lab),
                    )
                    ax_p.scatter(
                        Z_plc_pred_view[m, 0],
                        Z_plc_pred_view[m, 1],
                        Z_plc_pred_view[m, 2],
                        s=7,
                        alpha=0.38,
                        c=[src_color[lab]],
                        label=str(lab),
                    )

                ax_t.set_title("PLC PCA True (PC1/PC2/PC3)")
                ax_t.set_xlabel("true_pc1")
                ax_t.set_ylabel("true_pc2")
                ax_t.set_zlabel("true_pc3")
                ax_p.set_title("PLC PCA Pred (PC1/PC2/PC3)")
                ax_p.set_xlabel("pred_pc1")
                ax_p.set_ylabel("pred_pc2")
                ax_p.set_zlabel("pred_pc3")
                ax_p.legend(fontsize=8, loc="best")

                plc_plot_3d_path = out_dir / "plc_pca_true_vs_pred_pc123_3d.png"
                fig.savefig(plc_plot_3d_path, dpi=170)
                plt.close(fig)

                # Multicolor PLC PCA view: source/state/flow/pressure derivatives on true and predicted spaces.
                color_specs: List[Tuple[str, str, str]] = []
                color_specs.append(("source", "__source__", "categorical"))
                state_col = next(
                    (c for c in ("state__mode", "state_mode", "state__mode_tw", "primary_class", "state", "mode") if c in plc_proj_df.columns),
                    None,
                )
                if state_col is not None:
                    color_specs.append((f"state__mode ({state_col})", str(state_col), "categorical"))

                requested_numeric_cols = [
                    "deliveryflow__mean_tw",
                    "deliverypressure__mean_tw",
                    "deliveryflow__d1",
                    "deliverypressure__d1",
                    "inletpressure__mean_tw",
                    "inletpressure__d1",
                    "concentrateflow__mean_tw",
                    "concentratepressure__mean_tw",
                    "concentrateflow__d1",
                    "concentratepressure__d1",
                    "ropressure__mean_tw",
                    "ropressure__d1",
                    "ropumprun_duty",
                    "deliveryrun_duty",
                    "inletrun__duty",
                    "flushrun__duty",
                    "proddiversionrun__duty",
                    "inletrun__transitions",
                    "flushrun__transitions",
                    "proddiversionrun__transitions",
                    "wellpumprun__duty",
                    "powermeter__d1",
                    # Fallback aliases
                    "sup_deliveryflow_mean_tw",
                    "sup_deliverypressure_mean_tw",
                    "sup_deliveryflow_d1",
                    "sup_deliverypressure_d1",
                    "sup_inletpressure_mean_tw",
                    "sup_inletpressure_d1",
                    "sup_concentrateflow_mean_tw",
                    "sup_concentratepressure_mean_tw",
                    "sup_concentrateflow_d1",
                    "sup_concentratepressure_d1",
                    "sup_ropressure_mean_tw",
                    "sup_ropressure_d1",
                    "sup_deliveryrun_duty",
                    "sup_inletrun_duty",
                    "sup_flushrun_duty",
                    "sup_proddiversionrun_duty",
                    "sup_wellpumprun_duty",
                    "sup_ropumprun_duty",
                    "sup_powermeter_d1",
                ]
                seen_numeric_cols: set[str] = set()
                for c in requested_numeric_cols:
                    if (c in plc_proj_df.columns) and (c not in seen_numeric_cols):
                        color_specs.append((f"{c}", str(c), "numeric"))
                        seen_numeric_cols.add(c)

                ncols = max(1, int(len(color_specs)))
                figm = plt.figure(figsize=(5.0 * ncols, 9.2), constrained_layout=True)
                axesm = np.empty((2, ncols), dtype=object)
                for rr in range(2):
                    for cc in range(ncols):
                        axesm[rr, cc] = figm.add_subplot(2, ncols, rr * ncols + cc + 1, projection="3d")
                unknown_mask = np.zeros(len(plc_proj_df), dtype=bool)
                for _uc in ("state_unknown", "state__unknown"):
                    if _uc in plc_proj_df.columns:
                        u = pd.to_numeric(plc_proj_df[_uc], errors="coerce").to_numpy(dtype=float)
                        unknown_mask = unknown_mask | (np.isfinite(u) & (u > 0.5))

                def _plot_plc_panel(
                    ax,
                    *,
                    x: np.ndarray,
                    y: np.ndarray,
                    z: np.ndarray,
                    spec: Tuple[str, str, str],
                    title_prefix: str,
                ) -> None:
                    label, col, mode = spec
                    if col == "__source__":
                        s = src_series.astype(str).fillna("unknown")
                    else:
                        s = plc_proj_df[col]
                    valid_mask = ~unknown_mask

                    if mode == "categorical":
                        cats = s.astype(str).fillna("unknown")
                        labs = sorted(cats[valid_mask].unique().tolist())
                        pal = plt.cm.tab20(np.linspace(0.0, 1.0, max(1, len(labs))))
                        cmap = {lab: pal[i] for i, lab in enumerate(labs)}
                        for lab in labs:
                            m = (cats.to_numpy() == lab) & valid_mask
                            if int(np.sum(m)) <= 0:
                                continue
                            ax.scatter(x[m], y[m], z[m], s=7, alpha=0.4, c=[cmap[lab]], label=str(lab))
                        if len(labs) <= 12:
                            ax.legend(fontsize=7, loc="best")
                    else:
                        v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
                        finite = np.isfinite(v) & valid_mask
                        if finite.any():
                            lo = float(np.nanquantile(v[finite], 0.01))
                            hi = float(np.nanquantile(v[finite], 0.99))
                            if hi <= lo:
                                lo = float(np.nanmin(v[finite]))
                                hi = float(np.nanmax(v[finite]) + 1e-9)
                            vv = np.clip(v, lo, hi)
                            sc = ax.scatter(x[valid_mask], y[valid_mask], z[valid_mask], c=vv[valid_mask], s=7, alpha=0.45, cmap="viridis", vmin=lo, vmax=hi)
                            cb = figm.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
                            cb.ax.tick_params(labelsize=7)
                        else:
                            ax.scatter(x[valid_mask], y[valid_mask], z[valid_mask], s=7, alpha=0.35, c="#777777")
                    ax.set_title(f"{title_prefix} colored by {label}")
                    ax.grid(alpha=0.2)

                for j, spec in enumerate(color_specs):
                    ax_t = axesm[0, j]
                    ax_p = axesm[1, j]
                    _plot_plc_panel(
                        ax_t,
                        x=Z_plc_view[:, 0],
                        y=Z_plc_view[:, 1],
                        z=Z_plc_view[:, 2],
                        spec=spec,
                        title_prefix="True",
                    )
                    _plot_plc_panel(
                        ax_p,
                        x=Z_plc_pred_view[:, 0],
                        y=Z_plc_pred_view[:, 1],
                        z=Z_plc_pred_view[:, 2],
                        spec=spec,
                        title_prefix="Pred",
                    )
                    ax_t.set_xlabel("true_pc1")
                    ax_t.set_ylabel("true_pc2")
                    ax_t.set_zlabel("true_pc3")
                    ax_p.set_xlabel("pred_pc1")
                    ax_p.set_ylabel("pred_pc2")
                    ax_p.set_zlabel("pred_pc3")

                # Shared linear axis bounds across all PLC multicolor 3D panels.
                xyz_all = np.vstack([np.asarray(Z_plc_view[:, :3], dtype=np.float64), np.asarray(Z_plc_pred_view[:, :3], dtype=np.float64)])
                max_abs = np.nanmax(np.abs(xyz_all), axis=0)
                max_abs = np.where(np.isfinite(max_abs) & (max_abs > 1e-9), max_abs, 1.0)
                for rr in range(2):
                    for cc in range(ncols):
                        ax = axesm[rr, cc]
                        ax.set_xlim(-float(max_abs[0]), float(max_abs[0]))
                        ax.set_ylim(-float(max_abs[1]), float(max_abs[1]))
                        ax.set_zlim(-float(max_abs[2]), float(max_abs[2]))

                plc_plot_multicolor_3d_path = out_dir / "plc_pca_true_vs_pred_pc123_multicolor_3d.png"
                figm.savefig(plc_plot_multicolor_3d_path, dpi=170)
                plt.close(figm)

                # Additional 2D projection (PC1 vs PC3) with same coloring.
                fig13, axes13 = plt.subplots(2, ncols, figsize=(4.8 * ncols, 8.0), constrained_layout=True)
                if ncols == 1:
                    axes13 = np.asarray(axes13).reshape(2, 1)

                def _plot_plc_panel_pc13(ax, *, x: np.ndarray, y: np.ndarray, spec: Tuple[str, str, str], title_prefix: str) -> None:
                    label, col, mode = spec
                    if col == "__source__":
                        s = src_series.astype(str).fillna("unknown")
                    else:
                        s = plc_proj_df[col]
                    valid_mask = ~unknown_mask
                    if mode == "categorical":
                        cats = s.astype(str).fillna("unknown")
                        labs = sorted(cats[valid_mask].unique().tolist())
                        pal = plt.cm.tab20(np.linspace(0.0, 1.0, max(1, len(labs))))
                        cmap = {lab: pal[i] for i, lab in enumerate(labs)}
                        for lab in labs:
                            m = (cats.to_numpy() == lab) & valid_mask
                            if int(np.sum(m)) <= 0:
                                continue
                            ax.scatter(x[m], y[m], s=8, alpha=0.4, c=[cmap[lab]], label=str(lab))
                        if len(labs) <= 12:
                            ax.legend(fontsize=7, loc="best")
                    else:
                        v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
                        finite = np.isfinite(v) & valid_mask
                        if finite.any():
                            lo = float(np.nanquantile(v[finite], 0.01))
                            hi = float(np.nanquantile(v[finite], 0.99))
                            if hi <= lo:
                                lo = float(np.nanmin(v[finite]))
                                hi = float(np.nanmax(v[finite]) + 1e-9)
                            vv = np.clip(v, lo, hi)
                            sc = ax.scatter(x[valid_mask], y[valid_mask], c=vv[valid_mask], s=8, alpha=0.45, cmap="viridis", vmin=lo, vmax=hi)
                            cb = fig13.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
                            cb.ax.tick_params(labelsize=7)
                        else:
                            ax.scatter(x[valid_mask], y[valid_mask], s=8, alpha=0.35, c="#777777")
                    ax.set_title(f"{title_prefix} colored by {label}")
                    ax.grid(alpha=0.2)

                for j, spec in enumerate(color_specs):
                    _plot_plc_panel_pc13(axes13[0, j], x=Z_plc_view[:, 0], y=Z_plc_view[:, 2], spec=spec, title_prefix="True")
                    _plot_plc_panel_pc13(axes13[1, j], x=Z_plc_pred_view[:, 0], y=Z_plc_pred_view[:, 2], spec=spec, title_prefix="Pred")
                    axes13[0, j].set_xlabel("true_pc1")
                    axes13[0, j].set_ylabel("true_pc3")
                    axes13[1, j].set_xlabel("pred_pc1")
                    axes13[1, j].set_ylabel("pred_pc3")
                    axes13[0, j].set_xlim(-12.0, 12.0)
                    axes13[0, j].set_ylim(-8.0, 8.0)
                    axes13[1, j].set_xlim(-12.0, 12.0)
                    axes13[1, j].set_ylim(-8.0, 8.0)

                plc_plot_multicolor_pc13_path = out_dir / "plc_pca_true_vs_pred_pc13_multicolor.png"
                fig13.savefig(plc_plot_multicolor_pc13_path, dpi=170)
                plt.close(fig13)
            except Exception:
                plc_plot_3d_path = None
                plc_plot_multicolor_3d_path = None
                plc_plot_multicolor_pc13_path = None

    pann_plot_path: Optional[Path] = None
    pann_plot_multicolor_path: Optional[Path] = None
    pann_plot_multicolor_pc13_path: Optional[Path] = None
    if bool(render_plots) and int(Z_pann.shape[1]) >= 2:
        try:
            import matplotlib.pyplot as plt  # type: ignore

            fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), constrained_layout=True)
            src_vals = src_series.astype(str).fillna("unknown").to_numpy()
            src_labels = sorted(set(src_vals.tolist()))
            palette = plt.cm.tab20(np.linspace(0.0, 1.0, max(1, len(src_labels))))
            src_color = {lab: palette[i] for i, lab in enumerate(src_labels)}

            for lab in src_labels:
                m = src_vals == lab
                if int(np.sum(m)) <= 0:
                    continue
                axes[0].scatter(
                    Z_pann[m, 0],
                    Z_pann[m, 1],
                    s=8,
                    alpha=0.4,
                    c=[src_color[lab]],
                    label=str(lab),
                )
            axes[0].set_title("PANN PCA True (PC1 vs PC2)")
            axes[0].set_xlabel("true_pc1")
            axes[0].set_ylabel("true_pc2")
            axes[0].grid(alpha=0.2)

            for lab in src_labels:
                m = src_vals == lab
                if int(np.sum(m)) <= 0:
                    continue
                axes[1].scatter(
                    Z_pann_pred[m, 0],
                    Z_pann_pred[m, 1],
                    s=8,
                    alpha=0.4,
                    c=[src_color[lab]],
                    label=str(lab),
                )
            axes[1].set_title("PANN PCA Pred (PC1 vs PC2)")
            axes[1].set_xlabel("pred_pc1")
            axes[1].set_ylabel("pred_pc2")
            axes[1].grid(alpha=0.2)
            axes[1].legend(fontsize=8, loc="best")

            pann_plot_path = out_dir / "pann_pca_true_vs_pred_pc12.png"
            fig.savefig(pann_plot_path, dpi=160)
            plt.close(fig)

            # Additional grid with different color modes: source/state/flow/pressure derivatives.
            color_specs: List[Tuple[str, str, str]] = []
            color_specs.append(("source", "__source__", "categorical"))
            state_col = next(
                (c for c in ("state__mode", "state_mode", "state__mode_tw", "primary_class", "state", "mode") if c in pann_proj_df.columns),
                None,
            )
            if state_col is not None:
                color_specs.append((f"state__mode ({state_col})", str(state_col), "categorical"))

            requested_numeric_cols = [
                "deliveryflow__mean_tw",
                "deliverypressure__mean_tw",
                "deliveryflow__d1",
                "deliverypressure__d1",
                "inletpressure__mean_tw",
                "inletpressure__d1",
                "concentrateflow__mean_tw",
                "concentratepressure__mean_tw",
                "concentrateflow__d1",
                "concentratepressure__d1",
                "ropressure__mean_tw",
                "ropressure__d1",
                "ropumprun_duty",
                "deliveryrun_duty",
                "inletrun__duty",
                "flushrun__duty",
                "proddiversionrun__duty",
                "inletrun__transitions",
                "flushrun__transitions",
                "proddiversionrun__transitions",
                "wellpumprun__duty",
                "powermeter__d1",
                # Fallback aliases
                "sup_deliveryflow_mean_tw",
                "sup_deliverypressure_mean_tw",
                "sup_deliveryflow_d1",
                "sup_deliverypressure_d1",
                "sup_inletpressure_mean_tw",
                "sup_inletpressure_d1",
                "sup_concentrateflow_mean_tw",
                "sup_concentratepressure_mean_tw",
                "sup_concentrateflow_d1",
                "sup_concentratepressure_d1",
                "sup_ropressure_mean_tw",
                "sup_ropressure_d1",
                "sup_deliveryrun_duty",
                "sup_inletrun_duty",
                "sup_flushrun_duty",
                "sup_proddiversionrun_duty",
                "sup_wellpumprun_duty",
                "sup_ropumprun_duty",
                "sup_powermeter_d1",
            ]
            seen_numeric_cols: set[str] = set()
            for c in requested_numeric_cols:
                if (c in pann_proj_df.columns) and (c not in seen_numeric_cols):
                    color_specs.append((f"{c}", str(c), "numeric"))
                    seen_numeric_cols.add(c)

            if int(Z_pann.shape[1]) >= 3:
                ncols = max(1, int(len(color_specs)))
                fig2 = plt.figure(figsize=(5.0 * ncols, 9.2), constrained_layout=True)
                axes2 = np.empty((2, ncols), dtype=object)
                for rr in range(2):
                    for cc in range(ncols):
                        axes2[rr, cc] = fig2.add_subplot(2, ncols, rr * ncols + cc + 1, projection="3d")
                unknown_mask = np.zeros(len(pann_proj_df), dtype=bool)
                for _uc in ("state_unknown", "state__unknown"):
                    if _uc in pann_proj_df.columns:
                        u = pd.to_numeric(pann_proj_df[_uc], errors="coerce").to_numpy(dtype=float)
                        unknown_mask = unknown_mask | (np.isfinite(u) & (u > 0.5))

                def _plot_panel(
                    ax,
                    *,
                    x: np.ndarray,
                    y: np.ndarray,
                    z: np.ndarray,
                    spec: Tuple[str, str, str],
                    title_prefix: str,
                ) -> None:
                    label, col, mode = spec
                    if col == "__source__":
                        s = src_series.astype(str).fillna("unknown")
                    else:
                        s = pann_proj_df[col]
                    valid_mask = ~unknown_mask

                    if mode == "categorical":
                        cats = s.astype(str).fillna("unknown")
                        labs = sorted(cats[valid_mask].unique().tolist())
                        pal = plt.cm.tab20(np.linspace(0.0, 1.0, max(1, len(labs))))
                        cmap = {lab: pal[i] for i, lab in enumerate(labs)}
                        for lab in labs:
                            m = (cats.to_numpy() == lab) & valid_mask
                            if int(np.sum(m)) <= 0:
                                continue
                            ax.scatter(x[m], y[m], z[m], s=7, alpha=0.4, c=[cmap[lab]], label=str(lab))
                        if len(labs) <= 12:
                            ax.legend(fontsize=7, loc="best")
                    else:
                        v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
                        finite = np.isfinite(v) & valid_mask
                        if finite.any():
                            lo = float(np.nanquantile(v[finite], 0.01))
                            hi = float(np.nanquantile(v[finite], 0.99))
                            if hi <= lo:
                                lo = float(np.nanmin(v[finite]))
                                hi = float(np.nanmax(v[finite]) + 1e-9)
                            vv = np.clip(v, lo, hi)
                            sc = ax.scatter(x[valid_mask], y[valid_mask], z[valid_mask], c=vv[valid_mask], s=7, alpha=0.45, cmap="viridis", vmin=lo, vmax=hi)
                            cb = fig2.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
                            cb.ax.tick_params(labelsize=7)
                        else:
                            ax.scatter(x[valid_mask], y[valid_mask], z[valid_mask], s=7, alpha=0.35, c="#777777")
                    ax.set_title(f"{title_prefix} colored by {label}")
                    ax.grid(alpha=0.2)

                for j, spec in enumerate(color_specs):
                    ax_t = axes2[0, j]
                    ax_p = axes2[1, j]
                    _plot_panel(
                        ax_t,
                        x=Z_pann[:, 0],
                        y=Z_pann[:, 1],
                        z=Z_pann[:, 2],
                        spec=spec,
                        title_prefix="True",
                    )
                    _plot_panel(
                        ax_p,
                        x=Z_pann_pred[:, 0],
                        y=Z_pann_pred[:, 1],
                        z=Z_pann_pred[:, 2],
                        spec=spec,
                        title_prefix="Pred",
                    )
                    ax_t.set_xlabel("true_pc1")
                    ax_t.set_ylabel("true_pc2")
                    ax_t.set_zlabel("true_pc3")
                    ax_p.set_xlabel("pred_pc1")
                    ax_p.set_ylabel("pred_pc2")
                    ax_p.set_zlabel("pred_pc3")

                # Shared linear axis bounds across all PANN multicolor 3D panels.
                xyz_all = np.vstack([np.asarray(Z_pann[:, :3], dtype=np.float64), np.asarray(Z_pann_pred[:, :3], dtype=np.float64)])
                max_abs = np.nanmax(np.abs(xyz_all), axis=0)
                max_abs = np.where(np.isfinite(max_abs) & (max_abs > 1e-9), max_abs, 1.0)
                for rr in range(2):
                    for cc in range(ncols):
                        ax = axes2[rr, cc]
                        ax.set_xlim(-float(max_abs[0]), float(max_abs[0]))
                        ax.set_ylim(-float(max_abs[1]), float(max_abs[1]))
                        ax.set_zlim(-float(max_abs[2]), float(max_abs[2]))

                pann_plot_multicolor_path = out_dir / "pann_pca_true_vs_pred_pc123_multicolor_3d.png"
                fig2.savefig(pann_plot_multicolor_path, dpi=170)
                plt.close(fig2)

                # Additional 2D projection (PC1 vs PC3) with same coloring.
                fig13, axes13 = plt.subplots(2, ncols, figsize=(4.8 * ncols, 8.0), constrained_layout=True)
                if ncols == 1:
                    axes13 = np.asarray(axes13).reshape(2, 1)

                def _plot_panel_pc13(ax, *, x: np.ndarray, y: np.ndarray, spec: Tuple[str, str, str], title_prefix: str) -> None:
                    label, col, mode = spec
                    if col == "__source__":
                        s = src_series.astype(str).fillna("unknown")
                    else:
                        s = pann_proj_df[col]
                    valid_mask = ~unknown_mask
                    if mode == "categorical":
                        cats = s.astype(str).fillna("unknown")
                        labs = sorted(cats[valid_mask].unique().tolist())
                        pal = plt.cm.tab20(np.linspace(0.0, 1.0, max(1, len(labs))))
                        cmap = {lab: pal[i] for i, lab in enumerate(labs)}
                        for lab in labs:
                            m = (cats.to_numpy() == lab) & valid_mask
                            if int(np.sum(m)) <= 0:
                                continue
                            ax.scatter(x[m], y[m], s=8, alpha=0.4, c=[cmap[lab]], label=str(lab))
                        if len(labs) <= 12:
                            ax.legend(fontsize=7, loc="best")
                    else:
                        v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
                        finite = np.isfinite(v) & valid_mask
                        if finite.any():
                            lo = float(np.nanquantile(v[finite], 0.01))
                            hi = float(np.nanquantile(v[finite], 0.99))
                            if hi <= lo:
                                lo = float(np.nanmin(v[finite]))
                                hi = float(np.nanmax(v[finite]) + 1e-9)
                            vv = np.clip(v, lo, hi)
                            sc = ax.scatter(x[valid_mask], y[valid_mask], c=vv[valid_mask], s=8, alpha=0.45, cmap="viridis", vmin=lo, vmax=hi)
                            cb = fig13.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
                            cb.ax.tick_params(labelsize=7)
                        else:
                            ax.scatter(x[valid_mask], y[valid_mask], s=8, alpha=0.35, c="#777777")
                    ax.set_title(f"{title_prefix} colored by {label}")
                    ax.grid(alpha=0.2)

                for j, spec in enumerate(color_specs):
                    _plot_panel_pc13(axes13[0, j], x=Z_pann[:, 0], y=Z_pann[:, 2], spec=spec, title_prefix="True")
                    _plot_panel_pc13(axes13[1, j], x=Z_pann_pred[:, 0], y=Z_pann_pred[:, 2], spec=spec, title_prefix="Pred")
                    axes13[0, j].set_xlabel("true_pc1")
                    axes13[0, j].set_ylabel("true_pc3")
                    axes13[1, j].set_xlabel("pred_pc1")
                    axes13[1, j].set_ylabel("pred_pc3")
                    axes13[0, j].set_xlim(-12.0, 12.0)
                    axes13[0, j].set_ylim(-8.0, 8.0)
                    axes13[1, j].set_xlim(-12.0, 12.0)
                    axes13[1, j].set_ylim(-8.0, 8.0)

                pann_plot_multicolor_pc13_path = out_dir / "pann_pca_true_vs_pred_pc13_multicolor.png"
                fig13.savefig(pann_plot_multicolor_pc13_path, dpi=170)
                plt.close(fig13)
            else:
                ncols = max(1, int(len(color_specs)))
                fig2, axes2 = plt.subplots(2, ncols, figsize=(4.8 * ncols, 8.0), constrained_layout=True)
                if ncols == 1:
                    axes2 = np.asarray(axes2).reshape(2, 1)

                def _plot_panel(ax, *, x: np.ndarray, y: np.ndarray, spec: Tuple[str, str, str], title_prefix: str) -> None:
                    label, col, mode = spec
                    if col == "__source__":
                        s = src_series.astype(str).fillna("unknown")
                    else:
                        s = pann_proj_df[col]

                    if mode == "categorical":
                        cats = s.astype(str).fillna("unknown")
                        labs = sorted(cats.unique().tolist())
                        pal = plt.cm.tab20(np.linspace(0.0, 1.0, max(1, len(labs))))
                        cmap = {lab: pal[i] for i, lab in enumerate(labs)}
                        for lab in labs:
                            m = (cats.to_numpy() == lab)
                            if int(np.sum(m)) <= 0:
                                continue
                            ax.scatter(x[m], y[m], s=8, alpha=0.4, c=[cmap[lab]], label=str(lab))
                        if len(labs) <= 12:
                            ax.legend(fontsize=7, loc="best")
                    else:
                        v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
                        finite = np.isfinite(v)
                        if finite.any():
                            lo = float(np.nanquantile(v[finite], 0.01))
                            hi = float(np.nanquantile(v[finite], 0.99))
                            if hi <= lo:
                                lo = float(np.nanmin(v[finite]))
                                hi = float(np.nanmax(v[finite]) + 1e-9)
                            vv = np.clip(v, lo, hi)
                            sc = ax.scatter(x, y, c=vv, s=8, alpha=0.45, cmap="viridis", vmin=lo, vmax=hi)
                            cb = fig2.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
                            cb.ax.tick_params(labelsize=7)
                        else:
                            ax.scatter(x, y, s=8, alpha=0.35, c="#777777")
                    ax.set_title(f"{title_prefix} colored by {label}")
                    ax.grid(alpha=0.2)

                for j, spec in enumerate(color_specs):
                    ax_t = axes2[0, j]
                    ax_p = axes2[1, j]
                    _plot_panel(ax_t, x=Z_pann[:, 0], y=Z_pann[:, 1], spec=spec, title_prefix="True")
                    _plot_panel(ax_p, x=Z_pann_pred[:, 0], y=Z_pann_pred[:, 1], spec=spec, title_prefix="Pred")
                    ax_t.set_xlabel("true_pc1")
                    ax_t.set_ylabel("true_pc2")
                    ax_p.set_xlabel("pred_pc1")
                    ax_p.set_ylabel("pred_pc2")

                pann_plot_multicolor_path = out_dir / "pann_pca_true_vs_pred_pc12_multicolor.png"
                fig2.savefig(pann_plot_multicolor_path, dpi=160)
                plt.close(fig2)
        except Exception:
            pann_plot_path = None
            pann_plot_multicolor_path = None
            pann_plot_multicolor_pc13_path = None

    def _split_metrics(yt: np.ndarray, yp: np.ndarray) -> Dict[str, Any]:
        if is_plc_encoder:
            return {}
        if len(yt) <= 0:
            return {}
        if mode == "multiclass":
            acc = float(np.mean(yt == yp))
            return {
                "accuracy": acc,
                "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
                "f1_macro": float(f1_score(yt, yp, average="macro", zero_division=0)),
                "precision_macro": float(precision_score(yt, yp, average="macro", zero_division=0)),
                "recall_macro": float(recall_score(yt, yp, average="macro", zero_division=0)),
                "n_rows": int(len(yt)),
            }
        if mode == "multiregression":
            return _metrics_multiregression(
                y_true=np.asarray(yt, dtype=np.float64),
                y_pred=np.asarray(yp, dtype=np.float64),
                target_cols=list(y_meta.get("target_cols") or []),
            )
        yt_bin = np.asarray(yt).astype(int)
        yp_bin = np.asarray(yp).astype(int)
        exact = float(np.mean(np.all(yt == yp, axis=1)))
        per_target = {}
        for j, c in enumerate(y_meta["target_cols"]):
            ytj = yt_bin[:, j]
            ypj = yp_bin[:, j]
            support_pos = int(np.sum(ytj == 1))
            support_neg = int(np.sum(ytj == 0))
            pred_pos = int(np.sum(ypj == 1))
            pred_neg = int(np.sum(ypj == 0))
            tp = int(np.sum((ytj == 1) & (ypj == 1)))
            fp = int(np.sum((ytj == 0) & (ypj == 1)))
            fn = int(np.sum((ytj == 1) & (ypj == 0)))
            tn = int(np.sum((ytj == 0) & (ypj == 0)))
            per_target[str(c)] = {
                "accuracy": float(np.mean(ytj == ypj)),
                "precision": float(precision_score(ytj, ypj, zero_division=0)),
                "recall": float(recall_score(ytj, ypj, zero_division=0)),
                "f1": float(f1_score(ytj, ypj, zero_division=0)),
                "support_pos": support_pos,
                "support_neg": support_neg,
                "pred_pos": pred_pos,
                "pred_neg": pred_neg,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        return {
            "exact_match": exact,
            "per_target": per_target,
            "macro_precision": float(precision_score(yt_bin, yp_bin, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(yt_bin, yp_bin, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(yt_bin, yp_bin, average="macro", zero_division=0)),
            "n_rows": int(len(yt)),
        }

    by_source_test: Dict[str, Any] = {}
    if len(idx_test) > 0:
        src = src_series.iloc[idx_test].astype(str).fillna("unknown").to_numpy()
        for s in sorted(set(src.tolist())):
            m = src == s
            if int(np.sum(m)) <= 0:
                continue
            if is_plc_encoder:
                if Z_plc is not None and Z_plc_pred is not None:
                    zr = _r2_payload(Z_plc[idx_test][m], Z_plc_pred[idx_test][m])
                    node: Dict[str, Any] = {
                        "plc_r2_mean": zr.get("r2_mean"),
                        "plc_r2_per_target": zr.get("r2_per_component"),
                        "n_rows": int(np.sum(m)),
                    }
                    if plc_target_mode == "raw":
                        node["plc_target_r2_mean"] = zr.get("r2_mean")
                        node["plc_target_r2_per_feature"] = zr.get("r2_per_component")
                        node["plc_target_r2_by_feature"] = _named_values(
                            zr.get("r2_per_component") or [],
                            plc_target_names,
                            default_prefix="feature",
                        )
                    else:
                        node["plc_pca_r2_mean"] = zr.get("r2_mean")
                        node["plc_pca_r2_per_component"] = zr.get("r2_per_component")
                    by_source_test[str(s)] = node
            else:
                by_source_test[str(s)] = _split_metrics(yte_t[m], yte_p[m])

    if is_plc_encoder or mode == "multiregression":
        confusion_by_split = {"train": {}, "test": {}, "val": {}}
    elif mode == "multiclass":
        class_labels = list(y_meta.get("classes") or [])
        label_ids = list(range(len(class_labels)))
        def _cm_mc(yt, yp):
            if len(yt) <= 0:
                return {"labels": class_labels, "matrix": [], "n_rows": 0}
            cm = confusion_matrix(yt, yp, labels=label_ids)
            return {"labels": class_labels, "matrix": cm.tolist(), "n_rows": int(len(yt))}
        confusion_by_split = {
            "train": _cm_mc(ytr_t, ytr_p),
            "test": _cm_mc(yte_t, yte_p),
            "val": (_cm_mc(yva_t, yva_p) if len(idx_val) else {}),
        }
    else:
        confusion_by_split = {
            "train": _build_confusion_payload(ytr_t, ytr_p, target_cols=y_meta["target_cols"]),
            "test": _build_confusion_payload(yte_t, yte_p, target_cols=y_meta["target_cols"]),
            "val": (_build_confusion_payload(yva_t, yva_p, target_cols=y_meta["target_cols"]) if len(idx_val) else {}),
        }
    confusion_by_source_test: Dict[str, Any] = {}
    if (not is_plc_encoder) and len(idx_test) > 0:
        src = src_series.iloc[idx_test].astype(str).fillna("unknown").to_numpy()
        for s in sorted(set(src.tolist())):
            m = src == s
            if int(np.sum(m)) <= 0:
                continue
            if mode == "multiclass":
                class_labels = list(y_meta.get("classes") or [])
                label_ids = list(range(len(class_labels)))
                cm = confusion_matrix(yte_t[m], yte_p[m], labels=label_ids)
                confusion_by_source_test[str(s)] = {
                    "labels": class_labels,
                    "matrix": cm.tolist(),
                    "n_rows": int(np.sum(m)),
                }
            elif mode == "multiregression":
                confusion_by_source_test[str(s)] = {}
            else:
                confusion_by_source_test[str(s)] = _build_confusion_payload(
                    yte_t[m], yte_p[m], target_cols=y_meta["target_cols"]
                )

    conf_artifacts: Dict[str, Any] = {}
    if bool(render_plots) and (not is_plc_encoder) and mode != "multiregression":
        conf_dir = out_dir / "confusion_multitask"
        test_conf = confusion_by_split.get("test") or {}
        if test_conf.get("labels"):
            out_png = conf_dir / "confusion_test_multiclass_exact.png"
            if _plot_confusion_png(
                labels=list(test_conf["labels"]),
                matrix=list(test_conf["matrix"]),
                title=("Test Confusion (multiclass)" if mode == "multiclass" else "Test Confusion (2-hot exact class)"),
                out_png=out_png,
            ):
                conf_artifacts["test_multiclass_exact_png"] = str(out_png)
        by_src_png: Dict[str, str] = {}
        for src_name, node in confusion_by_source_test.items():
            if not node.get("labels"):
                continue
            out_png = conf_dir / f"confusion_test_source_{src_name}.png"
            if _plot_confusion_png(
                labels=list(node["labels"]),
                matrix=list(node["matrix"]),
                title=f"Test Confusion (source={src_name})",
                out_png=out_png,
            ):
                by_src_png[str(src_name)] = str(out_png)
        if by_src_png:
            conf_artifacts["test_by_source_multiclass_exact_png"] = by_src_png

    model_path = out_dir / "audio_pretrained_embedding_multitask.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "task_mode": str(mode),
            "input_dim": int(X_emb.shape[1]),
            "hidden": hidden,
            "z_dim": int(z_dim),
            "n_targets": int(y_dim) if mode == "multiclass" else (int(Y.shape[1]) if mode in ("multilabel", "multiregression") else 0),
            "target_col": (str(target_col) if mode == "multiclass" else None),
            "target_cols": (list(y_meta.get("target_cols") or []) if mode in ("multilabel", "multiregression") else []),
            "class_names": (list(y_meta.get("classes") or []) if mode == "multiclass" else None),
            "regression_target_mean": ([float(x) for x in y_reg_mean_np.tolist()] if y_reg_mean_np is not None else []),
            "regression_target_std": ([float(x) for x in y_reg_std_np.tolist()] if y_reg_std_np is not None else []),
            "pann_pca_weight": 0.0,
            "aux_plc_weight": float(aux_plc_weight),
            "plc_contrastive_weight": float(plc_con_w),
            "plc_contrastive_temperature": float(plc_con_temp),
            "main_task_weight": float(main_w),
        },
        str(model_path),
    )

    plc_encoder_path: Optional[Path] = None
    if bool(aux_plc_pca):
        plc_encoder_path = out_dir / "audio_pretrained_embedding_plc_encoder.pt"
        torch.save(
            {
                "bundle_type": "audio_pretrained_embedding_plc_encoder",
                "state_dict": model.state_dict(),
                "input_dim": int(X_emb.shape[1]),
                "hidden": hidden,
                "z_dim": int(z_dim),
                "task_mode": str(mode),
                "target_col": (str(target_col) if mode == "multiclass" else None),
                "target_cols": (list(y_meta.get("target_cols") or []) if mode in ("multilabel", "multiregression") else []),
                "main_task_weight": float(main_w),
                "pann_pca_weight": 0.0,
                "aux_plc_weight": float(aux_plc_weight),
                "plc_contrastive_weight": float(plc_con_w),
                "plc_contrastive_temperature": float(plc_con_temp),
            },
            str(plc_encoder_path),
        )

    plc_alignment = (_r2_payload(Z_plc, Z_plc_pred) if (Z_plc is not None and Z_plc_pred is not None) else None)
    metrics = {
        "task": (
            "multitask_multiclass"
            if mode == "multiclass"
            else ("multitask_2hot" if mode == "multilabel" else ("multitask_multiregression" if mode == "multiregression" else "plc_pca_encoder"))
        ),
        "target_meta": y_meta,
        "backend": "panns_embeddings",
        "split_source": split_source,
        "n_rows": int(len(df2)),
        "n_train": int(len(idx_train)),
        "n_test": int(len(idx_test)),
        "n_val": int(len(idx_val)),
        "embedding_pca_visualization": {
            "n_components": int(pann_meta["n_components"]),
            "variance_ratio_captured": float(pann_meta["variance_ratio_captured"]),
            "supervised_target": False,
        },
        "aux_plc_pca": plc_meta,
        "pca_alignment_metrics": {
            "plc_pca": plc_alignment,
        },
        "plc_alignment_metrics": {
            "target_mode": str(plc_target_mode),
            "plc_r2_mean": (plc_alignment.get("r2_mean") if isinstance(plc_alignment, dict) else None),
            "plc_r2_per_target": (plc_alignment.get("r2_per_component") if isinstance(plc_alignment, dict) else []),
            "plc_r2_by_target": (
                _named_values(
                    plc_alignment.get("r2_per_component") or [],
                    plc_target_names,
                    default_prefix=("feature" if plc_target_mode == "raw" else "component"),
                )
                if isinstance(plc_alignment, dict)
                else {}
            ),
        },
        "train_metrics": _split_metrics(ytr_t, ytr_p),
        "test_metrics": _split_metrics(yte_t, yte_p),
        "val_metrics": _split_metrics(yva_t, yva_p) if len(idx_val) else {},
        "metrics_by_source": {"test": by_source_test},
        "confusion_by_split": confusion_by_split,
        "confusion_by_source": {"test": confusion_by_source_test},
        "epoch_history": history,
        "train_params": {
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate),
            "weight_decay": float(weight_decay),
            "encoder_hidden": hidden,
            "encoder_dropout": float(encoder_dropout),
            "eval_every": int(eval_every),
            "main_task_weight": float(main_w),
            "plc_contrastive_weight": float(plc_con_w),
            "plc_contrastive_temperature": float(plc_con_temp),
            "best_model_metric": str(metric_mode),
            "best_model_split": str(split_mode),
            "render_plots": bool(render_plots),
            "source_filter_col": (src_filter_col if src_filter_vals else None),
            "source_filter_values": (src_filter_vals if src_filter_vals else []),
            "drop_state_unknown": bool(drop_state_unknown),
            "state_unknown_col": (str(state_unknown_col_used) if state_unknown_col_used else None),
            "drop_state_unknown_scope": str(drop_unknown_scope),
            "multilabel_pos_weight": bool(multilabel_pos_weight),
            "multilabel_pos_weight_values": (
                [float(x) for x in bce_pos_weight_np.tolist()] if bce_pos_weight_np is not None else []
            ),
            "multilabel_pos_weight_by_target": (
                {
                    str(name): float(bce_pos_weight_np[i])
                    for i, name in enumerate(list(y_meta.get("target_cols") or []))
                }
                if (bce_pos_weight_np is not None and mode == "multilabel")
                else {}
            ),
        },
        "best_model": {
            "path": str(best_ckpt_path) if best_ckpt_path.exists() else None,
            "plc_encoder_path": (str(best_plc_ckpt_path) if (bool(aux_plc_pca) and best_plc_ckpt_path.exists()) else None),
            "epoch": best_epoch,
            "score": best_score,
            "metric": str(metric_mode),
            "split": str(split_mode),
        },
        "artifacts": {
            "model_path": str(model_path),
            "best_model_path": (str(best_ckpt_path) if best_ckpt_path.exists() else None),
            "embedding_cache": str(emb_cache),
            "input_embeddings_npz": (str(embeddings_npz) if embeddings_npz is not None else None),
            "pann_pca_model": str(out_dir / "pann_embedding_pca_model.npz"),
            "plc_aux_pca_model": (str(out_dir / "plc_aux_pca_model.npz") if bool(aux_plc_pca) else None),
            "pann_true_vs_pred_parquet": str(pann_proj_path),
            "multilabel_pred_detail_parquet": (str(pred_detail_path) if pred_detail_path is not None else None),
            "plc_true_vs_pred_parquet": (str(plc_proj_path) if plc_proj_path is not None else None),
            "plc_true_vs_pred_plot_pc123_3d": (str(plc_plot_3d_path) if plc_plot_3d_path is not None else None),
            "plc_true_vs_pred_plot_pc123_multicolor_3d": (
                str(plc_plot_multicolor_3d_path) if plc_plot_multicolor_3d_path is not None else None
            ),
            "plc_true_vs_pred_plot_pc13_multicolor": (
                str(plc_plot_multicolor_pc13_path) if plc_plot_multicolor_pc13_path is not None else None
            ),
            "pann_true_vs_pred_plot_pc12": (str(pann_plot_path) if pann_plot_path is not None else None),
            "pann_true_vs_pred_plot_pc12_multicolor": (
                str(pann_plot_multicolor_path) if pann_plot_multicolor_path is not None else None
            ),
            "pann_true_vs_pred_plot_pc13_multicolor": (
                str(pann_plot_multicolor_pc13_path) if pann_plot_multicolor_pc13_path is not None else None
            ),
            "confusion": conf_artifacts,
            "plc_encoder_path": (str(plc_encoder_path) if plc_encoder_path is not None else None),
            "plc_encoder_best_path": (
                str(best_plc_ckpt_path) if (bool(aux_plc_pca) and best_plc_ckpt_path.exists()) else None
            ),
        },
    }
    metrics_path = out_dir / "audio_pretrained_embedding_multitask_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return AudioPretrainedEmbeddingMultitaskResult(out_dir=out_dir, metrics_path=metrics_path, model_path=model_path)
