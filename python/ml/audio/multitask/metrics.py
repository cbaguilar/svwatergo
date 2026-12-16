"""Multitask/PLC-PCA metrics, confusion payloads, and plots."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

try:
    from sklearn.metrics import confusion_matrix, f1_score, precision_score, r2_score, recall_score
except Exception as e:
    raise RuntimeError("Missing scikit-learn. Install: pip install scikit-learn") from e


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
