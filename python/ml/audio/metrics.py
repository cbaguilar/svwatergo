"""Classification metrics, threshold tuning, and confusion summaries."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
except Exception as e:  # pragma: no cover - dependency guard
    raise RuntimeError("Missing scikit-learn. Install: pip install scikit-learn") from e


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray],
    *,
    task: str,
) -> Dict[str, Any]:
    average = "binary" if task == "binary" else "macro"
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if task == "binary" and y_score is not None:
        try:
            out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except Exception:
            pass
    return out


def metrics_multilabel(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray],
    class_names: List[str],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    per_label: Dict[str, Any] = {}
    f1_vals: List[float] = []
    prec_vals: List[float] = []
    rec_vals: List[float] = []
    for j, name in enumerate(class_names):
        yt = y_true[:, j].astype(np.int64)
        yp = y_pred[:, j].astype(np.int64)
        ys = y_score[:, j] if y_score is not None else None
        m = classification_metrics(yt, yp, ys, task="binary")
        per_label[str(name)] = m
        f1_vals.append(float(m.get("f1", 0.0)))
        prec_vals.append(float(m.get("precision", 0.0)))
        rec_vals.append(float(m.get("recall", 0.0)))
    out["per_label"] = per_label
    out["macro_f1"] = float(np.mean(f1_vals)) if f1_vals else 0.0
    out["macro_precision"] = float(np.mean(prec_vals)) if prec_vals else 0.0
    out["macro_recall"] = float(np.mean(rec_vals)) if rec_vals else 0.0
    out["exact_match_accuracy"] = float(np.mean(np.all(y_true == y_pred, axis=1))) if len(y_true) else 0.0
    return out


def metrics_multiregression(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    out: Dict[str, Any] = {}
    per_target: Dict[str, Any] = {}
    maes: List[float] = []
    rmses: List[float] = []
    for j, name in enumerate(class_names):
        e = yp[:, j] - yt[:, j]
        mae = float(np.mean(np.abs(e))) if len(e) else 0.0
        rmse = float(np.sqrt(np.mean(np.square(e)))) if len(e) else 0.0
        per_target[str(name)] = {"mae": mae, "rmse": rmse}
        maes.append(mae)
        rmses.append(rmse)
    out["per_target"] = per_target
    out["mae_mean"] = float(np.mean(maes)) if maes else 0.0
    out["rmse_mean"] = float(np.mean(rmses)) if rmses else 0.0
    return out


def apply_binary_threshold(scores: np.ndarray, threshold: float) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    return (s >= float(threshold)).astype(np.int64)


def binary_prf(yt: np.ndarray, yp: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(yt, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(yp, dtype=np.int64).reshape(-1)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float((2.0 * precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def tune_binary_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    default_threshold: float = 0.5,
    n_steps: int = 201,
) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    ys = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if len(yt) == 0 or len(ys) == 0 or len(yt) != len(ys):
        return {
            "threshold": float(default_threshold),
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "n_rows": int(len(yt)),
            "status": "default_no_data",
        }

    best: Dict[str, Any] = {
        "threshold": float(default_threshold),
        "precision": 0.0,
        "recall": 0.0,
        "f1": -1.0,
    }
    for t in np.linspace(0.0, 1.0, int(max(2, n_steps))):
        yp = apply_binary_threshold(ys, float(t))
        m = binary_prf(yt, yp)
        cand = {
            "threshold": float(t),
            "precision": float(m["precision"]),
            "recall": float(m["recall"]),
            "f1": float(m["f1"]),
        }
        key_cand = (cand["f1"], cand["precision"], cand["recall"], cand["threshold"])
        key_best = (best["f1"], best["precision"], best["recall"], best["threshold"])
        if key_cand > key_best:
            best = cand

    best["n_rows"] = int(len(yt))
    best["status"] = "tuned"
    return best


def predict_from_scores(
    *,
    task: str,
    y_score: Optional[np.ndarray],
    thresholds: Optional[List[float]] = None,
    default_threshold: float = 0.5,
) -> Optional[np.ndarray]:
    if y_score is None:
        return None
    if task == "binary":
        thr = float(thresholds[0]) if thresholds else float(default_threshold)
        return apply_binary_threshold(y_score, thr)
    if task == "multilabel":
        ys = np.asarray(y_score, dtype=np.float64)
        if ys.ndim != 2:
            raise ValueError(f"Expected 2D multilabel scores, got {ys.shape}")
        if thresholds and len(thresholds) == ys.shape[1]:
            thr = np.asarray(thresholds, dtype=np.float64).reshape(1, -1)
        else:
            thr = np.full((1, ys.shape[1]), float(default_threshold), dtype=np.float64)
        return (ys >= thr).astype(np.int64)
    return None


def exact_match_acc(y_true: Optional[np.ndarray], y_pred: Optional[np.ndarray], *, task: str) -> float:
    if y_true is None or y_pred is None:
        return 0.0
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.shape[0] == 0 or yp.shape[0] == 0:
        return 0.0
    if task == "multilabel":
        return float(np.mean(np.all(yt == yp, axis=1)))
    return float(np.mean(yt == yp))


def metrics_by_source(
    *,
    task: str,
    y_true_all: np.ndarray,
    y_pred_all: np.ndarray,
    y_score_all: Optional[np.ndarray],
    source_all: pd.Series,
    idx: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if idx is None or len(idx) == 0:
        return out
    src_split = source_all.iloc[idx].astype(str).fillna("unknown")
    if src_split.empty:
        return out
    for src in sorted(src_split.unique().tolist()):
        m = src_split.to_numpy() == src
        if not np.any(m):
            continue
        y_true = y_true_all[idx][m]
        y_pred = y_pred_all[idx][m]
        y_score = y_score_all[idx][m] if y_score_all is not None else None
        if task == "multilabel":
            metrics = metrics_multilabel(
                y_true=np.asarray(y_true, dtype=np.int64),
                y_pred=np.asarray(y_pred, dtype=np.int64),
                y_score=np.asarray(y_score, dtype=np.float64) if y_score is not None else None,
                class_names=list(class_names or []),
            )
        elif task == "multiregression":
            metrics = metrics_multiregression(
                y_true=np.asarray(y_true, dtype=np.float64),
                y_pred=np.asarray(y_pred, dtype=np.float64),
                class_names=list(class_names or []),
            )
        else:
            metrics = classification_metrics(
                np.asarray(y_true),
                np.asarray(y_pred),
                np.asarray(y_score) if y_score is not None else None,
                task=task,
            )
        metrics["n_rows"] = int(np.sum(m))
        out[str(src)] = metrics
    return out


def confusion_counts(cm: np.ndarray) -> Dict[str, int]:
    m = np.asarray(cm, dtype=np.int64)
    total = int(np.sum(m))
    if m.shape == (2, 2):
        tn = int(m[0, 0])
        fp = int(m[0, 1])
        fn = int(m[1, 0])
        tp = int(m[1, 1])
        return {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "total": total}
    return {"total": total}


def plot_confusion_grid(
    *,
    entries: List[Tuple[str, np.ndarray, int]],
    label_names: List[str],
    title: str,
    out_png: Path,
) -> bool:
    if not entries:
        return False
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return False

    n = len(entries)
    ncols = 3 if n >= 3 else n
    nrows = int(np.ceil(float(n) / float(max(1, ncols))))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 4.2 * nrows), dpi=130)
    if not isinstance(axes, np.ndarray):
        axes_arr = np.asarray([axes], dtype=object)
    else:
        axes_arr = axes.reshape(-1)

    vmax = max(float(np.max(cm)) for _, cm, _ in entries) if entries else 1.0
    vmax = max(vmax, 1.0)
    for i, (src, cm, n_rows) in enumerate(entries):
        ax = axes_arr[i]
        mat = np.asarray(cm, dtype=np.int64)
        ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=vmax)
        ax.set_title(f"{src}\nn={n_rows}", fontsize=9)
        ax.set_xlabel("Pred")
        ax.set_ylabel("True")
        ticks = np.arange(len(label_names))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(label_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(label_names, fontsize=8)
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                v = int(mat[r, c])
                color = "white" if v > (0.55 * vmax) else "black"
                ax.text(c, r, str(v), ha="center", va="center", fontsize=8, color=color)
    for j in range(len(entries), len(axes_arr)):
        axes_arr[j].axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return True


def build_confusion_by_source(
    *,
    task: str,
    y_true_all: np.ndarray,
    y_pred_all: np.ndarray,
    source_all: pd.Series,
    split_indices: Dict[str, np.ndarray],
    class_names: List[str],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    src_all = source_all.astype(str).fillna("unknown").reset_index(drop=True)
    for split_name, idx in split_indices.items():
        split_out: Dict[str, Any] = {}
        idx_use = np.asarray(idx, dtype=np.int64)
        if idx_use.size == 0:
            out[split_name] = split_out
            continue
        src_split = src_all.iloc[idx_use]
        for src in sorted(src_split.unique().tolist()):
            m = src_split.to_numpy() == src
            if not np.any(m):
                continue
            yt = np.asarray(y_true_all[idx_use][m])
            yp = np.asarray(y_pred_all[idx_use][m])
            if task == "multilabel":
                per_label: Dict[str, Any] = {}
                for j, name in enumerate(class_names):
                    cm = confusion_matrix(
                        yt[:, j].astype(np.int64),
                        yp[:, j].astype(np.int64),
                        labels=[0, 1],
                    ).astype(np.int64)
                    per_label[str(name)] = {
                        "labels": ["0", "1"],
                        "matrix": cm.tolist(),
                        "counts": confusion_counts(cm),
                    }
                split_out[str(src)] = {"n_rows": int(np.sum(m)), "per_label": per_label}
            else:
                if task == "binary":
                    labels = [0, 1]
                    label_names = class_names if len(class_names) == 2 else ["0", "1"]
                else:
                    labels = list(range(max(1, len(class_names))))
                    label_names = class_names if class_names else [str(v) for v in labels]
                cm = confusion_matrix(
                    yt.astype(np.int64),
                    yp.astype(np.int64),
                    labels=labels,
                ).astype(np.int64)
                split_out[str(src)] = {
                    "n_rows": int(np.sum(m)),
                    "labels": [str(x) for x in label_names],
                    "matrix": cm.tolist(),
                    "counts": confusion_counts(cm),
                }
        out[split_name] = split_out
    return out


def per_class_metrics_from_confusion(
    *,
    cm: np.ndarray,
    label_names: List[str],
) -> Dict[str, Any]:
    m = np.asarray(cm, dtype=np.int64)
    total = int(np.sum(m))
    out: Dict[str, Any] = {}
    for i, name in enumerate(label_names):
        tp = int(m[i, i]) if i < m.shape[0] and i < m.shape[1] else 0
        fn = int(np.sum(m[i, :]) - tp) if i < m.shape[0] else 0
        fp = int(np.sum(m[:, i]) - tp) if i < m.shape[1] else 0
        tn = int(total - tp - fn - fp)
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float((2.0 * precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0
        accuracy = float((tp + tn) / total) if total > 0 else 0.0
        out[str(name)] = {
            "support": int(tp + fn),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "accuracy": float(accuracy),
            "success_rate": float(recall),
        }
    return out


def simple_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, *, task: str) -> Dict[str, Any]:
    """Accuracy/F1/precision/recall only (used by embedding-head metrics)."""
    avg = "binary" if task == "binary" else "macro"
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average=avg, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, average=avg, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=avg, zero_division=0)),
    }


def source_metrics(
    *,
    y_true_all: np.ndarray,
    y_pred_all: np.ndarray,
    source_all: pd.Series,
    idx: np.ndarray,
    task: str,
    labels: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Per-source metrics with confusion matrix (embedding experiment format)."""
    out: Dict[str, Any] = {}
    if len(idx) == 0:
        return out
    src = source_all.iloc[idx].astype(str).fillna("unknown")
    for s in sorted(src.unique().tolist()):
        m = src.to_numpy() == s
        if not np.any(m):
            continue
        yt = np.asarray(y_true_all[idx][m], dtype=np.int64)
        yp = np.asarray(y_pred_all[idx][m], dtype=np.int64)
        mm = simple_classification_metrics(yt, yp, task=task)
        mm["n_rows"] = int(np.sum(m))
        mm["confusion_matrix"] = (
            confusion_matrix(yt, yp, labels=labels).tolist() if labels else confusion_matrix(yt, yp).tolist()
        )
        out[str(s)] = mm
    return out
