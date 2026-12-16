"""Single-horizon and multi-horizon transformer training."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .features import (
    _add_time_cyc_features,
    _parse_duration_seconds,
    _infer_sample_period_seconds,
    _log_progress,
    _prepare_mixed_task_frame,
    _select_auto_feature_columns,
    expected_plc_raw_feature_columns,
    expected_plc_window_feature_columns,
    resolve_timeseries_feature_columns,
)
from .models import (
    _MultiTaskTransformer,
    _MultiTaskWindowDataset,
    _TransformerRegressor,
    _WindowDataset,
    _require_torch,
)
from .results import (
    TIME_CYC_COLUMNS,
    TimeSeriesTransformerMultiHorizonResult,
    TimeSeriesTransformerResult,
)
from .windowing import (
    _append_segment_indices,
    _build_end_indices,
    _compute_metrics,
    _compute_per_feature_metrics,
    _split_by_time,
)

def fit_timeseries_transformer(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    timestamp_col: str,
    feature_cols: Optional[Sequence[str]] = None,
    group_col: str = "",
    horizon: str = "1h",
    lookback: int = 256,
    stride: int = 1,
    max_gap_seconds: float = 0.0,
    target_mode: str = "mean",
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    random_state: int = 42,
    batch_size: int = 128,
    epochs: int = 20,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    d_model: int = 128,
    nhead: int = 4,
    num_layers: int = 2,
    ff_dim: int = 256,
    dropout: float = 0.1,
    grad_clip: float = 1.0,
    dataloader_num_workers: int = 0,
    device: str = "auto",
    time_cyc_features: bool = True,
    resume_from: Optional[Path] = None,
    save_every_epochs: int = 1,
    keep_epoch_checkpoints: bool = True,
) -> TimeSeriesTransformerResult:
    torch, nn, DataLoader, Dataset = _require_torch()
    _log_progress(f"[train] starting single-horizon run out_dir={out_dir}")

    if timestamp_col not in df.columns:
        raise ValueError(f"timestamp_col not found: {timestamp_col}")
    if group_col and group_col not in df.columns:
        raise ValueError(f"group_col not found: {group_col}")

    df2 = df.copy()
    if pd.api.types.is_datetime64_any_dtype(df2[timestamp_col]):
        pass
    else:
        maybe_dt = pd.to_datetime(df2[timestamp_col], errors="coerce", utc=True)
        if maybe_dt.notna().mean() > 0.9:
            df2[timestamp_col] = maybe_dt
    if bool(time_cyc_features):
        df2 = _add_time_cyc_features(df2, timestamp_col=timestamp_col)

    sort_cols = [group_col, timestamp_col] if group_col else [timestamp_col]
    df2 = df2.sort_values(sort_cols).reset_index(drop=True)

    if feature_cols:
        cols = [c for c in feature_cols if c in df2.columns]
        missing = [c for c in feature_cols if c not in df2.columns]
        if missing:
            raise ValueError(f"feature_cols missing from dataframe: {', '.join(missing)}")
        excluded_auto_cols: List[str] = []
    else:
        cols, excluded_auto_cols = _select_auto_feature_columns(
            df2,
            timestamp_col=timestamp_col,
            group_col=group_col,
        )
    if not cols:
        raise ValueError("No numeric feature columns available")
    _log_progress(
        f"[train] rows={len(df2)} features={len(cols)} horizon={horizon} lookback={int(lookback)} "
        f"stride={int(stride)} time_cyc_features={bool(time_cyc_features)}"
    )
    if excluded_auto_cols:
        _log_progress(
            f"[train] auto-excluded features={','.join(sorted(excluded_auto_cols))}"
        )

    feat = df2[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    valid_row = np.all(np.isfinite(feat), axis=1)
    if valid_row.mean() < 1.0:
        df2 = df2.loc[valid_row].reset_index(drop=True)
        feat = feat[valid_row]

    sample_period_seconds = _infer_sample_period_seconds(df2[timestamp_col])
    horizon_seconds = _parse_duration_seconds(horizon)
    horizon_steps = max(1, int(round(horizon_seconds / max(1e-9, sample_period_seconds))))
    _log_progress(
        f"[train] sample_period_s={sample_period_seconds:.6f} horizon_s={int(horizon_seconds)} "
        f"horizon_steps={int(horizon_steps)}"
    )

    _log_progress("[train] generating training windows")
    end_idx, sample_times = _build_end_indices(
        df2,
        timestamp_col=timestamp_col,
        group_col=group_col,
        lookback=int(lookback),
        horizon_steps=int(horizon_steps),
        stride=int(stride),
        max_gap_seconds=float(max_gap_seconds),
    )

    tr_s, va_s, te_s = _split_by_time(sample_times, float(train_frac), float(val_frac))
    train_end = end_idx[tr_s]
    val_end = end_idx[va_s]
    test_end = end_idx[te_s]
    _log_progress(
        f"[train] window samples train={len(train_end)} val={len(val_end)} test={len(test_end)}"
    )

    train_rows = np.unique(np.concatenate([np.arange(e - lookback + 1, e + 1) for e in train_end]))
    mu = feat[train_rows].mean(axis=0)
    sigma = feat[train_rows].std(axis=0)
    sigma = np.where(sigma > 1e-6, sigma, 1.0)
    feat_n = ((feat - mu) / sigma).astype(np.float32, copy=False)

    class WindowDataset(Dataset):
        def __init__(self, features, ends, lookback_v, horizon_steps_v, target_mode_v):
            self.impl = _WindowDataset(features, ends, lookback_v, horizon_steps_v, target_mode_v)

        def __len__(self):
            return len(self.impl)

        def __getitem__(self, i):
            return self.impl[i]

    train_ds = WindowDataset(feat_n, train_end, lookback, horizon_steps, target_mode)
    val_ds = WindowDataset(feat_n, val_end, lookback, horizon_steps, target_mode)
    test_ds = WindowDataset(feat_n, test_end, lookback, horizon_steps, target_mode)

    pin_memory = bool(torch.cuda.is_available())
    train_dl = DataLoader(train_ds, batch_size=int(batch_size), shuffle=True, num_workers=int(dataloader_num_workers), pin_memory=pin_memory)
    val_dl = DataLoader(val_ds, batch_size=int(batch_size), shuffle=False, num_workers=int(dataloader_num_workers), pin_memory=pin_memory)
    test_dl = DataLoader(test_ds, batch_size=int(batch_size), shuffle=False, num_workers=int(dataloader_num_workers), pin_memory=pin_memory)

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    _log_progress(
        f"[train] device={dev} batch_size={int(batch_size)} dataloader_workers={int(dataloader_num_workers)}"
    )

    torch.manual_seed(int(random_state))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(random_state))

    model = _TransformerRegressor(
        nn,
        input_dim=feat_n.shape[1],
        d_model=int(d_model),
        nhead=int(nhead),
        num_layers=int(num_layers),
        dropout=float(dropout),
        ff_dim=int(ff_dim),
        max_lookback=int(lookback),
    ).model.to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay))
    loss_fn = nn.MSELoss()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_latest_path = out_dir / "timeseries_transformer_checkpoint_latest.pt"
    checkpoint_best_path = out_dir / "timeseries_transformer_checkpoint_best.pt"
    history_path = out_dir / "timeseries_transformer_learning_history.json"

    best = {"val_rmse": float("inf"), "state": None, "epoch": -1}
    history: List[Dict[str, Any]] = []
    start_epoch = 1

    resume_path = Path(resume_from) if resume_from else checkpoint_latest_path
    if resume_path.exists():
        _log_progress(f"[train] resuming from checkpoint {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt and "optimizer_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
            opt.load_state_dict(ckpt["optimizer_state_dict"])
            history = list(ckpt.get("history", []))
            best_ck = ckpt.get("best", {})
            if isinstance(best_ck, dict):
                best["val_rmse"] = float(best_ck.get("val_rmse", best["val_rmse"]))
                best["epoch"] = int(best_ck.get("epoch", best["epoch"]))
                if "state" in best_ck and best_ck["state"] is not None:
                    best["state"] = best_ck["state"]
            start_epoch = int(ckpt.get("epoch", 0)) + 1
    elif history_path.exists():
        try:
            hist_obj = json.loads(history_path.read_text(encoding="utf-8"))
            if isinstance(hist_obj, list):
                history = hist_obj
        except Exception:
            pass
    _log_progress(f"[train] epoch_start={int(start_epoch)} epoch_end={int(epochs)}")

    def _eval(dloader):
        model.eval()
        ys = []
        yp = []
        with torch.no_grad():
            for xb, yb in dloader:
                xb = xb.to(dev)
                yb = yb.to(dev)
                pred = model(xb)
                ys.append(yb.detach().cpu().numpy())
                yp.append(pred.detach().cpu().numpy())
        if not ys:
            raise ValueError("Evaluation split is empty. Lower lookback/horizon or add more rows.")
        y_true = np.concatenate(ys, axis=0)
        y_pred = np.concatenate(yp, axis=0)
        return _compute_metrics(y_true, y_pred)

    for ep in range(int(start_epoch), int(epochs) + 1):
        model.train()
        losses = []
        for xb, yb in train_dl:
            xb = xb.to(dev)
            yb = yb.to(dev)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            if float(grad_clip) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            opt.step()
            losses.append(float(loss.detach().cpu().item()))

        train_loss = float(np.mean(losses)) if losses else float("nan")
        val_metrics = _eval(val_dl)
        row = {"epoch": ep, "train_loss": train_loss, **{f"val_{k}": float(v) for k, v in val_metrics.items()}}
        history.append(row)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        _log_progress(
            f"[train] epoch={int(ep)}/{int(epochs)} train_loss={train_loss:.6f} "
            f"val_rmse={float(val_metrics['rmse']):.6f} val_r2={float(val_metrics['r2']):.6f}"
        )

        if val_metrics["rmse"] < best["val_rmse"]:
            best = {
                "val_rmse": float(val_metrics["rmse"]),
                "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "epoch": int(ep),
            }
            torch.save(
                {
                    "epoch": int(ep),
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": opt.state_dict(),
                    "history": history,
                    "best": best,
                    "model_config": {
                        "input_dim": int(feat_n.shape[1]),
                        "lookback": int(lookback),
                        "horizon": str(horizon),
                        "horizon_steps": int(horizon_steps),
                        "target_mode": str(target_mode),
                        "time_cyc_features": bool(time_cyc_features),
                        "d_model": int(d_model),
                        "nhead": int(nhead),
                        "num_layers": int(num_layers),
                        "ff_dim": int(ff_dim),
                        "dropout": float(dropout),
                    },
                    "normalization": {
                        "feature_cols": list(cols),
                        "mean": mu.astype(np.float32),
                        "std": sigma.astype(np.float32),
                    },
                },
                checkpoint_best_path,
            )

        if int(save_every_epochs) > 0 and (ep % int(save_every_epochs) == 0):
            ckpt_payload = {
                "epoch": int(ep),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "history": history,
                "best": best,
                "model_config": {
                    "input_dim": int(feat_n.shape[1]),
                    "lookback": int(lookback),
                    "horizon": str(horizon),
                    "horizon_steps": int(horizon_steps),
                    "target_mode": str(target_mode),
                    "time_cyc_features": bool(time_cyc_features),
                    "d_model": int(d_model),
                    "nhead": int(nhead),
                    "num_layers": int(num_layers),
                    "ff_dim": int(ff_dim),
                    "dropout": float(dropout),
                },
                "normalization": {
                    "feature_cols": list(cols),
                    "mean": mu.astype(np.float32),
                    "std": sigma.astype(np.float32),
                },
            }
            torch.save(ckpt_payload, checkpoint_latest_path)
            if keep_epoch_checkpoints:
                torch.save(ckpt_payload, out_dir / f"timeseries_transformer_checkpoint_epoch_{int(ep):04d}.pt")

    if best["state"] is not None:
        model.load_state_dict(best["state"])

    val_metrics = _eval(val_dl)
    test_metrics = _eval(test_dl)

    model_path = out_dir / "timeseries_transformer.pt"
    metrics_path = out_dir / "timeseries_transformer_metrics.json"
    config_path = out_dir / "timeseries_transformer_config.json"

    payload = {
        "model_state_dict": model.state_dict(),
        "normalization": {
            "feature_cols": list(cols),
            "mean": mu.astype(np.float32),
            "std": sigma.astype(np.float32),
        },
        "model_config": {
            "input_dim": int(feat_n.shape[1]),
            "lookback": int(lookback),
            "horizon": str(horizon),
            "horizon_steps": int(horizon_steps),
            "target_mode": str(target_mode),
            "time_cyc_features": bool(time_cyc_features),
            "d_model": int(d_model),
            "nhead": int(nhead),
            "num_layers": int(num_layers),
            "ff_dim": int(ff_dim),
            "dropout": float(dropout),
        },
    }
    torch.save(payload, model_path)

    metrics = {
        "train": {
            "num_samples": int(len(train_ds)),
            "best_epoch": int(best["epoch"]),
            "history": history,
        },
        "val": {k: float(v) for k, v in val_metrics.items()},
        "test": {k: float(v) for k, v in test_metrics.items()},
            "data": {
            "rows": int(len(df2)),
            "num_features": int(len(cols)),
            "timestamp_col": str(timestamp_col),
            "group_col": str(group_col),
            "sample_period_seconds": float(sample_period_seconds),
            "horizon_seconds": int(horizon_seconds),
            "horizon_steps": int(horizon_steps),
            "lookback": int(lookback),
            "stride": int(stride),
                "target_mode": str(target_mode),
                "time_cyc_features": bool(time_cyc_features),
            },
        }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    config = {
        "feature_cols": list(cols),
        "timestamp_col": str(timestamp_col),
        "group_col": str(group_col),
        "lookback": int(lookback),
        "horizon": str(horizon),
        "horizon_steps": int(horizon_steps),
        "target_mode": str(target_mode),
        "time_cyc_features": bool(time_cyc_features),
        "sample_period_seconds": float(sample_period_seconds),
        "normalization": {
            "mean": [float(x) for x in mu.tolist()],
            "std": [float(x) for x in sigma.tolist()],
        },
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    return TimeSeriesTransformerResult(
        model_path=model_path,
        metrics_path=metrics_path,
        config_path=config_path,
    )

def fit_timeseries_transformer_multihorizon(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    timestamp_col: str,
    feature_cols: Optional[Sequence[str]] = None,
    exclude_cols: Optional[Sequence[str]] = None,
    reg_target_cols: Optional[Sequence[str]] = None,
    binary_target_cols: Optional[Sequence[str]] = None,
    state_target_col: str = "",
    feature_preset: str = "auto",
    site: str = "",
    group_col: str = "",
    horizons: Sequence[str] = ("1m", "1h", "6h", "24h"),
    horizon_weights: Optional[Sequence[float]] = None,
    lookback: int = 256,
    stride: int = 1,
    max_gap_seconds: float = 0.0,
    target_mode: str = "last",
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    random_state: int = 42,
    batch_size: int = 128,
    epochs: int = 10,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    d_model: int = 128,
    nhead: int = 4,
    num_layers: int = 2,
    ff_dim: int = 256,
    dropout: float = 0.1,
    grad_clip: float = 1.0,
    dataloader_num_workers: int = 0,
    device: str = "auto",
    time_cyc_features: bool = True,
    resume_from: Optional[Path] = None,
    save_every_epochs: int = 1,
    keep_epoch_checkpoints: bool = True,
    regression_task_weight: float = 1.0,
    binary_task_weight: float = 1.0,
    state_task_weight: float = 1.0,
) -> TimeSeriesTransformerMultiHorizonResult:
    torch, nn, DataLoader, Dataset = _require_torch()
    _log_progress(f"[train] starting multihorizon run out_dir={out_dir}")

    if timestamp_col not in df.columns:
        raise ValueError(f"timestamp_col not found: {timestamp_col}")
    if group_col and group_col not in df.columns:
        raise ValueError(f"group_col not found: {group_col}")
    hz_list = [str(h).strip() for h in horizons if str(h).strip()]
    if not hz_list:
        raise ValueError("horizons cannot be empty")

    df2 = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df2[timestamp_col]):
        maybe_dt = pd.to_datetime(df2[timestamp_col], errors="coerce", utc=True)
        if maybe_dt.notna().mean() > 0.9:
            df2[timestamp_col] = maybe_dt
    if bool(time_cyc_features):
        df2 = _add_time_cyc_features(df2, timestamp_col=timestamp_col)

    sort_cols = [group_col, timestamp_col] if group_col else [timestamp_col]
    df2 = df2.sort_values(sort_cols).reset_index(drop=True)

    cols, excluded_auto_cols = resolve_timeseries_feature_columns(
        df2,
        timestamp_col=timestamp_col,
        group_col=group_col,
        feature_cols=feature_cols,
        feature_preset=feature_preset,
        site=site,
    )
    excluded_manual_cols: List[str] = []
    if exclude_cols:
        exclude_set = {str(c).strip() for c in exclude_cols if str(c).strip()}
        if exclude_set:
            excluded_manual_cols = [c for c in cols if c in exclude_set]
            cols = [c for c in cols if c not in exclude_set]
    if not cols:
        raise ValueError("No numeric feature columns available")
    if excluded_auto_cols:
        _log_progress(
            f"[train] auto-excluded features={','.join(sorted(excluded_auto_cols))}"
        )
    preset = str(feature_preset).strip().lower()
    if preset in {"raw", "window"}:
        _log_progress(
            f"[train] feature_preset={preset} site={str(site).strip().lower()} matched_cols={len(cols)}"
        )
        expected_cols = (
            expected_plc_raw_feature_columns(site=str(site).strip().lower())
            if preset == "raw"
            else expected_plc_window_feature_columns(site=str(site).strip().lower())
        )
        missing_preset_cols = [c for c in expected_cols if c not in cols]
        if missing_preset_cols:
            _log_progress(
                f"[train] feature_preset_missing_cols={','.join(missing_preset_cols[:32])}"
            )
    if excluded_manual_cols:
        _log_progress(
            f"[train] manually_excluded_cols={','.join(sorted(excluded_manual_cols))}"
        )
    reg_target_override = [str(c).strip() for c in (reg_target_cols or []) if str(c).strip()]
    bin_target_override = [str(c).strip() for c in (binary_target_cols or []) if str(c).strip()]
    state_target_override = str(state_target_col).strip()
    if reg_target_override or bin_target_override or state_target_override:
        missing_override = [
            c for c in (reg_target_override + bin_target_override + ([state_target_override] if state_target_override else []))
            if c not in df2.columns
        ]
        if missing_override:
            raise ValueError(f"Requested target columns missing from dataframe: {', '.join(missing_override)}")
        time_cols = [c for c in cols if c in TIME_CYC_COLUMNS]
        word_cols = [c for c in ("alarmword", "warnword0", "warnword1") if c in cols]
        state_classes: List[int] = []
        if state_target_override:
            s = pd.to_numeric(df2[state_target_override], errors="coerce").dropna().astype(int)
            state_classes = sorted(s.unique().tolist())
        non_input_reserved = set(reg_target_override) | set(bin_target_override) | set(time_cols) | set(word_cols)
        if state_target_override:
            non_input_reserved.add(state_target_override)
        input_only_cols = [c for c in cols if c not in non_input_reserved]
        override_spec = {
            "reg_target_cols": reg_target_override,
            "binary_target_cols": bin_target_override,
            "time_feature_cols": time_cols,
            "input_only_feature_cols": input_only_cols,
            "state_target_col": state_target_override,
            "state_classes": state_classes,
            "word_cols": word_cols,
            "word_num_bits": 16,
            "mixed_targets": True,
        }
        df2, mixed_spec = _prepare_mixed_task_frame(df2, selected_cols=cols, spec=override_spec)
    else:
        df2, mixed_spec = _prepare_mixed_task_frame(df2, selected_cols=cols)
    input_cols = [str(c) for c in mixed_spec.get("input_feature_cols", [])]
    reg_cols = [str(c) for c in mixed_spec.get("reg_target_cols", [])]
    bin_cols = [str(c) for c in mixed_spec.get("binary_target_cols", [])]
    state_col = str(mixed_spec.get("state_target_col", "")).strip()
    state_classes = [int(x) for x in mixed_spec.get("state_classes", [])]
    _log_progress(
        f"[train] rows={len(df2)} inputs={len(input_cols)} reg_targets={len(reg_cols)} "
        f"binary_targets={len(bin_cols)} state_classes={len(state_classes)} "
        f"horizons={','.join(hz_list)} lookback={int(lookback)} stride={int(stride)} "
        f"time_cyc_features={bool(time_cyc_features)}"
    )

    x_input = df2[input_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    y_reg = (
        df2[reg_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        if reg_cols
        else np.zeros((len(df2), 0), dtype=np.float32)
    )
    y_bin = (
        df2[bin_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        if bin_cols
        else np.zeros((len(df2), 0), dtype=np.float32)
    )
    if state_col:
        state_to_idx = {int(v): i for i, v in enumerate(state_classes)}
        s_raw = pd.to_numeric(df2[state_col], errors="coerce")
        y_state = np.full((len(df2),), -100, dtype=np.int64)
        valid_state = s_raw.notna().to_numpy()
        if np.any(valid_state):
            vals = s_raw[valid_state].astype(int).to_numpy()
            mapped = np.asarray([state_to_idx.get(int(v), -100) for v in vals], dtype=np.int64)
            y_state[np.where(valid_state)[0]] = mapped
    else:
        y_state = np.zeros((0,), dtype=np.int64)

    valid_mask = np.all(np.isfinite(x_input), axis=1)
    if y_reg.shape[1] > 0:
        valid_mask &= np.all(np.isfinite(y_reg), axis=1)
    if y_bin.shape[1] > 0:
        valid_mask &= np.all(np.isfinite(y_bin), axis=1)
    if valid_mask.mean() < 1.0:
        df2 = df2.loc[valid_mask].reset_index(drop=True)
        x_input = x_input[valid_mask]
        y_reg = y_reg[valid_mask]
        y_bin = y_bin[valid_mask]
        if y_state.size > 0:
            y_state = y_state[valid_mask]

    sample_period_seconds = _infer_sample_period_seconds(df2[timestamp_col])
    horizon_seconds = [_parse_duration_seconds(h) for h in hz_list]
    horizon_steps = [max(1, int(round(hs / max(1e-9, sample_period_seconds)))) for hs in horizon_seconds]
    max_horizon_steps = int(max(horizon_steps))
    _log_progress(
        f"[train] sample_period_s={sample_period_seconds:.6f} horizon_steps="
        f"{','.join(str(int(x)) for x in horizon_steps)}"
    )

    if horizon_weights is None:
        hz_w = np.ones((len(hz_list),), dtype=np.float32)
    else:
        hz_w = np.asarray(list(horizon_weights), dtype=np.float32)
        if hz_w.shape[0] != len(hz_list):
            raise ValueError(f"horizon_weights length ({hz_w.shape[0]}) must match horizons length ({len(hz_list)})")
    hz_w = np.where(np.isfinite(hz_w) & (hz_w > 0), hz_w, 1.0).astype(np.float32)
    reg_task_w = float(regression_task_weight) if np.isfinite(regression_task_weight) and float(regression_task_weight) > 0 else 1.0
    bin_task_w = float(binary_task_weight) if np.isfinite(binary_task_weight) and float(binary_task_weight) > 0 else 1.0
    state_task_w = float(state_task_weight) if np.isfinite(state_task_weight) and float(state_task_weight) > 0 else 1.0
    _log_progress(
        f"[train] horizon_weights={','.join(f'{float(x):.3f}' for x in hz_w.tolist())}"
    )
    _log_progress(
        f"[train] task_weights=regression:{reg_task_w:.3f},binary:{bin_task_w:.3f},state:{state_task_w:.3f}"
    )

    _log_progress("[train] generating training windows")
    end_idx, sample_times = _build_end_indices(
        df2,
        timestamp_col=timestamp_col,
        group_col=group_col,
        lookback=int(lookback),
        horizon_steps=max_horizon_steps,
        stride=int(stride),
        max_gap_seconds=float(max_gap_seconds),
    )
    tr_s, va_s, te_s = _split_by_time(sample_times, float(train_frac), float(val_frac))
    train_end = end_idx[tr_s]
    val_end = end_idx[va_s]
    test_end = end_idx[te_s]
    _log_progress(
        f"[train] window samples train={len(train_end)} val={len(val_end)} test={len(test_end)}"
    )

    train_rows = np.unique(np.concatenate([np.arange(e - lookback + 1, e + 1) for e in train_end]))
    x_mu = x_input[train_rows].mean(axis=0)
    x_sigma = x_input[train_rows].std(axis=0)
    x_sigma = np.where(x_sigma > 1e-6, x_sigma, 1.0)
    x_input_n = ((x_input - x_mu) / x_sigma).astype(np.float32, copy=False)
    if y_reg.shape[1] > 0:
        y_reg_mu = y_reg[train_rows].mean(axis=0)
        y_reg_sigma = y_reg[train_rows].std(axis=0)
        y_reg_sigma = np.where(y_reg_sigma > 1e-6, y_reg_sigma, 1.0)
        y_reg_n = ((y_reg - y_reg_mu) / y_reg_sigma).astype(np.float32, copy=False)
    else:
        y_reg_mu = np.zeros((0,), dtype=np.float32)
        y_reg_sigma = np.ones((0,), dtype=np.float32)
        y_reg_n = y_reg.astype(np.float32, copy=False)

    class WindowDataset(Dataset):
        def __init__(self, x_in, y_reg_in, y_bin_in, y_state_in, ends, lookback_v, horizon_steps_v, target_mode_v):
            self.impl = _MultiTaskWindowDataset(
                x_in,
                y_reg_in,
                y_bin_in,
                y_state_in,
                ends,
                lookback_v,
                horizon_steps_v,
                target_mode_v,
            )

        def __len__(self):
            return len(self.impl)

        def __getitem__(self, i):
            return self.impl[i]

    train_ds = WindowDataset(x_input_n, y_reg_n, y_bin, y_state, train_end, lookback, horizon_steps, target_mode)
    val_ds = WindowDataset(x_input_n, y_reg_n, y_bin, y_state, val_end, lookback, horizon_steps, target_mode)
    test_ds = WindowDataset(x_input_n, y_reg_n, y_bin, y_state, test_end, lookback, horizon_steps, target_mode)

    pin_memory = bool(torch.cuda.is_available())
    train_dl = DataLoader(train_ds, batch_size=int(batch_size), shuffle=True, num_workers=int(dataloader_num_workers), pin_memory=pin_memory)
    val_dl = DataLoader(val_ds, batch_size=int(batch_size), shuffle=False, num_workers=int(dataloader_num_workers), pin_memory=pin_memory)
    test_dl = DataLoader(test_ds, batch_size=int(batch_size), shuffle=False, num_workers=int(dataloader_num_workers), pin_memory=pin_memory)

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    _log_progress(
        f"[train] device={dev} batch_size={int(batch_size)} dataloader_workers={int(dataloader_num_workers)}"
    )

    torch.manual_seed(int(random_state))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(random_state))

    model = _MultiTaskTransformer(
        nn,
        input_dim=x_input_n.shape[1],
        d_model=int(d_model),
        nhead=int(nhead),
        num_layers=int(num_layers),
        dropout=float(dropout),
        ff_dim=int(ff_dim),
        max_lookback=int(lookback),
        num_horizons=len(hz_list),
        reg_dim=int(y_reg_n.shape[1]),
        bin_dim=int(y_bin.shape[1]),
        state_classes=int(len(state_classes)),
    ).model.to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay))
    reg_loss_fn = nn.MSELoss(reduction="mean")
    bin_loss_fn = nn.BCEWithLogitsLoss(reduction="mean")
    state_loss_fn = nn.CrossEntropyLoss(ignore_index=-100, reduction="mean")
    hz_w_t = torch.tensor(hz_w, dtype=torch.float32, device=dev)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_latest_path = out_dir / "timeseries_transformer_multihorizon_checkpoint_latest.pt"
    checkpoint_best_path = out_dir / "timeseries_transformer_multihorizon_checkpoint_best.pt"
    history_path = out_dir / "timeseries_transformer_multihorizon_learning_history.json"

    best = {"val_weighted_loss": float("inf"), "state": None, "epoch": -1}
    history: List[Dict[str, Any]] = []
    start_epoch = 1
    resume_path = Path(resume_from) if resume_from else checkpoint_latest_path
    if resume_path.exists():
        _log_progress(f"[train] resuming from checkpoint {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt and "optimizer_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
            opt.load_state_dict(ckpt["optimizer_state_dict"])
            history = list(ckpt.get("history", []))
            best_ck = ckpt.get("best", {})
            if isinstance(best_ck, dict):
                best["val_weighted_loss"] = float(best_ck.get("val_weighted_loss", best["val_weighted_loss"]))
                best["epoch"] = int(best_ck.get("epoch", best["epoch"]))
                if "state" in best_ck and best_ck["state"] is not None:
                    best["state"] = best_ck["state"]
            start_epoch = int(ckpt.get("epoch", 0)) + 1
    elif history_path.exists():
        try:
            hist_obj = json.loads(history_path.read_text(encoding="utf-8"))
            if isinstance(hist_obj, list):
                history = hist_obj
        except Exception:
            pass
    _log_progress(f"[train] epoch_start={int(start_epoch)} epoch_end={int(epochs)}")

    def _eval(dloader):
        model.eval()
        reg_true_list = []
        reg_pred_list = []
        bin_true_list = []
        bin_prob_list = []
        state_true_list = []
        state_pred_list = []
        with torch.no_grad():
            for xb, y_reg_b, y_bin_b, y_state_b in dloader:
                xb = xb.to(dev)
                reg_out, bin_out, state_out = model(xb)
                if reg_out is not None:
                    reg_true_list.append(y_reg_b.numpy())
                    reg_pred_list.append(reg_out.detach().cpu().numpy())
                if bin_out is not None:
                    bin_true_list.append(y_bin_b.numpy())
                    bin_prob_list.append(torch.sigmoid(bin_out).detach().cpu().numpy())
                if state_out is not None:
                    state_true_list.append(y_state_b.numpy())
                    state_pred_list.append(torch.argmax(state_out, dim=-1).detach().cpu().numpy())
        if not reg_true_list and not bin_true_list and not state_true_list:
            raise ValueError("Evaluation split is empty. Lower lookback/horizon or add more rows.")

        per_h_metrics = {}
        weighted_loss = 0.0
        for i, hz in enumerate(hz_list):
            hz_metrics: Dict[str, Any] = {}
            hz_loss = 0.0
            if reg_true_list:
                y_true_n = np.concatenate(reg_true_list, axis=0)
                y_pred_n = np.concatenate(reg_pred_list, axis=0)
                y_true = (y_true_n * y_reg_sigma[None, None, :]) + y_reg_mu[None, None, :]
                y_pred = (y_pred_n * y_reg_sigma[None, None, :]) + y_reg_mu[None, None, :]
                hz_metrics["regression"] = _compute_metrics(
                    y_true[:, i, :].astype(np.float32),
                    y_pred[:, i, :].astype(np.float32),
                )
                hz_metrics["regression_per_target"] = _compute_per_feature_metrics(
                    y_true[:, i, :].astype(np.float32),
                    y_pred[:, i, :].astype(np.float32),
                    reg_cols,
                )
                err_n = y_pred_n[:, i, :] - y_true_n[:, i, :]
                hz_loss += reg_task_w * float(np.mean(np.square(err_n)))
            if bin_true_list:
                yb_true = np.concatenate(bin_true_list, axis=0)[:, i, :]
                yb_prob = np.concatenate(bin_prob_list, axis=0)[:, i, :]
                yb_pred = (yb_prob >= 0.5).astype(np.float32)
                hz_metrics["binary_accuracy"] = float(np.mean(yb_pred == yb_true))
                hz_loss += bin_task_w * float(np.mean(-(yb_true * np.log(np.clip(yb_prob, 1e-6, 1.0)) + (1.0 - yb_true) * np.log(np.clip(1.0 - yb_prob, 1e-6, 1.0)))))
            if state_true_list:
                ys_true = np.concatenate(state_true_list, axis=0)[:, i]
                ys_pred = np.concatenate(state_pred_list, axis=0)[:, i]
                mask = ys_true >= 0
                if np.any(mask):
                    hz_metrics["state_accuracy"] = float(np.mean(ys_true[mask] == ys_pred[mask]))
                    state_err = (ys_pred[mask] != ys_true[mask]).astype(np.float32)
                    hz_loss += state_task_w * float(np.mean(state_err))
            per_h_metrics[str(hz)] = hz_metrics
            weighted_loss += float(hz_w[i]) * float(hz_loss)
        return {
            "per_horizon": per_h_metrics,
            "weighted_loss": float(weighted_loss),
        }

    for ep in range(int(start_epoch), int(epochs) + 1):
        model.train()
        losses = []
        for xb, y_reg_b, y_bin_b, y_state_b in train_dl:
            xb = xb.to(dev)
            y_reg_b = y_reg_b.to(dev)
            y_bin_b = y_bin_b.to(dev)
            y_state_b = y_state_b.to(dev)
            opt.zero_grad(set_to_none=True)
            reg_out, bin_out, state_out = model(xb)
            per_h_losses = []
            for i in range(len(hz_list)):
                hz_loss = torch.tensor(0.0, device=dev)
                if reg_out is not None:
                    hz_loss = hz_loss + (reg_task_w * reg_loss_fn(reg_out[:, i, :], y_reg_b[:, i, :]))
                if bin_out is not None:
                    hz_loss = hz_loss + (bin_task_w * bin_loss_fn(bin_out[:, i, :], y_bin_b[:, i, :]))
                if state_out is not None:
                    hz_loss = hz_loss + (state_task_w * state_loss_fn(state_out[:, i, :], y_state_b[:, i]))
                per_h_losses.append(hz_loss)
            loss = torch.sum(hz_w_t * torch.stack(per_h_losses))
            loss.backward()
            if float(grad_clip) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            opt.step()
            losses.append(float(loss.detach().cpu().item()))

        train_loss = float(np.mean(losses)) if losses else float("nan")
        val_eval = _eval(val_dl)
        row: Dict[str, Any] = {
            "epoch": int(ep),
            "train_weighted_loss": float(train_loss),
            "val_weighted_loss": float(val_eval["weighted_loss"]),
        }
        for hz in hz_list:
            hz_m = val_eval["per_horizon"][hz]
            if "regression" in hz_m:
                row[f"val_rmse_{hz}"] = float(hz_m["regression"]["rmse"])
                row[f"val_r2_{hz}"] = float(hz_m["regression"]["r2"])
                for target_name, target_metrics in hz_m.get("regression_per_target", {}).items():
                    safe_name = str(target_name).replace(":", "_").replace("/", "_")
                    row[f"val_r2_{hz}_{safe_name}"] = float(target_metrics["r2"])
            if "binary_accuracy" in hz_m:
                row[f"val_bin_acc_{hz}"] = float(hz_m["binary_accuracy"])
            if "state_accuracy" in hz_m:
                row[f"val_state_acc_{hz}"] = float(hz_m["state_accuracy"])
        history.append(row)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        hz_summary = " ".join(
            (
                f"{hz}:rmse={float(val_eval['per_horizon'][hz]['regression']['rmse']):.4f},"
                f"r2={float(val_eval['per_horizon'][hz]['regression']['r2']):.4f}"
                if "regression" in val_eval["per_horizon"][hz]
                else f"{hz}:bin_acc={float(val_eval['per_horizon'][hz].get('binary_accuracy', 0.0)):.4f}"
            )
            for hz in hz_list
        )
        _log_progress(
            f"[train] epoch={int(ep)}/{int(epochs)} train_weighted_loss={train_loss:.6f} "
            f"val_weighted_loss={float(val_eval['weighted_loss']):.6f} {hz_summary}"
        )

        if float(val_eval["weighted_loss"]) < best["val_weighted_loss"]:
            best = {
                "val_weighted_loss": float(val_eval["weighted_loss"]),
                "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "epoch": int(ep),
            }
            torch.save(
                {
                    "epoch": int(ep),
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": opt.state_dict(),
                    "history": history,
                    "best": best,
                    "model_config": {
                        "input_dim": int(x_input_n.shape[1]),
                        "input_feature_cols": list(input_cols),
                        "mixed_target_spec": mixed_spec,
                        "lookback": int(lookback),
                        "horizons": hz_list,
                        "horizon_seconds": [int(x) for x in horizon_seconds],
                        "horizon_steps": [int(x) for x in horizon_steps],
                        "horizon_weights": [float(x) for x in hz_w.tolist()],
                        "task_weights": {
                            "regression": float(reg_task_w),
                            "binary": float(bin_task_w),
                            "state": float(state_task_w),
                        },
                        "target_mode": str(target_mode),
                        "time_cyc_features": bool(time_cyc_features),
                        "d_model": int(d_model),
                        "nhead": int(nhead),
                        "num_layers": int(num_layers),
                        "ff_dim": int(ff_dim),
                        "dropout": float(dropout),
                        "multihorizon": True,
                        "mixed_targets": True,
                    },
                    "normalization": {
                        "feature_cols": list(input_cols),
                        "mean": x_mu.astype(np.float32),
                        "std": x_sigma.astype(np.float32),
                        "reg_target_cols": list(reg_cols),
                        "reg_mean": y_reg_mu.astype(np.float32),
                        "reg_std": y_reg_sigma.astype(np.float32),
                    },
                },
                checkpoint_best_path,
            )

        if int(save_every_epochs) > 0 and (ep % int(save_every_epochs) == 0):
            ckpt_payload = {
                "epoch": int(ep),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "history": history,
                "best": best,
                "model_config": {
                    "input_dim": int(x_input_n.shape[1]),
                    "input_feature_cols": list(input_cols),
                    "mixed_target_spec": mixed_spec,
                    "lookback": int(lookback),
                    "horizons": hz_list,
                    "horizon_seconds": [int(x) for x in horizon_seconds],
                    "horizon_steps": [int(x) for x in horizon_steps],
                    "horizon_weights": [float(x) for x in hz_w.tolist()],
                    "task_weights": {
                        "regression": float(reg_task_w),
                        "binary": float(bin_task_w),
                        "state": float(state_task_w),
                    },
                    "target_mode": str(target_mode),
                    "time_cyc_features": bool(time_cyc_features),
                    "d_model": int(d_model),
                    "nhead": int(nhead),
                    "num_layers": int(num_layers),
                    "ff_dim": int(ff_dim),
                    "dropout": float(dropout),
                    "multihorizon": True,
                    "mixed_targets": True,
                },
                "normalization": {
                    "feature_cols": list(input_cols),
                    "mean": x_mu.astype(np.float32),
                    "std": x_sigma.astype(np.float32),
                    "reg_target_cols": list(reg_cols),
                    "reg_mean": y_reg_mu.astype(np.float32),
                    "reg_std": y_reg_sigma.astype(np.float32),
                },
            }
            torch.save(ckpt_payload, checkpoint_latest_path)
            if keep_epoch_checkpoints:
                torch.save(ckpt_payload, out_dir / f"timeseries_transformer_multihorizon_checkpoint_epoch_{int(ep):04d}.pt")

    if best["state"] is not None:
        model.load_state_dict(best["state"])

    val_eval = _eval(val_dl)
    test_eval = _eval(test_dl)

    model_path = out_dir / "timeseries_transformer_multihorizon.pt"
    metrics_path = out_dir / "timeseries_transformer_multihorizon_metrics.json"
    config_path = out_dir / "timeseries_transformer_multihorizon_config.json"

    payload = {
        "model_state_dict": model.state_dict(),
        "normalization": {
            "feature_cols": list(input_cols),
            "mean": x_mu.astype(np.float32),
            "std": x_sigma.astype(np.float32),
            "reg_target_cols": list(reg_cols),
            "reg_mean": y_reg_mu.astype(np.float32),
            "reg_std": y_reg_sigma.astype(np.float32),
        },
        "model_config": {
            "input_dim": int(x_input_n.shape[1]),
            "input_feature_cols": list(input_cols),
            "mixed_target_spec": mixed_spec,
            "lookback": int(lookback),
            "horizons": hz_list,
            "horizon_seconds": [int(x) for x in horizon_seconds],
            "horizon_steps": [int(x) for x in horizon_steps],
            "horizon_weights": [float(x) for x in hz_w.tolist()],
            "task_weights": {
                "regression": float(reg_task_w),
                "binary": float(bin_task_w),
                "state": float(state_task_w),
            },
            "target_mode": str(target_mode),
            "time_cyc_features": bool(time_cyc_features),
            "d_model": int(d_model),
            "nhead": int(nhead),
            "num_layers": int(num_layers),
            "ff_dim": int(ff_dim),
            "dropout": float(dropout),
            "multihorizon": True,
            "mixed_targets": True,
        },
    }
    torch.save(payload, model_path)

    metrics = {
        "train": {
            "num_samples": int(len(train_ds)),
            "best_epoch": int(best["epoch"]),
            "history": history,
        },
        "val": val_eval,
        "test": test_eval,
        "data": {
            "rows": int(len(df2)),
            "num_features": int(len(input_cols)),
            "num_regression_targets": int(len(reg_cols)),
            "num_binary_targets": int(len(bin_cols)),
            "num_state_classes": int(len(state_classes)),
            "timestamp_col": str(timestamp_col),
            "group_col": str(group_col),
            "sample_period_seconds": float(sample_period_seconds),
            "horizons": hz_list,
            "horizon_seconds": [int(x) for x in horizon_seconds],
            "horizon_steps": [int(x) for x in horizon_steps],
            "lookback": int(lookback),
            "stride": int(stride),
            "target_mode": str(target_mode),
            "time_cyc_features": bool(time_cyc_features),
        },
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    config = {
        "feature_cols": list(input_cols),
        "reg_target_cols": list(reg_cols),
        "binary_target_cols": list(bin_cols),
        "state_target_col": str(state_col),
        "state_classes": [int(x) for x in state_classes],
        "timestamp_col": str(timestamp_col),
        "group_col": str(group_col),
        "lookback": int(lookback),
        "horizons": hz_list,
        "horizon_seconds": [int(x) for x in horizon_seconds],
        "horizon_steps": [int(x) for x in horizon_steps],
        "horizon_weights": [float(x) for x in hz_w.tolist()],
        "task_weights": {
            "regression": float(reg_task_w),
            "binary": float(bin_task_w),
            "state": float(state_task_w),
        },
        "target_mode": str(target_mode),
        "time_cyc_features": bool(time_cyc_features),
        "sample_period_seconds": float(sample_period_seconds),
        "normalization": {
            "mean": [float(x) for x in x_mu.tolist()],
            "std": [float(x) for x in x_sigma.tolist()],
            "reg_mean": [float(x) for x in y_reg_mu.tolist()],
            "reg_std": [float(x) for x in y_reg_sigma.tolist()],
        },
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    return TimeSeriesTransformerMultiHorizonResult(
        model_path=model_path,
        metrics_path=metrics_path,
        config_path=config_path,
    )
