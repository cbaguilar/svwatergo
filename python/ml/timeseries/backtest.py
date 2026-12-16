"""Timeseries transformer bundle loading and backtesting."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .features import (
    _add_time_cyc_features,
    _infer_sample_period_seconds,
    _log_progress,
    _parse_duration_seconds,
    _prepare_mixed_task_frame,
)
from .models import (
    _MultiHorizonTransformerRegressor,
    _MultiHorizonWindowDataset,
    _MultiTaskTransformer,
    _MultiTaskWindowDataset,
    _TransformerRegressor,
    _WindowDataset,
    _require_torch,
)
from .results import (
    TimeSeriesTransformerBacktestResult,
    TimeSeriesTransformerMultiHorizonBacktestResult,
)
from .windowing import (
    _append_segment_indices,
    _build_end_indices,
    _compute_metrics,
    _compute_per_feature_metrics,
)

def load_timeseries_transformer_bundle(model_path: Path) -> Dict[str, Any]:
    torch, _, _, _ = _require_torch()
    obj = torch.load(Path(model_path), map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise ValueError(f"Invalid bundle format in {model_path}")
    if "model_state_dict" not in obj or "model_config" not in obj or "normalization" not in obj:
        raise ValueError(f"Bundle missing required keys in {model_path}")
    return obj

def backtest_timeseries_transformer_multihorizon(
    df: pd.DataFrame,
    model_path: Path,
    *,
    timestamp_col: str,
    group_col: str = "",
    horizons: Optional[Sequence[str]] = None,
    lookback: int = 0,
    stride: int = 1,
    max_gap_seconds: float = 0.0,
    target_mode: str = "",
    batch_size: int = 256,
    dataloader_num_workers: int = 0,
    device: str = "auto",
) -> TimeSeriesTransformerMultiHorizonBacktestResult:
    torch, nn, DataLoader, Dataset = _require_torch()
    _log_progress(f"[backtest] starting multihorizon model_path={model_path}")

    bundle = load_timeseries_transformer_bundle(Path(model_path))
    model_cfg = dict(bundle.get("model_config", {}))
    norm_cfg = dict(bundle.get("normalization", {}))
    if not bool(model_cfg.get("multihorizon", False)):
        raise ValueError("Provided model is not marked as multihorizon")
    mixed_targets = bool(model_cfg.get("mixed_targets", False))

    feature_cols = [str(c) for c in norm_cfg.get("feature_cols", [])]
    if not feature_cols:
        raise ValueError("Bundle normalization.feature_cols is empty")
    if timestamp_col not in df.columns:
        raise ValueError(f"timestamp_col not found: {timestamp_col}")
    if group_col and group_col not in df.columns:
        raise ValueError(f"group_col not found: {group_col}")

    cfg_horizons = [str(h) for h in model_cfg.get("horizons", [])]
    cfg_horizon_steps = [int(x) for x in model_cfg.get("horizon_steps", [])]
    if not cfg_horizons or not cfg_horizon_steps or len(cfg_horizons) != len(cfg_horizon_steps):
        raise ValueError("Invalid model_config horizons/horizon_steps in multihorizon bundle")

    run_hz_list = list(cfg_horizons)
    run_horizon_steps = [int(x) for x in cfg_horizon_steps]
    if horizons:
        use_h = {str(h).strip() for h in horizons if str(h).strip()}
        keep_idx = [i for i, h in enumerate(run_hz_list) if h in use_h]
        if not keep_idx:
            raise ValueError(f"Requested horizons not found in model: {sorted(use_h)}")
    else:
        keep_idx = list(range(len(run_hz_list)))

    hz_list = [run_hz_list[i] for i in keep_idx]
    horizon_steps = [run_horizon_steps[i] for i in keep_idx]
    use_lookback = int(lookback) if int(lookback) > 0 else int(model_cfg.get("lookback", 0))
    if use_lookback <= 0:
        raise ValueError("lookback must be > 0 (either argument or bundle model_config.lookback)")
    use_target_mode = str(target_mode).strip() if str(target_mode).strip() else str(model_cfg.get("target_mode", "mean"))
    _log_progress(
        f"[backtest] rows={len(df)} features={len(feature_cols)} horizons={','.join(hz_list)} "
        f"lookback={int(use_lookback)} stride={int(stride)}"
    )

    df2 = df.copy()
    if bool(model_cfg.get("time_cyc_features", False)):
        df2 = _add_time_cyc_features(df2, timestamp_col=timestamp_col)
    if not pd.api.types.is_datetime64_any_dtype(df2[timestamp_col]):
        maybe_dt = pd.to_datetime(df2[timestamp_col], errors="coerce", utc=True)
        if maybe_dt.notna().mean() > 0.9:
            df2[timestamp_col] = maybe_dt
    sort_cols = [group_col, timestamp_col] if group_col else [timestamp_col]
    df2 = df2.sort_values(sort_cols).reset_index(drop=True)

    reg_target_cols = [str(c) for c in norm_cfg.get("reg_target_cols", [])]
    mixed_spec = dict(model_cfg.get("mixed_target_spec", {}))
    if mixed_targets:
        base_needed_cols = sorted(
            {
                *[str(c) for c in mixed_spec.get("reg_target_cols", [])],
                *[str(c) for c in mixed_spec.get("binary_target_cols", [])],
                *[str(c) for c in mixed_spec.get("time_feature_cols", [])],
                *[str(c) for c in mixed_spec.get("word_cols", [])],
                str(mixed_spec.get("state_target_col", "")).strip(),
            }
            - {""}
        )
        missing_base_cols = [c for c in base_needed_cols if c not in df2.columns]
        if missing_base_cols:
            raise ValueError(
                "Input dataset missing base columns required to rebuild mixed features: "
                + ", ".join(missing_base_cols)
            )
        df2, mixed_spec = _prepare_mixed_task_frame(
            df2,
            selected_cols=feature_cols,
            spec=mixed_spec,
        )
        input_cols = [str(c) for c in mixed_spec.get("input_feature_cols", [])]
        reg_target_cols = [str(c) for c in mixed_spec.get("reg_target_cols", [])]
        bin_target_cols = [str(c) for c in mixed_spec.get("binary_target_cols", [])]
        state_target_col = str(mixed_spec.get("state_target_col", "")).strip()
        state_classes = [int(x) for x in mixed_spec.get("state_classes", [])]
        missing_cols = [c for c in input_cols if c not in df2.columns]
        if missing_cols:
            raise ValueError(f"Input dataset missing feature columns: {', '.join(missing_cols)}")

        x_input = df2[input_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        y_reg = (
            df2[reg_target_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
            if reg_target_cols
            else np.zeros((len(df2), 0), dtype=np.float32)
        )
        y_bin = (
            df2[bin_target_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
            if bin_target_cols
            else np.zeros((len(df2), 0), dtype=np.float32)
        )
        if state_target_col:
            state_to_idx = {int(v): i for i, v in enumerate(state_classes)}
            state_raw = pd.to_numeric(df2[state_target_col], errors="coerce")
            y_state = np.full((len(df2),), -100, dtype=np.int64)
            valid_state = state_raw.notna().to_numpy()
            if np.any(valid_state):
                state_vals = state_raw[valid_state].astype(int).to_numpy()
                y_state[np.where(valid_state)[0]] = np.asarray(
                    [state_to_idx.get(int(v), -100) for v in state_vals],
                    dtype=np.int64,
                )
        else:
            y_state = np.zeros((0,), dtype=np.int64)

        valid_row = np.all(np.isfinite(x_input), axis=1)
        if y_reg.shape[1] > 0:
            valid_row &= np.all(np.isfinite(y_reg), axis=1)
        if y_bin.shape[1] > 0:
            valid_row &= np.all(np.isfinite(y_bin), axis=1)
        if valid_row.mean() < 1.0:
            df2 = df2.loc[valid_row].reset_index(drop=True)
            x_input = x_input[valid_row]
            y_reg = y_reg[valid_row]
            y_bin = y_bin[valid_row]
            if y_state.size > 0:
                y_state = y_state[valid_row]

        mu = np.asarray(norm_cfg.get("mean", []), dtype=np.float32)
        sigma = np.asarray(norm_cfg.get("std", []), dtype=np.float32)
        if mu.shape[0] != x_input.shape[1] or sigma.shape[0] != x_input.shape[1]:
            raise ValueError("Bundle normalization shape does not match mixed input feature count")
        sigma = np.where(np.abs(sigma) > 1e-6, sigma, 1.0).astype(np.float32)
        x_input_n = ((x_input - mu) / sigma).astype(np.float32, copy=False)

        reg_mu = np.asarray(norm_cfg.get("reg_mean", []), dtype=np.float32)
        reg_sigma = np.asarray(norm_cfg.get("reg_std", []), dtype=np.float32)
        if reg_target_cols and (reg_mu.shape[0] != len(reg_target_cols) or reg_sigma.shape[0] != len(reg_target_cols)):
            raise ValueError("Bundle normalization reg_mean/reg_std shape does not match regression target count")
        reg_sigma = np.where(np.abs(reg_sigma) > 1e-6, reg_sigma, 1.0).astype(np.float32)
        if y_reg.shape[1] > 0:
            y_reg_n = ((y_reg - reg_mu) / reg_sigma).astype(np.float32, copy=False)
        else:
            y_reg_n = y_reg.astype(np.float32, copy=False)
    else:
        bin_target_cols = []
        state_target_col = ""
        state_classes = []
        missing_cols = [c for c in feature_cols if c not in df2.columns]
        if missing_cols:
            raise ValueError(f"Input dataset missing feature columns: {', '.join(missing_cols)}")
        feat = df2[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        valid_row = np.all(np.isfinite(feat), axis=1)
        if valid_row.mean() < 1.0:
            df2 = df2.loc[valid_row].reset_index(drop=True)
            feat = feat[valid_row]

        mu = np.asarray(norm_cfg.get("mean", []), dtype=np.float32)
        sigma = np.asarray(norm_cfg.get("std", []), dtype=np.float32)
        if mu.shape[0] != feat.shape[1] or sigma.shape[0] != feat.shape[1]:
            raise ValueError("Bundle normalization shape does not match input feature count")
        sigma = np.where(np.abs(sigma) > 1e-6, sigma, 1.0).astype(np.float32)
        feat_n = ((feat - mu) / sigma).astype(np.float32, copy=False)
    _log_progress("[backtest] generating rolling windows")

    max_horizon_steps = int(max(run_horizon_steps))
    end_idx, _ = _build_end_indices(
        df2,
        timestamp_col=timestamp_col,
        group_col=group_col,
        lookback=use_lookback,
        horizon_steps=max_horizon_steps,
        stride=int(stride),
        max_gap_seconds=float(max_gap_seconds),
    )

    class WindowDataset(Dataset):
        def __init__(self):
            if mixed_targets:
                self.impl = _MultiTaskWindowDataset(
                    x_input_n,
                    y_reg_n,
                    y_bin,
                    y_state,
                    end_idx,
                    use_lookback,
                    run_horizon_steps,
                    use_target_mode,
                )
            else:
                self.impl = _MultiHorizonWindowDataset(
                    feat_n,
                    end_idx,
                    use_lookback,
                    run_horizon_steps,
                    use_target_mode,
                )

        def __len__(self):
            return len(self.impl)

        def __getitem__(self, i):
            return self.impl[i]

    ds = WindowDataset()
    if len(ds) == 0:
        raise ValueError("No backtest samples generated for this configuration")
    _log_progress(f"[backtest] generated_samples={len(ds)}")

    pin_memory = bool(torch.cuda.is_available())
    dl = DataLoader(ds, batch_size=int(batch_size), shuffle=False, num_workers=int(dataloader_num_workers), pin_memory=pin_memory)
    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    _log_progress(
        f"[backtest] device={dev} batch_size={int(batch_size)} dataloader_workers={int(dataloader_num_workers)}"
    )

    if mixed_targets:
        model = _MultiTaskTransformer(
            nn,
            input_dim=int(model_cfg.get("input_dim", len(feature_cols))),
            d_model=int(model_cfg.get("d_model", 128)),
            nhead=int(model_cfg.get("nhead", 4)),
            num_layers=int(model_cfg.get("num_layers", 2)),
            ff_dim=int(model_cfg.get("ff_dim", 256)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            max_lookback=use_lookback,
            num_horizons=len(run_hz_list),
            reg_dim=len(reg_target_cols),
            bin_dim=len(bin_target_cols),
            state_classes=len(state_classes),
        ).model.to(dev)
    else:
        model = _MultiHorizonTransformerRegressor(
            nn,
            input_dim=int(model_cfg.get("input_dim", feat_n.shape[1])),
            d_model=int(model_cfg.get("d_model", 128)),
            nhead=int(model_cfg.get("nhead", 4)),
            num_layers=int(model_cfg.get("num_layers", 2)),
            ff_dim=int(model_cfg.get("ff_dim", 256)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            max_lookback=use_lookback,
            num_horizons=len(run_hz_list),
        ).model.to(dev)
    model.load_state_dict(bundle["model_state_dict"])
    model.eval()

    reg_true_batches = []
    reg_pred_batches = []
    bin_true_batches = []
    bin_prob_batches = []
    state_true_batches = []
    state_pred_batches = []
    embedding_batches = []
    _log_progress("[backtest] running model inference")
    with torch.no_grad():
        if mixed_targets:
            for xb, y_reg_b, y_bin_b, y_state_b in dl:
                xb = xb.to(dev)
                embedding_batches.append(model.encode(xb).detach().cpu().numpy())
                reg_out, bin_out, state_out = model(xb)
                if reg_out is not None:
                    reg_true_batches.append(y_reg_b.detach().cpu().numpy())
                    reg_pred_batches.append(reg_out.detach().cpu().numpy())
                if bin_out is not None:
                    bin_true_batches.append(y_bin_b.detach().cpu().numpy())
                    bin_prob_batches.append(torch.sigmoid(bin_out).detach().cpu().numpy())
                if state_out is not None:
                    state_true_batches.append(y_state_b.detach().cpu().numpy())
                    state_pred_batches.append(torch.argmax(state_out, dim=-1).detach().cpu().numpy())
        else:
            ys = []
            yp = []
            for xb, yb in dl:
                xb = xb.to(dev)
                embedding_batches.append(model.encode(xb).detach().cpu().numpy())
                pred = model(xb)
                ys.append(yb.detach().cpu().numpy())
                yp.append(pred.detach().cpu().numpy())
            y_true_n = np.concatenate(ys, axis=0)
            y_pred_n = np.concatenate(yp, axis=0)
            y_true = (y_true_n * sigma[None, None, :]) + mu[None, None, :]
            y_pred = (y_pred_n * sigma[None, None, :]) + mu[None, None, :]

    if mixed_targets and reg_true_batches:
        y_reg_true_n = np.concatenate(reg_true_batches, axis=0)
        y_reg_pred_n = np.concatenate(reg_pred_batches, axis=0)
        y_reg_true = (y_reg_true_n * reg_sigma[None, None, :]) + reg_mu[None, None, :]
        y_reg_pred = (y_reg_pred_n * reg_sigma[None, None, :]) + reg_mu[None, None, :]
    else:
        y_reg_true_n = np.zeros((len(end_idx), len(run_hz_list), 0), dtype=np.float32)
        y_reg_pred_n = np.zeros((len(end_idx), len(run_hz_list), 0), dtype=np.float32)
        y_reg_true = y_reg_true_n
        y_reg_pred = y_reg_pred_n
    y_bin_true = np.concatenate(bin_true_batches, axis=0) if bin_true_batches else np.zeros((len(end_idx), len(run_hz_list), 0), dtype=np.float32)
    y_bin_prob = np.concatenate(bin_prob_batches, axis=0) if bin_prob_batches else np.zeros((len(end_idx), len(run_hz_list), 0), dtype=np.float32)
    y_state_true = np.concatenate(state_true_batches, axis=0) if state_true_batches else np.zeros((len(end_idx), len(run_hz_list)), dtype=np.int64)
    y_state_pred = np.concatenate(state_pred_batches, axis=0) if state_pred_batches else np.zeros((len(end_idx), len(run_hz_list)), dtype=np.int64)
    embeddings_np = np.concatenate(embedding_batches, axis=0) if embedding_batches else np.zeros((len(end_idx), 0), dtype=np.float32)

    preds_by_h: Dict[str, pd.DataFrame] = {}
    per_h_metrics: Dict[str, Dict[str, Any]] = {}
    for i in keep_idx:
        hz = run_hz_list[i]
        hs = int(run_horizon_steps[i])
        target_idx = end_idx + hs
        out = pd.DataFrame(
            {
                "sample_end_index": end_idx.astype(np.int64),
                "target_index": target_idx.astype(np.int64),
                "horizon": [str(hz)] * len(end_idx),
            }
        )
        out["timestamp"] = df2[timestamp_col].iloc[target_idx].to_numpy()
        if group_col:
            out[group_col] = df2[group_col].iloc[target_idx].astype(str).to_numpy()
        hz_metrics: Dict[str, Any] = {}
        if mixed_targets:
            for j, c in enumerate(reg_target_cols):
                out[f"true_{c}"] = y_reg_true[:, i, j].astype(np.float32)
                out[f"pred_{c}"] = y_reg_pred[:, i, j].astype(np.float32)
                out[f"err_{c}"] = (y_reg_pred[:, i, j] - y_reg_true[:, i, j]).astype(np.float32)
            if y_reg_true.shape[2] > 0:
                hz_metrics["regression"] = _compute_metrics(
                    y_reg_true[:, i, :].astype(np.float32),
                    y_reg_pred[:, i, :].astype(np.float32),
                )
                hz_metrics["regression_per_target"] = _compute_per_feature_metrics(
                    y_reg_true[:, i, :].astype(np.float32),
                    y_reg_pred[:, i, :].astype(np.float32),
                    reg_target_cols,
                )
            for j, c in enumerate(bin_target_cols):
                out[f"true_{c}"] = y_bin_true[:, i, j].astype(np.float32)
                out[f"pred_{c}"] = y_bin_prob[:, i, j].astype(np.float32)
                out[f"err_{c}"] = (y_bin_prob[:, i, j] - y_bin_true[:, i, j]).astype(np.float32)
            if y_bin_true.shape[2] > 0:
                hz_metrics["binary_accuracy"] = float(
                    np.mean((y_bin_prob[:, i, :] >= 0.5).astype(np.float32) == y_bin_true[:, i, :])
                )
            if state_target_col:
                true_state_idx = y_state_true[:, i]
                pred_state_idx = y_state_pred[:, i]
                true_state = np.full_like(true_state_idx, fill_value=np.nan, dtype=np.float64)
                pred_state = np.full_like(pred_state_idx, fill_value=np.nan, dtype=np.float64)
                valid_state = true_state_idx >= 0
                if np.any(valid_state):
                    cls_arr = np.asarray(state_classes, dtype=np.int64)
                    true_state[valid_state] = cls_arr[true_state_idx[valid_state]].astype(np.float64)
                    pred_ok = pred_state_idx[valid_state]
                    pred_in_range = (pred_ok >= 0) & (pred_ok < len(state_classes))
                    pred_state_valid = np.full(pred_ok.shape, np.nan, dtype=np.float64)
                    pred_state_valid[pred_in_range] = cls_arr[pred_ok[pred_in_range]].astype(np.float64)
                    pred_state[valid_state] = pred_state_valid
                    hz_metrics["state_accuracy"] = float(np.mean(true_state_idx[valid_state] == pred_state_idx[valid_state]))
                out[f"true_{state_target_col}"] = true_state.astype(np.float32)
                out[f"pred_{state_target_col}"] = pred_state.astype(np.float32)
                out[f"err_{state_target_col}"] = (
                    pd.to_numeric(out[f"pred_{state_target_col}"], errors="coerce")
                    - pd.to_numeric(out[f"true_{state_target_col}"], errors="coerce")
                ).to_numpy(dtype=np.float32)
            preds_by_h[str(hz)] = out
            per_h_metrics[str(hz)] = hz_metrics
            if "regression" in hz_metrics:
                _log_progress(
                    f"[backtest] horizon={hz} samples={len(out)} "
                    f"rmse={float(hz_metrics['regression']['rmse']):.6f} "
                    f"r2={float(hz_metrics['regression']['r2']):.6f}"
                )
            else:
                _log_progress(
                    f"[backtest] horizon={hz} samples={len(out)} "
                    f"bin_acc={float(hz_metrics.get('binary_accuracy', 0.0)):.6f} "
                    f"state_acc={float(hz_metrics.get('state_accuracy', 0.0)):.6f}"
                )
        else:
            for j, c in enumerate(feature_cols):
                out[f"true_{c}"] = y_true[:, i, j].astype(np.float32)
                out[f"pred_{c}"] = y_pred[:, i, j].astype(np.float32)
                out[f"err_{c}"] = (y_pred[:, i, j] - y_true[:, i, j]).astype(np.float32)
            preds_by_h[str(hz)] = out
            per_h_metrics[str(hz)] = _compute_metrics(y_true[:, i, :].astype(np.float32), y_pred[:, i, :].astype(np.float32))
            per_h_metrics[str(hz)]["per_feature"] = _compute_per_feature_metrics(
                y_true[:, i, :].astype(np.float32),
                y_pred[:, i, :].astype(np.float32),
                feature_cols,
            )
            _log_progress(
                f"[backtest] horizon={hz} samples={len(out)} rmse={float(per_h_metrics[str(hz)]['rmse']):.6f} "
                f"r2={float(per_h_metrics[str(hz)]['r2']):.6f}"
            )

    metrics = {
        "per_horizon": per_h_metrics,
        "data": {
            "num_samples": int(len(end_idx)),
            "num_features": int(len(feature_cols)),
            "num_regression_targets": int(len(reg_target_cols)),
            "num_binary_targets": int(len(bin_target_cols)),
            "state_target_col": str(state_target_col),
            "timestamp_col": str(timestamp_col),
            "group_col": str(group_col),
            "horizons": hz_list,
            "horizon_steps": [int(x) for x in horizon_steps],
            "lookback": int(use_lookback),
            "stride": int(stride),
            "target_mode": str(use_target_mode),
        },
    }
    emb_df = pd.DataFrame(
        {
            "sample_end_index": end_idx.astype(np.int64),
            "timestamp": df2[timestamp_col].iloc[end_idx].to_numpy(),
        }
    )
    if group_col:
        emb_df[group_col] = df2[group_col].iloc[end_idx].astype(str).to_numpy()
    emb_value_cols = (
        list(reg_target_cols)
        + list(bin_target_cols)
        + ([state_target_col] if state_target_col else [])
        if mixed_targets
        else list(feature_cols)
    )
    for c in emb_value_cols:
        if c and c in df2.columns and c not in emb_df.columns:
            emb_df[c] = pd.to_numeric(df2[c].iloc[end_idx], errors="coerce").to_numpy(dtype=np.float32)
    for j in range(embeddings_np.shape[1]):
        emb_df[f"embedding_{j:03d}"] = embeddings_np[:, j].astype(np.float32)

    return TimeSeriesTransformerMultiHorizonBacktestResult(
        predictions_by_horizon=preds_by_h,
        metrics=metrics,
        feature_cols=(
            list(reg_target_cols)
            + list(bin_target_cols)
            + ([state_target_col] if state_target_col else [])
            if mixed_targets
            else feature_cols
        ),
        embeddings=emb_df,
    )

def backtest_timeseries_transformer(
    df: pd.DataFrame,
    model_path: Path,
    *,
    timestamp_col: str,
    group_col: str = "",
    horizon: str = "",
    lookback: int = 0,
    stride: int = 1,
    max_gap_seconds: float = 0.0,
    target_mode: str = "",
    batch_size: int = 256,
    dataloader_num_workers: int = 0,
    device: str = "auto",
) -> TimeSeriesTransformerBacktestResult:
    torch, nn, DataLoader, Dataset = _require_torch()
    _log_progress(f"[backtest] starting single-horizon model_path={model_path}")

    bundle = load_timeseries_transformer_bundle(Path(model_path))
    model_cfg = dict(bundle.get("model_config", {}))
    norm_cfg = dict(bundle.get("normalization", {}))

    feature_cols = [str(c) for c in norm_cfg.get("feature_cols", [])]
    if not feature_cols:
        raise ValueError("Bundle normalization.feature_cols is empty")
    if timestamp_col not in df.columns:
        raise ValueError(f"timestamp_col not found: {timestamp_col}")
    if group_col and group_col not in df.columns:
        raise ValueError(f"group_col not found: {group_col}")

    model_horizon = str(model_cfg.get("horizon", "")).strip()
    use_horizon = str(horizon).strip() if str(horizon).strip() else model_horizon
    if not use_horizon:
        raise ValueError("No horizon provided and no horizon saved in bundle")
    use_lookback = int(lookback) if int(lookback) > 0 else int(model_cfg.get("lookback", 0))
    if use_lookback <= 0:
        raise ValueError("lookback must be > 0 (either argument or bundle model_config.lookback)")
    use_target_mode = str(target_mode).strip() if str(target_mode).strip() else str(model_cfg.get("target_mode", "mean"))
    _log_progress(
        f"[backtest] rows={len(df)} features={len(feature_cols)} horizon={use_horizon} "
        f"lookback={int(use_lookback)} stride={int(stride)}"
    )

    df2 = df.copy()
    if bool(model_cfg.get("time_cyc_features", False)):
        df2 = _add_time_cyc_features(df2, timestamp_col=timestamp_col)
    missing_cols = [c for c in feature_cols if c not in df2.columns]
    if missing_cols:
        raise ValueError(f"Input dataset missing feature columns: {', '.join(missing_cols)}")
    if not pd.api.types.is_datetime64_any_dtype(df2[timestamp_col]):
        maybe_dt = pd.to_datetime(df2[timestamp_col], errors="coerce", utc=True)
        if maybe_dt.notna().mean() > 0.9:
            df2[timestamp_col] = maybe_dt
    sort_cols = [group_col, timestamp_col] if group_col else [timestamp_col]
    df2 = df2.sort_values(sort_cols).reset_index(drop=True)

    feat = df2[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    valid_row = np.all(np.isfinite(feat), axis=1)
    if valid_row.mean() < 1.0:
        df2 = df2.loc[valid_row].reset_index(drop=True)
        feat = feat[valid_row]

    mu = np.asarray(norm_cfg.get("mean", []), dtype=np.float32)
    sigma = np.asarray(norm_cfg.get("std", []), dtype=np.float32)
    if mu.shape[0] != feat.shape[1] or sigma.shape[0] != feat.shape[1]:
        raise ValueError("Bundle normalization shape does not match input feature count")
    sigma = np.where(np.abs(sigma) > 1e-6, sigma, 1.0).astype(np.float32)
    feat_n = ((feat - mu) / sigma).astype(np.float32, copy=False)
    _log_progress("[backtest] generating rolling windows")

    sample_period_seconds = _infer_sample_period_seconds(df2[timestamp_col])
    horizon_seconds = _parse_duration_seconds(use_horizon)
    horizon_steps = max(1, int(round(horizon_seconds / max(1e-9, sample_period_seconds))))
    end_idx, _ = _build_end_indices(
        df2,
        timestamp_col=timestamp_col,
        group_col=group_col,
        lookback=use_lookback,
        horizon_steps=horizon_steps,
        stride=int(stride),
        max_gap_seconds=float(max_gap_seconds),
    )

    class WindowDataset(Dataset):
        def __init__(self, features, ends, lookback_v, horizon_steps_v, target_mode_v):
            self.impl = _WindowDataset(features, ends, lookback_v, horizon_steps_v, target_mode_v)

        def __len__(self):
            return len(self.impl)

        def __getitem__(self, i):
            return self.impl[i]

    ds = WindowDataset(feat_n, end_idx, use_lookback, horizon_steps, use_target_mode)
    if len(ds) == 0:
        raise ValueError("No backtest samples generated for this horizon/configuration")
    _log_progress(f"[backtest] generated_samples={len(ds)}")

    pin_memory = bool(torch.cuda.is_available())
    dl = DataLoader(ds, batch_size=int(batch_size), shuffle=False, num_workers=int(dataloader_num_workers), pin_memory=pin_memory)

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    _log_progress(
        f"[backtest] device={dev} batch_size={int(batch_size)} dataloader_workers={int(dataloader_num_workers)}"
    )

    model = _TransformerRegressor(
        nn,
        input_dim=int(model_cfg.get("input_dim", feat_n.shape[1])),
        d_model=int(model_cfg.get("d_model", 128)),
        nhead=int(model_cfg.get("nhead", 4)),
        num_layers=int(model_cfg.get("num_layers", 2)),
        ff_dim=int(model_cfg.get("ff_dim", 256)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        max_lookback=use_lookback,
    ).model.to(dev)
    model.load_state_dict(bundle["model_state_dict"])
    model.eval()

    ys = []
    yp = []
    _log_progress("[backtest] running model inference")
    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(dev)
            pred = model(xb)
            ys.append(yb.detach().cpu().numpy())
            yp.append(pred.detach().cpu().numpy())
    y_true_n = np.concatenate(ys, axis=0)
    y_pred_n = np.concatenate(yp, axis=0)
    y_true = (y_true_n * sigma[None, :]) + mu[None, :]
    y_pred = (y_pred_n * sigma[None, :]) + mu[None, :]

    target_idx = end_idx + int(horizon_steps)
    out = pd.DataFrame(
        {
            "sample_end_index": end_idx.astype(np.int64),
            "target_index": target_idx.astype(np.int64),
            "horizon": [str(use_horizon)] * len(end_idx),
        }
    )
    out["timestamp"] = df2[timestamp_col].iloc[target_idx].to_numpy()
    if group_col:
        out[group_col] = df2[group_col].iloc[target_idx].astype(str).to_numpy()
    for j, c in enumerate(feature_cols):
        out[f"true_{c}"] = y_true[:, j].astype(np.float32)
        out[f"pred_{c}"] = y_pred[:, j].astype(np.float32)
        out[f"err_{c}"] = (y_pred[:, j] - y_true[:, j]).astype(np.float32)

    metrics = {
        "overall": _compute_metrics(y_true.astype(np.float32), y_pred.astype(np.float32)),
        "per_feature": {
            c: _compute_metrics(
                y_true[:, i : i + 1].astype(np.float32),
                y_pred[:, i : i + 1].astype(np.float32),
            )
            for i, c in enumerate(feature_cols)
        },
        "data": {
            "num_samples": int(len(out)),
            "num_features": int(len(feature_cols)),
            "timestamp_col": str(timestamp_col),
            "group_col": str(group_col),
            "horizon": str(use_horizon),
            "horizon_steps": int(horizon_steps),
            "lookback": int(use_lookback),
            "stride": int(stride),
            "target_mode": str(use_target_mode),
            "sample_period_seconds": float(sample_period_seconds),
        },
    }
    _log_progress(
        f"[backtest] horizon={use_horizon} samples={len(out)} rmse={float(metrics['overall']['rmse']):.6f} "
        f"r2={float(metrics['overall']['r2']):.6f}"
    )
    return TimeSeriesTransformerBacktestResult(predictions=out, metrics=metrics, feature_cols=feature_cols)
