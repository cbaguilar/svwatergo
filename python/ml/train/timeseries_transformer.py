"""Compatibility shim for legacy timeseries transformer imports.

Implementation lives in `python.ml.timeseries`.
"""
from __future__ import annotations

from python.ml.timeseries import (
    TimeSeriesTransformerBacktestResult,
    TimeSeriesTransformerMultiHorizonBacktestResult,
    TimeSeriesTransformerMultiHorizonResult,
    TimeSeriesTransformerResult,
    backtest_timeseries_transformer,
    backtest_timeseries_transformer_multihorizon,
    expected_plc_raw_feature_columns,
    expected_plc_window_feature_columns,
    fit_timeseries_transformer,
    fit_timeseries_transformer_multihorizon,
    load_timeseries_transformer_bundle,
    resolve_timeseries_feature_columns,
)
from python.ml.timeseries.features import (
    _add_time_cyc_features,
    _infer_sample_period_seconds,
    _is_binary_like_series,
    _is_excluded_auto_feature,
    _log_progress,
    _parse_duration_seconds,
    _prepare_mixed_task_frame,
    _select_auto_feature_columns,
    _time_seconds,
)
from python.ml.timeseries.models import (
    _MultiHorizonTransformerRegressor,
    _MultiHorizonWindowDataset,
    _MultiTaskTransformer,
    _MultiTaskWindowDataset,
    _TransformerRegressor,
    _WindowDataset,
    _require_torch,
)
from python.ml.timeseries.results import (
    TIME_CYC_COLUMNS,
)
from python.ml.timeseries.windowing import (
    _append_segment_indices,
    _build_end_indices,
    _compute_metrics,
    _compute_per_feature_metrics,
    _split_by_time,
)
