"""Result dataclasses and constants for timeseries transformer models."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


TIME_CYC_COLUMNS = (
    "time_hour_sin",
    "time_hour_cos",
    "time_dow_sin",
    "time_dow_cos",
)


class TimeSeriesTransformerResult:
    model_path: Path
    metrics_path: Path
    config_path: Path

class TimeSeriesTransformerMultiHorizonResult:
    model_path: Path
    metrics_path: Path
    config_path: Path

class TimeSeriesTransformerBacktestResult:
    predictions: pd.DataFrame
    metrics: Dict[str, Any]
    feature_cols: List[str]

class TimeSeriesTransformerMultiHorizonBacktestResult:
    predictions_by_horizon: Dict[str, pd.DataFrame]
    metrics: Dict[str, Any]
    feature_cols: List[str]
    embeddings: Optional[pd.DataFrame] = None
