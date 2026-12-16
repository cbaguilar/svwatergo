from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from python.ml.timeseries import (
    backtest_timeseries_transformer,
    backtest_timeseries_transformer_multihorizon,
    expected_plc_raw_feature_columns,
    expected_plc_window_feature_columns,
    fit_timeseries_transformer,
    fit_timeseries_transformer_multihorizon,
    load_timeseries_transformer_bundle,
)
from python.ml.timeseries.features import (
    _add_time_cyc_features,
    _parse_duration_seconds,
    _prepare_mixed_task_frame,
    resolve_timeseries_feature_columns,
)
from python.ml.timeseries.results import TIME_CYC_COLUMNS
from python.ml.timeseries.windowing import _build_end_indices, _compute_metrics, _split_by_time


class TimeSeriesPackageTest(unittest.TestCase):
    def test_public_exports_and_legacy_shim(self) -> None:
        from python.ml.train import timeseries_transformer as legacy

        for name in (
            "fit_timeseries_transformer",
            "fit_timeseries_transformer_multihorizon",
            "backtest_timeseries_transformer",
            "backtest_timeseries_transformer_multihorizon",
            "load_timeseries_transformer_bundle",
        ):
            self.assertTrue(callable(getattr(legacy, name)))
            self.assertTrue(callable(globals()[name]))

    def test_duration_and_time_cyclic_features(self) -> None:
        self.assertEqual(_parse_duration_seconds("1m"), 60)
        self.assertEqual(_parse_duration_seconds("1h"), 3600)
        self.assertEqual(_parse_duration_seconds("6h"), 6 * 3600)
        df = pd.DataFrame({"ts": pd.date_range("2026-01-01", periods=4, freq="1h", tz="UTC"), "x": [1, 2, 3, 4]})
        out = _add_time_cyc_features(df, timestamp_col="ts")
        for col in TIME_CYC_COLUMNS:
            self.assertIn(col, out.columns)

    def test_windowing_and_metrics(self) -> None:
        ts = pd.date_range("2026-01-01", periods=12, freq="1s", tz="UTC")
        df = pd.DataFrame({"ts": ts, "x": np.arange(12, dtype=np.float32)})
        end_idx, end_t = _build_end_indices(
            df,
            timestamp_col="ts",
            group_col="",
            lookback=3,
            horizon_steps=2,
            stride=1,
            max_gap_seconds=0.0,
        )
        self.assertTrue(len(end_idx) > 0)
        self.assertEqual(end_idx.shape, end_t.shape)
        train, val, test = _split_by_time(np.arange(10, dtype=np.float64), 0.7, 0.15)
        self.assertEqual(len(train) + len(val) + len(test), 10)
        metrics = _compute_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.5, 2.0, 2.5]))
        self.assertIn("mae", metrics)
        self.assertIn("rmse", metrics)

    def test_mixed_task_and_site_columns(self) -> None:
        df = pd.DataFrame(
            {
                "ts": pd.date_range("2026-01-01", periods=5, freq="1s", tz="UTC"),
                "flow": [1.0, 2.0, 3.0, 4.0, 5.0],
                "state": [1, 0, 1, 0, 1],
            }
        )
        prepared, info = _prepare_mixed_task_frame(
            df,
            selected_cols=["flow", "state"],
            state_col="state",
        )
        self.assertIsInstance(prepared, pd.DataFrame)
        self.assertIsInstance(info, dict)
        self.assertIn("state__onehot_1", prepared.columns)
        self.assertIsInstance(expected_plc_raw_feature_columns(site="bluerock"), list)
        self.assertIsInstance(expected_plc_window_feature_columns(site="bluerock"), list)
        cols, missing = resolve_timeseries_feature_columns(
            df,
            timestamp_col="ts",
            group_col="",
            feature_cols=["flow", "state"],
            feature_preset="auto",
            site="bluerock",
        )
        self.assertIn("flow", cols)
        self.assertIsInstance(missing, list)


if __name__ == "__main__":
    unittest.main()
