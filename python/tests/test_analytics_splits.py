from __future__ import annotations

import datetime as dt
import unittest
from pathlib import Path

import pandas as pd

from python.analytics.shared.dates import _daterange, _parse_date
from python.analytics.shared.plc import _as_binary, _expand, _site_from_path
from python.analytics.shared.plotting import _drop_all_na_axes, _parse_label_map


class SharedAnalyticsHelpersTest(unittest.TestCase):
    def test_dates(self) -> None:
        d0 = _parse_date("2026-01-01")
        d1 = _parse_date("2026-01-03")
        self.assertIsInstance(d0, dt.date)
        self.assertEqual([d.isoformat() for d in _daterange(d0, d1)], ["2026-01-01", "2026-01-02", "2026-01-03"])
        with self.assertRaises(SystemExit):
            _daterange(d1, d0)

    def test_plc_helpers(self) -> None:
        self.assertEqual(
            _site_from_path(Path("/data/plc/site=bluerock/date=2026-01-01/data.parquet")),
            "bluerock",
        )
        self.assertEqual(_as_binary(pd.Series([0, 1, 2])).tolist(), [0, 1, 1])
        self.assertIsInstance(_expand(["no-such-file-*"]), list)

    def test_plot_label_helpers(self) -> None:
        self.assertIsInstance(_parse_label_map(""), dict)
        df = pd.DataFrame({"x": [None, None]})
        # Helper either drops all-NA axes or returns frame safely.
        out = _drop_all_na_axes(df)
        self.assertIsInstance(out, pd.DataFrame)


class RefactoredAnalyticsEntrypointsTest(unittest.TestCase):
    def test_shims_and_modules_import(self) -> None:
        from python.analytics import build_audio_actuation_dataset as act_shim
        from python.analytics import build_audio_event_dataset as event_shim
        from python.analytics import inspect_event_windows_server as inspector_shim
        from python.analytics.audio_datasets import actuation_builder, event_builder
        from python.analytics.event_inspector.server import _arg_parser, make_handler
        from python.analytics.window_pca import scalable_cli
        from python.analytics.window_pca.scalable.cli import _build_argparser

        self.assertTrue(callable(act_shim.main))
        self.assertTrue(callable(event_shim.main))
        self.assertTrue(callable(inspector_shim.main))
        self.assertTrue(callable(actuation_builder.main))
        self.assertTrue(callable(event_builder.main))
        self.assertTrue(callable(make_handler))
        self.assertIsNotNone(_arg_parser().parse_args([]))
        args = _build_argparser().parse_args(
            ["--local-root", "/tmp", "--site", "bluerock", "--date-from", "2026-01-01", "--date-to", "2026-01-02"]
        )
        self.assertEqual(args.site, "bluerock")
        self.assertTrue(callable(scalable_cli.main))


if __name__ == "__main__":
    unittest.main()
