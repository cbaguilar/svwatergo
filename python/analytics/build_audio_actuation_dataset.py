#!/usr/bin/env python3
"""Compatibility shim. Implementation lives in python.analytics.audio_datasets."""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

from python.analytics.audio_datasets.actuation_builder import (
    _attach_event_windows_for_combo,
    _bucket_duty,
    _build_actuation_labels,
    _build_selected_actuation_key,
    _build_stats,
    _find_duty_col,
    _fit_and_write_plc_pca,
    _json_ready_feature_ranges,
    _parse_csv_list,
    _split_assign_by_combo,
    _write_embeddings,
    _write_outputs,
    main,
    parse_args,
)


if __name__ == "__main__":
    main()
