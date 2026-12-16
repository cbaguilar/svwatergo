#!/usr/bin/env python3
"""Compatibility shim. Implementation lives in python.analytics.audio_datasets."""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

from python.analytics.audio_datasets.event_builder import (
    BLUEROCK_WYZE_CAMERAS,
    PRYORFARM_WYZE_CAMERAS,
    SANTATERESA_WYZE_CAMERAS,
    SourceDay,
    _attach_event_windows,
    _build_rpi_stage,
    _build_stats,
    _build_wyze_stage,
    _canonical_audio_source,
    _canonical_wyze_camera,
    _convert_wyze_day,
    _import_ml_audio_mel,
    _import_window_features_pipeline,
    _label_segments_with_plc_overlap,
    _parse_bool_text,
    _parse_rpi_end_ts,
    _read_plc_day,
    _resolve_paths,
    _run,
    _safe_name,
    _segment_source_day,
    _site_default_wyze_cameras,
    _split_assign_source_day_event,
    _stable_group_sort_key,
    _step_hold_true_and_known_s,
    _ts_ns,
    _window_features_for_segments,
    _write_outputs,
    main,
    parse_args,
)


if __name__ == "__main__":
    main()
