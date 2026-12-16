#!/usr/bin/env python3
"""Compatibility shim for legacy `inspect_event_windows_server` imports."""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

from python.analytics.event_inspector.html import (
    PARQUET_QUERY_HTML,
    UI_HTML,
    UPLOAD_HTML,
)
from python.analytics.event_inspector.media import (
    _convert_to_wav_ffmpeg,
    _load_wav_for_spec,
    _plot_matrix_png,
    _plot_wav_spec_png,
    _plot_waveform_and_spectrogram_png,
    _sanitize_upload_name,
    _summarize_classic_prediction,
    _write_wav_pcm16,
)
from python.analytics.event_inspector.server import (
    _arg_parser,
    main,
    make_handler,
)
from python.analytics.event_inspector.state import (
    AppState,
    DEFAULT_DATA_ROOT,
    DEFAULT_MODELS_DIR,
    DEFAULT_SAMPLES,
    DEFAULT_SAMPLES_GLOB,
    DEFAULT_UPLOAD_MODEL,
    DEFAULT_UPLOAD_MODEL_CANDIDATES,
    DEFAULT_UPLOAD_ROOT,
    PARQUET_PRESETS,
    _build_root_aliases,
    _dataset_super_root,
    _default_allowed_roots,
    _infer_site_from_samples_path,
    _q1,
    _render_dir_listing_html,
    _render_root_index_html,
    _safe_under_root,
)


if __name__ == "__main__":
    raise SystemExit(main())
