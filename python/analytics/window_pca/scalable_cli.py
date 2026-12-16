#!/usr/bin/env python3
"""Compatibility shim for legacy `window_pca.scalable_cli` imports."""
from __future__ import annotations

from python.analytics.window_pca.scalable.cli import (
    _build_argparser,
    main,
)
from python.analytics.window_pca.scalable.core import (
    _build_loadings_tables,
    _daterange,
    _default_color_include_regex,
    _discover_sources,
    _ensure_axis_range,
    _ensure_cols,
    _filter_rows,
    _fit_core_subset,
    _hist2d_add,
    _hist3d_add,
    _hist3d_sparse_df,
    _is_discrete_col,
    _parse_csv_cols,
    _parse_date,
    _pick_color_cols,
    _project_scores,
    _projection_out_path,
    _resolve_backend,
    _sample_df,
    _save_json,
    _source_date,
    _source_schema_cols,
    _state_label_for_value,
    _subsample_points,
    _update_reservoir,
    _update_reservoir_df,
)
from python.analytics.window_pca.scalable.plotting import (
    _latex_escape,
    _render_color_grid_pages,
    _render_contribution_bars,
    _render_heatmaps,
    _render_hdbscan_clusters,
    _render_kmeans_clusters,
    _render_points,
    _render_top_loadings_table,
    _run_hdbscan_labels,
    _run_kmeans_labels,
    _write_top_loadings_latex,
)


if __name__ == "__main__":
    raise SystemExit(main())
