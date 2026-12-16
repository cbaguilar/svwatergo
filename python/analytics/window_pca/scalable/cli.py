"""CLI entrypoint for scalable noninteractive window-PCA pipeline."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import joblib
from python.analytics.site_alias import alias_site_names
from ..model import apply_controls_weight, apply_derivatives_weight, extract_matrix, fit_pca
from ..selection import select_pca_columns

from .core import (
    _build_loadings_tables,
    _daterange,
    _discover_sources,
    _ensure_axis_range,
    _ensure_cols,
    _filter_rows,
    _fit_core_subset,
    _hist2d_add,
    _hist3d_add,
    _hist3d_sparse_df,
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
    _subsample_points,
    _update_reservoir,
    _update_reservoir_df,
)
from .plotting import (
    _render_color_grid_pages,
    _render_contribution_bars,
    _render_hdbscan_clusters,
    _render_heatmaps,
    _render_kmeans_clusters,
    _render_points,
    _render_top_loadings_table,
    _run_hdbscan_labels,
    _run_kmeans_labels,
    _write_top_loadings_latex,
)


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Scalable noninteractive PCA pipeline for window_features. "
            "Fits PCA on a bounded sample, then projects all matching files "
            "and emits render-friendly density artifacts."
        )
    )
    p.add_argument("--local-root", required=True, help="Root directory containing window_features parquet files")
    p.add_argument("--site", required=True)
    p.add_argument("--date-from", required=True, help="Start date YYYY-MM-DD (inclusive, UTC)")
    p.add_argument("--date-to", required=True, help="End date YYYY-MM-DD (inclusive, UTC)")
    p.add_argument("--window-s", type=int, default=None)
    p.add_argument("--stride-s", type=int, default=None)
    p.add_argument("--input-list", default=None, help="Optional text file with explicit parquet file paths")

    p.add_argument("--pca-cols", default=None, help="Comma-separated PCA columns (optional)")
    p.add_argument("--include-regex", action="append", default=[])
    p.add_argument("--exclude-regex", action="append", default=[])
    p.add_argument("--include-cols-file", default=None)
    p.add_argument("--exclude-cols-file", default=None)
    p.add_argument("--drop-cols", default=None)
    p.add_argument("--drop-unknown", action="store_true", help="Drop state_unknown==1 rows")

    p.add_argument("--n-components", type=int, default=3)
    p.add_argument("--no-standardize", action="store_true")
    p.add_argument("--fill-value", type=float, default=0.0)
    p.add_argument("--clip-abs", type=float, default=None)
    p.add_argument("--controls-weight", type=float, default=1.0)
    p.add_argument("--controls-off", action="store_true")
    p.add_argument("--control-regex", action="append", default=[])
    p.add_argument("--derivatives-weight", type=float, default=1.0, help="Scale factor applied to __d1 features before PCA")

    p.add_argument("--fit-sample-per-file", type=int, default=2000)
    p.add_argument("--fit-max-samples", type=int, default=2_000_000)
    p.add_argument("--fit-seed", type=int, default=0)
    p.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "cpu", "gpu"],
        help="Projection backend. gpu uses cupy for score projection if available.",
    )

    p.add_argument("--write-projections", action="store_true", help="Write projected parquet per source")
    p.add_argument("--projection-compression", default="snappy")
    p.add_argument(
        "--preserve-cols",
        default="window_start_ts,state__last,alarm__duty,deliveryrun__duty,ropumprun__duty",
        help="Comma-separated pass-through columns in projected parquet output",
    )

    p.add_argument(
        "--render-mode",
        default="both",
        choices=["none", "heatmap", "points", "both"],
        help="Noninteractive render artifacts to generate",
    )
    p.add_argument("--hist-bins-2d", type=int, default=1200)
    p.add_argument("--hist-bins-3d", type=int, default=160)
    p.add_argument("--range-q-low", type=float, default=0.005)
    p.add_argument("--range-q-high", type=float, default=0.995)
    p.add_argument("--max-render-points", type=int, default=2_000_000)
    p.add_argument("--hdbscan", action="store_true", help="Run HDBSCAN on the PCA point sample and render clusters")
    p.add_argument("--hdbscan-min-cluster-size", type=int, default=500)
    p.add_argument("--hdbscan-min-samples", type=int, default=None)
    p.add_argument("--hdbscan-max-points", type=int, default=100_000)
    p.add_argument("--kmeans", action="store_true", help="Run KMeans on the PCA point sample and render clusters")
    p.add_argument("--kmeans-k", type=int, default=8, help="Number of KMeans clusters")
    p.add_argument("--color-grid", action="store_true", help="Render 3D color-point grid atlas")
    p.add_argument(
        "--color-cols",
        default="",
        help="Comma-separated columns for color grid. If empty, regex-based selection is used.",
    )
    p.add_argument("--color-include-regex", action="append", default=[])
    p.add_argument("--color-exclude-regex", action="append", default=[])
    p.add_argument("--color-max-cols", type=int, default=18, help="Max color columns for grid rendering")
    p.add_argument("--color-grid-cols-per-page", type=int, default=9, help="Subplots per grid page")
    p.add_argument(
        "--color-grid-fit-quantile",
        type=float,
        default=0.0,
        help="If in (0,1], keep central PCA core for color-grid panels (alarm panel still uses all points).",
    )
    p.add_argument(
        "--color-grid-fit-method",
        choices=["axis", "mahal"],
        default="mahal",
        help="Core fit method for color-grid quantile filtering.",
    )

    p.add_argument("--out-dir", default="./pca_out")
    p.add_argument("--out-prefix", default="bluerock_alltime")
    p.add_argument(
        "--loadings-table-top-k",
        type=int,
        default=5,
        help="Top-K features per PC to render in the loadings table PNG",
    )
    p.add_argument("--verbose", action="store_true")
    return p

def main() -> None:
    args = _build_argparser().parse_args()
    t0 = time.time()
    t_discover0 = t0
    if args.controls_off:
        args.controls_weight = 0.0

    if args.verbose:
        print(
            "[start] scalable PCA "
            f"site={args.site} range={args.date_from}..{args.date_to} "
            f"window_s={args.window_s} backend={args.backend} render_mode={args.render_mode}"
        )

    sources = _discover_sources(
        local_root=args.local_root,
        site=args.site,
        date_from=args.date_from,
        date_to=args.date_to,
        window_s=args.window_s,
        stride_s=args.stride_s,
        input_list=args.input_list,
    )
    if not sources:
        raise SystemExit("No input sources discovered.")
    t_discover1 = time.time()

    if args.verbose:
        print(f"[discover] sources={len(sources)}")

    schema_cols = _source_schema_cols(sources[0])
    explicit_cols = _parse_csv_cols(args.pca_cols)
    always_exclude = _parse_csv_cols(args.drop_cols)
    cols = select_pca_columns(
        pd.DataFrame(columns=schema_cols),
        explicit_cols=explicit_cols if explicit_cols else None,
        include_regex=list(args.include_regex),
        exclude_regex=list(args.exclude_regex),
        include_cols_file=args.include_cols_file,
        exclude_cols_file=args.exclude_cols_file,
        always_exclude=always_exclude,
    )
    if not cols:
        raise SystemExit("No PCA columns selected. Use --pca-cols or include regexes.")

    preserve_cols = _parse_csv_cols(args.preserve_cols)
    color_cols = _pick_color_cols(
        schema_cols,
        explicit_cols=_parse_csv_cols(args.color_cols),
        include_regex=list(args.color_include_regex or []),
        exclude_regex=list(args.color_exclude_regex or []),
        max_cols=int(args.color_max_cols),
    )
    read_cols = sorted(set(cols + preserve_cols + color_cols + ["n_rows", "state_unknown"]))
    if args.verbose and args.color_grid:
        print(f"[color-grid] selected_cols={len(color_cols)} cols={color_cols}")

    rng = np.random.default_rng(int(args.fit_seed))
    t_fit_sample0 = time.time()
    sample_parts: List[pd.DataFrame] = []
    n_fit_rows_read = 0
    for i, src in enumerate(sources):
        src_cols = _source_schema_cols(src)
        use_cols = [c for c in read_cols if c in src_cols]
        df = pd.read_parquet(src, columns=use_cols, engine="pyarrow")
        df = _ensure_cols(df, cols)
        df = _filter_rows(df, bool(args.drop_unknown))
        n_fit_rows_read += len(df)
        if len(df) == 0:
            continue
        sdf = _sample_df(df[cols], int(args.fit_sample_per_file), rng)
        if len(sdf):
            sample_parts.append(sdf)
        if args.verbose and ((i + 1) % 25 == 0):
            elapsed = max(1e-9, time.time() - t0)
            print(
                f"[fit-sample] files={i+1}/{len(sources)} sampled_parts={len(sample_parts)} "
                f"rows_read={n_fit_rows_read} elapsed_s={elapsed:.1f}"
            )

    if not sample_parts:
        raise SystemExit("No rows available for PCA fit sample.")
    t_fit_sample1 = time.time()

    t_fit0 = time.time()
    df_fit = pd.concat(sample_parts, ignore_index=True, sort=False)
    if len(df_fit) > int(args.fit_max_samples):
        df_fit = _sample_df(df_fit, int(args.fit_max_samples), rng)

    control_regex = list(args.control_regex) if args.control_regex else None
    bundle = fit_pca(
        df_fit,
        cols,
        n_components=int(args.n_components),
        whiten=False,
        standardize=not bool(args.no_standardize),
        fill_value=float(args.fill_value),
        clip_abs=args.clip_abs,
        controls_weight=float(args.controls_weight),
        control_regex=control_regex,
        derivatives_weight=float(args.derivatives_weight),
    )
    t_fit1 = time.time()
    if args.verbose:
        elapsed = max(1e-9, time.time() - t0)
        print(
            f"[fit] rows_used={len(df_fit)} cols={len(cols)} "
            f"explained_var_sum={float(np.sum(bundle.pca.explained_variance_ratio_)):.4f} "
            f"elapsed_s={elapsed:.1f}"
        )

    backend, cp_mod = _resolve_backend(str(args.backend))
    components = bundle.pca.components_.astype("float64", copy=False)

    Xfit = extract_matrix(df_fit, cols, fill_value=float(args.fill_value), clip_abs=args.clip_abs)
    Xfit_s = bundle.scaler.transform(Xfit)
    Xfit_w = apply_controls_weight(Xfit_s, bundle.control_mask, bundle.controls_weight)
    Xfit_w = apply_derivatives_weight(Xfit_w, bundle.derivative_mask, bundle.derivatives_weight)
    Zfit = _project_scores(Xfit_w, components, backend, cp_mod)

    qlo = float(args.range_q_low)
    qhi = float(args.range_q_high)
    if not (0.0 <= qlo < qhi <= 1.0):
        raise SystemExit("--range-q-low/high must satisfy 0 <= low < high <= 1")

    p1_lo, p1_hi = _ensure_axis_range(*np.quantile(Zfit[:, 0], [qlo, qhi]))
    p2_lo, p2_hi = _ensure_axis_range(*np.quantile(Zfit[:, 1], [qlo, qhi]))
    p3_lo, p3_hi = _ensure_axis_range(*np.quantile(Zfit[:, 2], [qlo, qhi]))
    ranges = {"pc1": (p1_lo, p1_hi), "pc2": (p2_lo, p2_hi), "pc3": (p3_lo, p3_hi)}

    bins2d = int(args.hist_bins_2d)
    bins3d = int(args.hist_bins_3d)
    hist12 = np.zeros((bins2d, bins2d), dtype=np.uint64)
    hist13 = np.zeros((bins2d, bins2d), dtype=np.uint64)
    hist23 = np.zeros((bins2d, bins2d), dtype=np.uint64)
    hist3d = np.zeros((bins3d, bins3d, bins3d), dtype=np.uint64)

    point_sample = np.empty((0, 3), dtype=np.float64)
    color_sample_df = pd.DataFrame()
    project_rows = 0
    out_dir = Path(args.out_dir)
    projection_manifest: List[Dict[str, object]] = []
    rows_by_date: Dict[str, int] = {}
    files_by_date: Dict[str, int] = {}
    t_project0 = time.time()

    for i, src in enumerate(sources):
        src_cols = _source_schema_cols(src)
        use_cols = [c for c in read_cols if c in src_cols]
        df = pd.read_parquet(src, columns=use_cols, engine="pyarrow")
        df = _ensure_cols(df, cols)
        df = _filter_rows(df, bool(args.drop_unknown))
        if len(df) == 0:
            continue

        X = extract_matrix(df, cols, fill_value=float(args.fill_value), clip_abs=args.clip_abs)
        Xs = bundle.scaler.transform(X)
        Xw = apply_controls_weight(Xs, bundle.control_mask, bundle.controls_weight)
        Xw = apply_derivatives_weight(Xw, bundle.derivative_mask, bundle.derivatives_weight)
        Z = _project_scores(Xw, components, backend, cp_mod)

        finite = np.isfinite(Z[:, 0]) & np.isfinite(Z[:, 1]) & np.isfinite(Z[:, 2])
        if not np.any(finite):
            continue
        Z = Z[finite]
        df = df.iloc[np.nonzero(finite)[0]].reset_index(drop=True)

        x = Z[:, 0]
        y = Z[:, 1]
        z = Z[:, 2]

        if args.render_mode in {"heatmap", "both"}:
            _hist2d_add(hist12, x, y, ranges["pc1"], ranges["pc2"])
            _hist2d_add(hist13, x, z, ranges["pc1"], ranges["pc3"])
            _hist2d_add(hist23, y, z, ranges["pc2"], ranges["pc3"])
            _hist3d_add(hist3d, x, y, z, ranges["pc1"], ranges["pc2"], ranges["pc3"])

        if args.render_mode in {"points", "both"}:
            point_sample = _update_reservoir(point_sample, Z[:, :3], int(args.max_render_points), rng)
            if args.color_grid and color_cols:
                keep_color = [c for c in color_cols if c in df.columns]
                if keep_color:
                    cdf = df[keep_color].copy()
                    cdf["pca1"] = x.astype("float64")
                    cdf["pca2"] = y.astype("float64")
                    cdf["pca3"] = z.astype("float64")
                    color_sample_df = _update_reservoir_df(
                        color_sample_df,
                        cdf,
                        int(args.max_render_points),
                        rng,
                    )

        if args.write_projections:
            keep_cols = [c for c in preserve_cols if c in df.columns]
            out_df = df[keep_cols].copy()
            out_df["pca1"] = x.astype("float64")
            out_df["pca2"] = y.astype("float64")
            out_df["pca3"] = z.astype("float64")
            out_pq = _projection_out_path(out_dir, args.site, src)
            out_pq.parent.mkdir(parents=True, exist_ok=True)
            out_df.to_parquet(out_pq, index=False, compression=str(args.projection_compression))
            projection_manifest.append(
                {
                    "source": src,
                    "output_projection": str(out_pq),
                    "rows": int(len(out_df)),
                    "date": _source_date(src),
                }
            )

        project_rows += len(Z)
        d = _source_date(src)
        rows_by_date[d] = int(rows_by_date.get(d, 0) + len(Z))
        files_by_date[d] = int(files_by_date.get(d, 0) + 1)
        if args.verbose and ((i + 1) % 25 == 0):
            elapsed = max(1e-9, time.time() - t0)
            rate = project_rows / elapsed
            print(
                f"[project] files={i+1}/{len(sources)} rows={project_rows} "
                f"rows_per_s={rate:.1f} elapsed_s={elapsed:.1f}"
            )
    t_project1 = time.time()

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"{args.out_prefix}_model.joblib"
    meta_path = out_dir / f"{args.out_prefix}_metadata.json"
    loadings_wide_path = out_dir / f"{args.out_prefix}_pc_loadings_wide.parquet"
    loadings_long_path = out_dir / f"{args.out_prefix}_pc_loadings_long.parquet"
    loadings_top_json = out_dir / f"{args.out_prefix}_pc_top_contributors.json"
    loadings_table_png = out_dir / f"{args.out_prefix}_pc_top_contributors.png"
    loadings_table_svg = out_dir / f"{args.out_prefix}_pc_top_contributors.svg"
    loadings_table_tex = out_dir / f"{args.out_prefix}_pc_top_contributors.tex"
    contrib_bars_png = out_dir / f"{args.out_prefix}_pc_contrib_bars.png"
    contrib_bars_svg = out_dir / f"{args.out_prefix}_pc_contrib_bars.svg"
    points_parquet = out_dir / f"{args.out_prefix}_point_sample.parquet"
    hdbscan_parquet = out_dir / f"{args.out_prefix}_pc123_hdbscan.parquet"
    hdbscan_png = out_dir / f"{args.out_prefix}_pc123_hdbscan.png"
    kmeans_parquet = out_dir / f"{args.out_prefix}_pc123_kmeans.parquet"
    kmeans_png = out_dir / f"{args.out_prefix}_pc123_kmeans.png"
    heatmap_png = out_dir / f"{args.out_prefix}_pc_heatmaps.png"
    scatter_png = out_dir / f"{args.out_prefix}_pc123_points.png"
    voxels_parquet = out_dir / f"{args.out_prefix}_pc123_voxels.parquet"
    hist_npz = out_dir / f"{args.out_prefix}_histograms.npz"
    projection_manifest_path = out_dir / f"{args.out_prefix}_projection_manifest.json"

    try:
        import joblib  # type: ignore
    except Exception as e:
        raise SystemExit("Missing joblib. Install with: pip install joblib") from e

    joblib.dump(
        {
            "cols": bundle.cols,
            "scaler": bundle.scaler,
            "pca": bundle.pca,
            "control_mask": bundle.control_mask,
            "controls_weight": bundle.controls_weight,
            "controls_regex": bundle.controls_regex,
            "derivative_mask": bundle.derivative_mask,
            "derivatives_weight": bundle.derivatives_weight,
            "feature_ranges": bundle.feature_ranges,
        },
        model_path,
    )
    load_wide, load_long, load_top = _build_loadings_tables(bundle)
    load_wide.to_parquet(loadings_wide_path, index=False)
    load_long.to_parquet(loadings_long_path, index=False)
    _save_json(load_top, loadings_top_json)
    _render_top_loadings_table(
        load_top,
        out_png=loadings_table_png,
        out_svg=loadings_table_svg,
        top_k=int(args.loadings_table_top_k),
        title=f"{args.site} PCA top contributors ({args.date_from}..{args.date_to})",
    )
    _write_top_loadings_latex(
        load_top,
        out_tex=loadings_table_tex,
        top_k=int(args.loadings_table_top_k),
    )
    _render_contribution_bars(
        load_top,
        out_png=contrib_bars_png,
        out_svg=contrib_bars_svg,
        top_k=max(10, int(args.loadings_table_top_k)),
        n_features=len(bundle.cols),
        title=f"{args.site} PCA contribution bars ({args.date_from}..{args.date_to})",
    )

    if args.render_mode in {"heatmap", "both"}:
        _render_heatmaps(
            hist12,
            hist13,
            hist23,
            out_png=heatmap_png,
            title=f"{args.site} PCA density ({args.date_from}..{args.date_to})",
        )
        vox = _hist3d_sparse_df(hist3d, ranges)
        vox.to_parquet(voxels_parquet, index=False)
        np.savez_compressed(
            hist_npz,
            hist_pc12=hist12,
            hist_pc13=hist13,
            hist_pc23=hist23,
            hist_pc123=hist3d,
        )

    if args.render_mode in {"points", "both"} and len(point_sample):
        pd.DataFrame(
            {"pca1": point_sample[:, 0], "pca2": point_sample[:, 1], "pca3": point_sample[:, 2]}
        ).to_parquet(points_parquet, index=False)
        _render_points(
            point_sample,
            out_png=scatter_png,
            title=f"{args.site} PCA point sample ({len(point_sample):,} points)",
        )

    hdbscan_clusters = 0
    hdbscan_noise = 0
    hdbscan_points_used = 0
    kmeans_clusters = 0
    if bool(args.hdbscan) and len(point_sample):
        hdb_points = _subsample_points(
            point_sample,
            max_points=int(args.hdbscan_max_points),
            rng=rng,
        )
        labels = _run_hdbscan_labels(
            hdb_points,
            min_cluster_size=int(args.hdbscan_min_cluster_size),
            min_samples=args.hdbscan_min_samples,
        )
        if len(labels):
            hdb_df = pd.DataFrame(
                {
                    "pca1": hdb_points[:, 0],
                    "pca2": hdb_points[:, 1],
                    "pca3": hdb_points[:, 2],
                    "hdbscan_cluster": labels,
                }
            )
            hdb_df.to_parquet(hdbscan_parquet, index=False)
            _render_hdbscan_clusters(
                hdb_points,
                labels,
                out_png=hdbscan_png,
                title=f"{args.site} PCA HDBSCAN clusters ({len(hdb_points):,} points)",
            )
            uniq = np.unique(labels)
            hdbscan_clusters = int(np.sum(uniq >= 0))
            hdbscan_noise = int(np.sum(labels < 0))
            hdbscan_points_used = int(len(hdb_points))
    if bool(args.kmeans) and len(point_sample):
        labels = _run_kmeans_labels(
            point_sample,
            n_clusters=int(args.kmeans_k),
            seed=int(args.fit_seed),
        )
        if len(labels):
            km_df = pd.DataFrame(
                {
                    "pca1": point_sample[:, 0],
                    "pca2": point_sample[:, 1],
                    "pca3": point_sample[:, 2],
                    "kmeans_cluster": labels,
                }
            )
            km_df.to_parquet(kmeans_parquet, index=False)
            _render_kmeans_clusters(
                point_sample,
                labels,
                out_png=kmeans_png,
                title=f"{args.site} PCA KMeans clusters ({len(point_sample):,} points)",
            )
            kmeans_clusters = int(len(np.unique(labels)))

    color_grid_paths: List[str] = []
    color_grid_dir = out_dir / f"{args.out_prefix}_color_grids"
    if args.color_grid and args.render_mode in {"points", "both"} and len(color_sample_df):
        color_sample_core = _fit_core_subset(
            color_sample_df,
            quantile=float(args.color_grid_fit_quantile),
            method=str(args.color_grid_fit_method),
        )
        color_grid_paths = _render_color_grid_pages(
            color_sample_df,
            color_sample_core,
            color_cols=[c for c in color_cols if c in color_sample_df.columns],
            cols_per_page=int(args.color_grid_cols_per_page),
            out_dir=color_grid_dir,
            out_prefix=args.out_prefix,
            title_prefix=f"{args.site} PCA 3D color grid",
        )
    t_render1 = time.time()

    _save_json({"projections": projection_manifest}, projection_manifest_path)

    explained = bundle.pca.explained_variance_ratio_.astype("float64").tolist()
    meta: Dict[str, object] = {
        "created_utc": dt.datetime.utcnow().replace(tzinfo=dt.timezone.utc).isoformat(),
        "site": args.site,
        "date_from": args.date_from,
        "date_to": args.date_to,
        "n_sources": int(len(sources)),
        "n_rows_fit_read": int(n_fit_rows_read),
        "n_rows_fit_used": int(len(df_fit)),
        "n_rows_projected": int(project_rows),
        "cols_selected": cols,
        "n_components": int(args.n_components),
        "standardize": not bool(args.no_standardize),
        "fill_value": float(args.fill_value),
        "clip_abs": args.clip_abs,
        "controls_weight": float(bundle.controls_weight),
        "controls_regex": list(bundle.controls_regex),
        "derivatives_weight": float(bundle.derivatives_weight),
        "backend_requested": str(args.backend),
        "backend_used": backend,
        "fit_sample_per_file": int(args.fit_sample_per_file),
        "fit_max_samples": int(args.fit_max_samples),
        "fit_seed": int(args.fit_seed),
        "drop_unknown": bool(args.drop_unknown),
        "pca_cols_explicit": explicit_cols,
        "preserve_cols": preserve_cols,
        "color_grid": bool(args.color_grid),
        "color_cols_selected": color_cols,
        "color_grid_cols_per_page": int(args.color_grid_cols_per_page),
        "color_grid_fit_quantile": float(args.color_grid_fit_quantile),
        "color_grid_fit_method": str(args.color_grid_fit_method),
        "explained_variance_ratio": explained,
        "explained_variance_ratio_sum": float(np.sum(bundle.pca.explained_variance_ratio_)),
        "render_mode": args.render_mode,
        "hdbscan": bool(args.hdbscan),
        "hdbscan_min_cluster_size": int(args.hdbscan_min_cluster_size),
        "hdbscan_min_samples": (
            int(args.hdbscan_min_samples) if args.hdbscan_min_samples is not None else None
        ),
        "hdbscan_max_points": int(args.hdbscan_max_points),
        "hdbscan_points_used": int(hdbscan_points_used),
        "hdbscan_clusters": int(hdbscan_clusters),
        "hdbscan_noise_points": int(hdbscan_noise),
        "kmeans": bool(args.kmeans),
        "kmeans_k": int(args.kmeans_k),
        "kmeans_clusters": int(kmeans_clusters),
        "hist_bins_2d": bins2d,
        "hist_bins_3d": bins3d,
        "pc_ranges": {
            "pc1": [p1_lo, p1_hi],
            "pc2": [p2_lo, p2_hi],
            "pc3": [p3_lo, p3_hi],
        },
        "source_stats": {
            "n_days_with_sources": int(len(files_by_date)),
            "requested_days": [d.isoformat() for d in _daterange(_parse_date(args.date_from), _parse_date(args.date_to))],
            "rows_projected_by_date": dict(sorted(rows_by_date.items())),
            "files_by_date": dict(sorted(files_by_date.items())),
            "sources_sample": sources[:200],
        },
        "timing_sec": {
            "discover": float(t_discover1 - t_discover0),
            "fit_sample_read": float(t_fit_sample1 - t_fit_sample0),
            "fit_pca": float(t_fit1 - t_fit0),
            "project": float(t_project1 - t_project0),
            "render_and_write": float(t_render1 - t_project1),
            "total": float(t_render1 - t0),
        },
        "artifacts": {
            "model_joblib": str(model_path),
            "metadata_json": str(meta_path),
            "loadings_wide_parquet": str(loadings_wide_path),
            "loadings_long_parquet": str(loadings_long_path),
            "loadings_top_json": str(loadings_top_json),
            "loadings_table_png": str(loadings_table_png),
            "loadings_table_svg": str(loadings_table_svg),
            "loadings_table_tex": str(loadings_table_tex),
            "contrib_bars_png": str(contrib_bars_png),
            "contrib_bars_svg": str(contrib_bars_svg),
            "projection_manifest_json": str(projection_manifest_path),
            "heatmap_png": str(heatmap_png) if args.render_mode in {"heatmap", "both"} else "",
            "voxel_parquet": str(voxels_parquet) if args.render_mode in {"heatmap", "both"} else "",
            "hist_npz": str(hist_npz) if args.render_mode in {"heatmap", "both"} else "",
            "point_sample_parquet": str(points_parquet) if args.render_mode in {"points", "both"} else "",
            "point_sample_png": str(scatter_png) if args.render_mode in {"points", "both"} else "",
            "hdbscan_parquet": str(hdbscan_parquet) if bool(args.hdbscan) and len(point_sample) else "",
            "hdbscan_png": str(hdbscan_png) if bool(args.hdbscan) and len(point_sample) else "",
            "kmeans_parquet": str(kmeans_parquet) if bool(args.kmeans) and len(point_sample) else "",
            "kmeans_png": str(kmeans_png) if bool(args.kmeans) and len(point_sample) else "",
            "color_grid_dir": str(color_grid_dir) if len(color_grid_paths) else "",
            "color_grid_pngs": color_grid_paths,
        },
    }
    _save_json(meta, meta_path)
    if args.verbose:
        elapsed = max(1e-9, time.time() - t0)
        rate = (project_rows / elapsed) if project_rows > 0 else 0.0
        print(f"[done] rows={project_rows} elapsed_s={elapsed:.1f} rows_per_s={rate:.1f}")

    print(f"[OK] model -> {model_path}")
    print(f"[OK] loadings(wide) -> {loadings_wide_path}")
    print(f"[OK] loadings(long) -> {loadings_long_path}")
    print(f"[OK] top contributors -> {loadings_top_json}")
    print(f"[OK] top contributors table -> {loadings_table_png}")
    print(f"[OK] top contributors table svg -> {loadings_table_svg}")
    print(f"[OK] top contributors table tex -> {loadings_table_tex}")
    print(f"[OK] contribution bars -> {contrib_bars_png}")
    print(f"[OK] contribution bars svg -> {contrib_bars_svg}")
    print(f"[OK] meta -> {meta_path}")
    if args.write_projections:
        print(f"[OK] projections manifest -> {projection_manifest_path}")
    if args.render_mode in {"heatmap", "both"}:
        print(f"[OK] heatmap -> {heatmap_png}")
        print(f"[OK] voxels -> {voxels_parquet}")
    if args.render_mode in {"points", "both"} and len(point_sample):
        print(f"[OK] point sample -> {points_parquet}")
        print(f"[OK] point plot -> {scatter_png}")
    if bool(args.hdbscan) and len(point_sample):
        print(f"[OK] hdbscan parquet -> {hdbscan_parquet}")
        print(f"[OK] hdbscan plot -> {hdbscan_png}")
    if bool(args.kmeans) and len(point_sample):
        print(f"[OK] kmeans parquet -> {kmeans_parquet}")
        print(f"[OK] kmeans plot -> {kmeans_png}")
    if len(color_grid_paths):
        print(f"[OK] color grid -> {color_grid_dir}")
