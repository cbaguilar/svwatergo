"""Audio event dataset builder (site-agnostic)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from python.analytics.audio_datasets.common import (
    BLUEROCK_WYZE_CAMERAS,
    PRYORFARM_WYZE_CAMERAS,
    SANTATERESA_WYZE_CAMERAS,
    SourceDay,
    _import_ml_audio_mel,
    _import_window_features_pipeline,
    _parse_bool_text,
    _safe_name,
    _resolve_paths,
    _parse_rpi_end_ts,
    _run,
    _build_rpi_stage,
    _site_default_wyze_cameras,
    _canonical_wyze_camera,
    _canonical_audio_source,
    _convert_wyze_day,
    _build_wyze_stage,
    _segment_source_day,
    _read_plc_day,
    _window_features_for_segments,
    _ts_ns,
    _step_hold_true_and_known_s,
    _label_segments_with_plc_overlap,
    _attach_event_windows,
    _stable_group_sort_key,
    _split_assign_source_day_event,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build site audio event dataset: convert/segment WAVs, join PLC interval features, "
            "label event classes, generate mel spectrograms, and emit train/test/val splits."
        )
    )
    p.add_argument("--site", default="bluerock", help="Site label (e.g. bluerock, santateresa, pryorfarm)")
    p.add_argument("--raw-root", default="/mnt/d/datasets/svwatergo/raw", help="Root with plc/, rpi_audio/, wyze_dump/")
    p.add_argument("--out-root", default="/mnt/d/datasets/svwatergo/derived", help="Output root")
    p.add_argument("--plc-root", default="", help="PLC root (default: <raw-root>/plc)")
    p.add_argument("--plc-fallback-root", default="", help="Optional fallback PLC root")
    p.add_argument("--rpi-root", default="", help="RPI WAV root (default: <raw-root>/rpi_audio/<site>)")
    p.add_argument("--wyze-root", default="", help="Wyze root (default: <raw-root>/wyze_dump)")
    p.add_argument("--include-rpi", action="store_true", help="Include RPI audio source")
    p.add_argument("--include-wyze", action="store_true", help="Include Wyze sources")
    p.add_argument("--wyze-camera", action="append", default=[], help="Limit to specific Wyze camera name (repeatable)")
    p.add_argument("--date", action="append", default=[], help="Limit to YYYY-MM-DD (repeatable)")

    p.add_argument("--sample-rate", type=int, default=16000)
    p.add_argument("--window-seconds", type=float, default=10.0)
    p.add_argument("--stride-seconds", type=float, default=10.0)
    p.add_argument("--max-event-gap-seconds", type=float, default=60.0, help="Max gap to merge adjacent same-class segments into one event window")
    p.add_argument(
        "--max-event-window-seconds",
        type=float,
        default=200.0,
        help="Max duration of a single event window before forcing a new split group (<=0 disables cap)",
    )
    p.add_argument("--max-gap-stale-s", type=float, default=300.0)
    p.add_argument("--wyze-min-size-bytes", type=int, default=4096)
    p.add_argument("--wyze-convert-workers", type=int, default=4, help="Parallel workers for Wyze day conversion")

    p.add_argument("--split-seed", type=int, default=1337)
    p.add_argument("--train-ratio", type=float, default=0.70)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument("--val-ratio", type=float, default=0.15)

    p.add_argument("--mel-n-fft", type=int, default=1024)
    p.add_argument("--mel-win-length", type=int, default=1024)
    p.add_argument("--mel-hop-length", type=int, default=256)
    p.add_argument("--mel-n-mels", type=int, default=64)
    p.add_argument("--mel-fmin", type=float, default=20.0)
    p.add_argument("--mel-fmax", type=float, default=8000.0)
    p.add_argument("--mel-power", type=float, default=2.0)
    p.add_argument("--mel-log-eps", type=float, default=1e-10)
    p.add_argument(
        "--mel-normalization",
        default="legacy",
        choices=["legacy", "none", "log_db", "log10", "log1p_zscore", "log10_median_sub"],
        help="Mel normalization mode (legacy preserves prior behavior)",
    )
    p.add_argument("--mel-dtype", choices=["float16", "float32"], default="float32")
    p.add_argument("--mel-shard-size", type=int, default=1024)

    p.add_argument(
        "--skip-existing",
        dest="skip_existing",
        action="store_true",
        default=True,
        help="Skip converting/rewriting outputs that already exist (default: enabled)",
    )
    p.add_argument(
        "--no-skip-existing",
        dest="skip_existing",
        action="store_false",
        help="Disable skip-existing behavior",
    )
    p.add_argument("--skip-wyze-conversion", action="store_true", help="Assume Wyze WAV conversion manifests already exist")
    p.add_argument(
        "--resplit-only",
        nargs="?",
        const=True,
        default=False,
        type=_parse_bool_text,
        help="Reuse existing samples parquet and only recompute event windows + train/test/val split (optionally pass yes/no)",
    )
    p.add_argument(
        "--resplit-samples-parquet",
        default="",
        help="Optional input samples parquet for --resplit-only (default: output samples parquet path)",
    )
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()

def _build_stats(df: pd.DataFrame) -> Dict[str, Any]:
    stats: Dict[str, Any] = {}
    stats["n_rows"] = int(len(df))
    stats["n_sources"] = int(df["audio_source"].nunique()) if "audio_source" in df.columns else 0
    stats["n_days"] = int(df["day_utc"].nunique()) if "day_utc" in df.columns else 0

    by_class = (
        df.groupby(["split", "primary_class"], dropna=False)
        .size()
        .reset_index(name="n_samples")
        .sort_values(["split", "n_samples"], ascending=[True, False])
    )
    stats["by_split_class"] = by_class.to_dict(orient="records")

    by_source = (
        df.groupby(["split", "audio_source"], dropna=False)
        .size()
        .reset_index(name="n_samples")
        .sort_values(["split", "n_samples"], ascending=[True, False])
    )
    stats["by_split_source"] = by_source.to_dict(orient="records")

    return stats

def _write_outputs(
    *,
    samples: pd.DataFrame,
    out_dataset_root: Path,
    args: argparse.Namespace,
    site: str,
    missing_mels: int,
    mode: str,
) -> None:
    out_dataset_root.mkdir(parents=True, exist_ok=True)
    samples_path = out_dataset_root / "samples.parquet"
    split_manifest_path = out_dataset_root / "split_manifest.parquet"
    stats_path = out_dataset_root / "class_stats.json"
    report_path = out_dataset_root / "build_report.json"

    samples.to_parquet(samples_path, index=False)

    split_cols = [
        "sample_id",
        "site",
        "audio_source",
        "camera",
        "day_utc",
        "segment_start_ts_utc",
        "segment_end_ts_utc",
        "primary_class",
        "event_window_id",
        "split_group_id",
        "split",
        "split_seed",
    ]
    split_manifest = samples[[c for c in split_cols if c in samples.columns]].copy()
    split_manifest.to_parquet(split_manifest_path, index=False)

    stats = _build_stats(samples)
    stats_path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report = {
        "site": site,
        "window_seconds": float(args.window_seconds),
        "stride_seconds": float(args.stride_seconds),
        "sample_rate": int(args.sample_rate),
        "wyze_min_size_bytes": int(args.wyze_min_size_bytes),
        "n_sources": int(samples["audio_source"].nunique()),
        "n_days": int(samples["day_utc"].nunique()),
        "n_samples": int(len(samples)),
        "n_missing_mels": int(missing_mels),
        "build_mode": str(mode),
        "outputs": {
            "samples_parquet": str(samples_path),
            "split_manifest_parquet": str(split_manifest_path),
            "class_stats_json": str(stats_path),
        },
        "mel_config": {
            "sample_rate": int(args.sample_rate),
            "n_fft": int(args.mel_n_fft),
            "win_length": int(args.mel_win_length),
            "hop_length": int(args.mel_hop_length),
            "n_mels": int(args.mel_n_mels),
            "fmin": float(args.mel_fmin),
            "fmax": float(args.mel_fmax),
            "power": float(args.mel_power),
            "log_eps": float(args.mel_log_eps),
            "mel_normalization": str(args.mel_normalization),
            "dtype": str(args.mel_dtype),
        },
        "split": {
            "seed": int(args.split_seed),
            "train_ratio": float(args.train_ratio),
            "test_ratio": float(args.test_ratio),
            "val_ratio": float(args.val_ratio),
            "max_event_gap_seconds": float(args.max_event_gap_seconds),
            "max_event_window_seconds": float(args.max_event_window_seconds),
            "actual": {
                k: float(v)
                for k, v in (
                    samples["split"].value_counts(normalize=True).sort_index().to_dict().items()
                )
            },
        },
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"[ok] wrote {samples_path} rows={len(samples)}", flush=True)
    print(f"[ok] wrote {split_manifest_path}", flush=True)
    print(f"[ok] wrote {stats_path}", flush=True)
    print(f"[ok] wrote {report_path}", flush=True)

def main() -> None:
    args = parse_args()
    site = str(args.site).strip().lower()
    paths = _resolve_paths(args)
    resplit_only = bool(args.resplit_only)

    include_rpi = bool(args.include_rpi)
    include_wyze = bool(args.include_wyze)
    if not include_rpi and not include_wyze:
        include_rpi = True
        include_wyze = True

    date_filter = set(args.date) if args.date else None
    camera_filter = set(args.wyze_camera) if args.wyze_camera else None

    if abs(float(args.train_ratio) + float(args.test_ratio) + float(args.val_ratio) - 1.0) > 1e-6:
        raise SystemExit("--train-ratio + --test-ratio + --val-ratio must equal 1.0")

    repo_root = Path(__file__).resolve().parents[2]
    out_root = paths["out_root"]
    out_dataset_root = out_root / "dataset=audio_event_dataset" / f"site={site}" / f"window_s={int(args.window_seconds)}"

    if resplit_only:
        samples_in = Path(args.resplit_samples_parquet) if str(args.resplit_samples_parquet).strip() else (out_dataset_root / "samples.parquet")
        if not samples_in.exists():
            raise SystemExit(f"--resplit-only input missing: {samples_in}")
        if args.dry_run:
            print(f"[dry-run] would resplit from {samples_in}", flush=True)
            return
        samples = pd.read_parquet(samples_in)
        if samples.empty:
            raise SystemExit(f"--resplit-only input empty: {samples_in}")
        if "site" not in samples.columns:
            samples["site"] = site
        required_cols = [
            "site",
            "audio_source",
            "day_utc",
            "primary_class",
            "segment_start_ts_utc",
            "segment_end_ts_utc",
            "sample_id",
        ]
        missing = [c for c in required_cols if c not in samples.columns]
        if missing:
            raise SystemExit(f"--resplit-only missing required columns: {', '.join(missing)}")

        samples = _attach_event_windows(
            samples,
            max_gap_seconds=float(args.max_event_gap_seconds),
            max_window_seconds=float(args.max_event_window_seconds),
        )
        samples = _split_assign_source_day_event(
            samples,
            seed=int(args.split_seed),
            train_ratio=float(args.train_ratio),
            test_ratio=float(args.test_ratio),
            val_ratio=float(args.val_ratio),
        )
        missing_mels = 0
        if "mel_shard_path" in samples.columns:
            missing_mels = int(samples["mel_shard_path"].isna().sum())
        _write_outputs(
            samples=samples,
            out_dataset_root=out_dataset_root,
            args=args,
            site=site,
            missing_mels=missing_mels,
            mode="resplit_only",
        )
        return

    MelSegmentsConfig, generate_mel_segments = _import_ml_audio_mel()
    generate_window_features_for_intervals_df = _import_window_features_pipeline()

    source_days: List[SourceDay] = []
    if include_rpi:
        source_days.extend(
            _build_rpi_stage(
                site=site,
                rpi_root=paths["rpi_root"],
                out_root=out_root,
                date_filter=date_filter,
                dry_run=bool(args.dry_run),
            )
        )
    if include_wyze:
        source_days.extend(
            _build_wyze_stage(
                repo_root=repo_root,
                site=site,
                wyze_root=paths["wyze_root"],
                out_root=out_root,
                sample_rate=int(args.sample_rate),
                min_size_bytes=int(args.wyze_min_size_bytes),
                date_filter=date_filter,
                camera_filter=camera_filter,
                skip_existing=bool(args.skip_existing),
                skip_conversion=bool(args.skip_wyze_conversion),
                convert_workers=int(args.wyze_convert_workers),
                dry_run=bool(args.dry_run),
            )
        )

    if not source_days:
        raise SystemExit("No source/day inputs found.")

    seg_rows: List[pd.DataFrame] = []
    for sd in sorted(source_days, key=lambda x: (x.audio_source, x.day)):
        seg_manifest = _segment_source_day(
            repo_root=repo_root,
            sd=sd,
            out_root=out_root,
            site=site,
            window_seconds=float(args.window_seconds),
            stride_seconds=float(args.stride_seconds),
            skip_existing=bool(args.skip_existing),
            dry_run=bool(args.dry_run),
        )
        if args.dry_run:
            continue
        if not seg_manifest.exists():
            print(f"[skip] segment manifest missing: {seg_manifest}", flush=True)
            continue

        seg_df = pd.read_parquet(seg_manifest)
        if seg_df.empty:
            continue
        canonical_source = _canonical_audio_source(sd.site, sd.audio_source, sd.camera)
        canonical_camera = _canonical_wyze_camera(sd.site, sd.camera)
        seg_df["site"] = sd.site
        seg_df["audio_source"] = canonical_source
        seg_df["camera"] = sd.camera
        seg_df["camera_canonical"] = canonical_camera
        seg_df["day_utc"] = sd.day
        seg_rows.append(seg_df)

    if args.dry_run:
        print("[done] dry-run complete", flush=True)
        return

    if not seg_rows:
        raise SystemExit("No segments produced.")

    segments_df = pd.concat(seg_rows, ignore_index=True)
    segments_df["segment_start_ts_utc"] = pd.to_datetime(segments_df["segment_start_ts_utc"], utc=True, errors="coerce")
    segments_df["segment_end_ts_utc"] = pd.to_datetime(segments_df["segment_end_ts_utc"], utc=True, errors="coerce")
    segments_df = segments_df[segments_df["segment_start_ts_utc"].notna() & segments_df["segment_end_ts_utc"].notna()].copy()

    segments_df = segments_df.sort_values(["audio_source", "segment_start_ts_utc", "segment_path"]).reset_index(drop=True)
    segments_df["sample_id"] = [
        hashlib.sha1(f"{r.audio_source}|{r.segment_path}|{r.segment_start_ts_utc}|{r.segment_end_ts_utc}".encode("utf-8")).hexdigest()
        for r in segments_df.itertuples(index=False)
    ]

    # Mel generation for all valid segments
    mel_input_manifest = out_root / "intermediate" / "segments" / f"site={site}" / "segments_all.parquet"
    mel_input_manifest.parent.mkdir(parents=True, exist_ok=True)
    segments_df.to_parquet(mel_input_manifest, index=False)

    mel_out = out_root / "intermediate" / "mels" / f"site={site}" / f"window_s={int(args.window_seconds)}"
    mel_manifest = mel_out / "audio_mel_segments.parquet"
    if not (args.skip_existing and mel_manifest.exists()):
        cfg = MelSegmentsConfig(
            segments_root=out_root,
            segments_manifest=str(mel_input_manifest),
            out_dir=mel_out,
            site=site,
            sample_rate=int(args.sample_rate),
            target_seconds=float(args.window_seconds),
            shard_size=int(args.mel_shard_size),
            partition_by="utc_day",
            skip_existing_shards=bool(args.skip_existing),
            n_fft=int(args.mel_n_fft),
            win_length=int(args.mel_win_length),
            hop_length=int(args.mel_hop_length),
            n_mels=int(args.mel_n_mels),
            fmin=float(args.mel_fmin),
            fmax=float(args.mel_fmax),
            power=float(args.mel_power),
            log_eps=float(args.mel_log_eps),
            mel_normalization=str(args.mel_normalization),
            dtype=str(args.mel_dtype),
        )
        generate_mel_segments(cfg)

    if not mel_manifest.exists():
        raise SystemExit(f"Mel manifest missing: {mel_manifest}")

    mel_df = pd.read_parquet(mel_manifest)
    mel_df["segment_start_ts_utc"] = pd.to_datetime(mel_df["segment_start_ts_utc"], utc=True, errors="coerce")
    mel_df["segment_end_ts_utc"] = pd.to_datetime(mel_df["segment_end_ts_utc"], utc=True, errors="coerce")

    merged = segments_df.merge(
        mel_df[
            [
                "segment_path",
                "segment_start_ts_utc",
                "segment_end_ts_utc",
                "mel_shard_path",
                "mel_shard_relpath",
                "mel_shard_local_index",
                "mel_n_mels",
                "mel_n_frames",
                "mel_dtype",
            ]
        ],
        on=["segment_path", "segment_start_ts_utc", "segment_end_ts_utc"],
        how="left",
    )

    merged["has_mel"] = merged["mel_shard_path"].notna()
    missing_mels = int((~merged["has_mel"]).sum())
    if missing_mels > 0:
        raise SystemExit(f"Missing mel outputs for {missing_mels} segments.")

    # PLC interval features + labeling
    plc_roots = [paths["plc_root"]]
    if paths["plc_fallback_root"] not in plc_roots:
        plc_roots.append(paths["plc_fallback_root"])

    out_rows: List[pd.DataFrame] = []
    for day, day_df in merged.groupby("day_utc", sort=True):
        feat_df = _window_features_for_segments(
            generate_window_features_for_intervals_df=generate_window_features_for_intervals_df,
            plc_roots=plc_roots,
            site=site,
            day=str(day),
            seg_df=day_df,
            max_gap_stale_s=float(args.max_gap_stale_s),
        )
        if feat_df is None:
            continue

        feat_df = feat_df.reset_index(drop=True)
        left = day_df.reset_index(drop=True)
        overlap_cols = set(left.columns).intersection(set(feat_df.columns))
        if overlap_cols:
            feat_df = feat_df.rename(columns={c: f"plc_{c}" for c in overlap_cols})

        joined = pd.concat([left, feat_df], axis=1)

        plc_day_df = _read_plc_day(plc_roots, site=site, day=str(day))
        if plc_day_df is None:
            continue
        labeled = _label_segments_with_plc_overlap(plc_df=plc_day_df, seg_df=joined)
        out_rows.append(labeled)

    if not out_rows:
        raise SystemExit("No rows after PLC join/labeling.")

    samples = pd.concat(out_rows, ignore_index=True)
    samples = _attach_event_windows(
        samples,
        max_gap_seconds=float(args.max_event_gap_seconds),
        max_window_seconds=float(args.max_event_window_seconds),
    )
    samples = _split_assign_source_day_event(
        samples,
        seed=int(args.split_seed),
        train_ratio=float(args.train_ratio),
        test_ratio=float(args.test_ratio),
        val_ratio=float(args.val_ratio),
    )

    _write_outputs(
        samples=samples,
        out_dataset_root=out_dataset_root,
        args=args,
        site=site,
        missing_mels=missing_mels,
        mode="full_build",
    )
