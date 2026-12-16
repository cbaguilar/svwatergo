"""Shared audio dataset builder utilities (sources, segments, PLC labels, splits)."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


BLUEROCK_WYZE_CAMERAS = ["Bluerock_Cam_1", "Bluerock_Cam_2", "camera_5"]

PRYORFARM_WYZE_CAMERAS = [
    "Pryor_Farms_1",
    "Pryor_Farms_1_inside_near_door_",
    "Pryor_Farms_3_behind_ro_",
]

SANTATERESA_WYZE_CAMERAS = [
    "Santa_Teresa_Cam_1",
    "Santa_Teresa_Outside",
]

class SourceDay:
    site: str
    audio_source: str
    camera: str
    day: str
    wav_root: Path

def _import_ml_audio_mel():
    try:
        from python.ml.features.audio_mel import MelSegmentsConfig, generate_mel_segments  # type: ignore

        return MelSegmentsConfig, generate_mel_segments
    except Exception:
        repo_root = Path(__file__).resolve().parents[2]
        repo_root_str = str(repo_root)
        if repo_root_str not in sys.path:
            sys.path.insert(0, repo_root_str)
        from python.ml.features.audio_mel import MelSegmentsConfig, generate_mel_segments  # type: ignore

        return MelSegmentsConfig, generate_mel_segments

def _import_window_features_pipeline():
    try:
        from python.analytics.window_features.pipeline import generate_window_features_for_intervals_df  # type: ignore

        return generate_window_features_for_intervals_df
    except Exception:
        repo_root = Path(__file__).resolve().parents[2]
        repo_root_str = str(repo_root)
        if repo_root_str not in sys.path:
            sys.path.insert(0, repo_root_str)
        from python.analytics.window_features.pipeline import generate_window_features_for_intervals_df  # type: ignore

        return generate_window_features_for_intervals_df

def _parse_bool_text(v: Optional[str]) -> bool:
    if v is None:
        return True
    s = str(v).strip().lower()
    if s in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v!r}")

def _safe_name(s: str) -> str:
    out = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s).strip())
    while "__" in out:
        out = out.replace("__", "_")
    out = out.strip("_")
    return out or "unknown"

def _resolve_paths(args: argparse.Namespace) -> Dict[str, Path]:
    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    plc_root = Path(args.plc_root) if args.plc_root else (raw_root / "plc")
    plc_fallback_root = Path(args.plc_fallback_root) if args.plc_fallback_root else (raw_root / "s3_data")
    rpi_root = Path(args.rpi_root) if args.rpi_root else (raw_root / "rpi_audio" / args.site)
    wyze_root = Path(args.wyze_root) if args.wyze_root else (raw_root / "wyze_dump")
    return {
        "raw_root": raw_root,
        "out_root": out_root,
        "plc_root": plc_root,
        "plc_fallback_root": plc_fallback_root,
        "rpi_root": rpi_root,
        "wyze_root": wyze_root,
    }

def _parse_rpi_end_ts(path: Path) -> Optional[pd.Timestamp]:
    name = path.name
    if not name.endswith(".wav"):
        return None
    try:
        stem = name[: -len(".wav")]
        token = stem.rsplit("_", 1)[-1]
        epoch = float(token)
        return pd.to_datetime(epoch, unit="s", utc=True)
    except Exception:
        return None

def _run(cmd: List[str], *, dry_run: bool) -> None:
    if dry_run:
        print("[plan] " + " ".join(cmd), flush=True)
        return
    print("[run] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

def _build_rpi_stage(
    *,
    site: str,
    rpi_root: Path,
    out_root: Path,
    date_filter: Optional[set[str]],
    dry_run: bool,
) -> List[SourceDay]:
    if not rpi_root.exists():
        print(f"[skip] rpi root missing: {rpi_root}", flush=True)
        return []

    by_day: Dict[str, List[Path]] = {}
    for wav in sorted(rpi_root.glob("*.wav")):
        end_ts = _parse_rpi_end_ts(wav)
        if end_ts is None:
            continue
        day = end_ts.tz_convert("UTC").strftime("%Y-%m-%d")
        if date_filter and day not in date_filter:
            continue
        by_day.setdefault(day, []).append(wav)

    out: List[SourceDay] = []
    for day, paths in sorted(by_day.items()):
        stage = out_root / "intermediate" / "rpi_staging" / f"site={site}" / "source=rpi_audio" / f"date={day}"
        if not dry_run:
            stage.mkdir(parents=True, exist_ok=True)
            for src in paths:
                dst = stage / src.name
                if not dst.exists():
                    dst.symlink_to(src)
        out.append(SourceDay(site=site, audio_source="rpi_audio", camera="rpi_audio", day=day, wav_root=stage))
    return out

def _site_default_wyze_cameras(site: str) -> List[str]:
    site_l = site.strip().lower()
    if site_l == "bluerock":
        return BLUEROCK_WYZE_CAMERAS[:]
    if site_l == "pryorfarm":
        return PRYORFARM_WYZE_CAMERAS[:]
    if site_l == "santateresa":
        return SANTATERESA_WYZE_CAMERAS[:]
    return []

def _canonical_wyze_camera(site: str, camera: str) -> str:
    site_l = str(site).strip().lower()
    aliases = WYZE_CAMERA_ALIAS_BY_SITE.get(site_l, {})
    return str(aliases.get(str(camera), str(camera)))

def _canonical_audio_source(site: str, audio_source: str, camera: str) -> str:
    src = str(audio_source)
    if src.startswith("wyze_"):
        cam = _canonical_wyze_camera(site, camera)
        return f"wyze_{_safe_name(cam)}"
    return src

def _convert_wyze_day(
    *,
    repo_root: Path,
    day_root: Path,
    out_dir: Path,
    site: str,
    camera: str,
    sample_rate: int,
    min_size_bytes: int,
    skip_existing: bool,
    dry_run: bool,
) -> None:
    cmd = [
        sys.executable,
        str(repo_root / "python" / "analytics" / "wyze_webm_to_wav.py"),
        "--local-root",
        str(day_root),
        "--out-dir",
        str(out_dir),
        "--site",
        site,
        "--camera",
        camera,
        "--timestamp-kind",
        "start",
        "--sample-rate",
        str(int(sample_rate)),
        "--channels",
        "1",
        "--partition-by",
        "none",
        "--min-size-bytes",
        str(int(min_size_bytes)),
    ]
    if skip_existing:
        cmd.append("--skip-existing")
    _run(cmd, dry_run=dry_run)

def _build_wyze_stage(
    *,
    repo_root: Path,
    site: str,
    wyze_root: Path,
    out_root: Path,
    sample_rate: int,
    min_size_bytes: int,
    date_filter: Optional[set[str]],
    camera_filter: Optional[set[str]],
    skip_existing: bool,
    skip_conversion: bool,
    convert_workers: int,
    dry_run: bool,
) -> List[SourceDay]:
    if not wyze_root.exists():
        print(f"[skip] wyze root missing: {wyze_root}", flush=True)
        return []

    selected = camera_filter if camera_filter else set(_site_default_wyze_cameras(site))
    if not selected:
        # fallback to all camera=* folders if no configured list
        selected = {p.name.split("=", 1)[1] for p in wyze_root.glob("camera=*") if p.is_dir()}

    out: List[SourceDay] = []
    pending_jobs: List[Tuple[str, str, str, Path, Path]] = []
    for camera in sorted(selected):
        cam_dir = wyze_root / f"camera={camera}"
        if not cam_dir.exists():
            print(f"[skip] wyze camera dir missing: {cam_dir}", flush=True)
            continue
        src_name = f"wyze_{_safe_name(camera)}"
        for day_dir in sorted(cam_dir.glob("date=*")):
            if not day_dir.is_dir():
                continue
            day = day_dir.name.split("=", 1)[1]
            if date_filter and day not in date_filter:
                continue
            wav_out = out_root / "intermediate" / "wyze_wav" / f"site={site}" / f"source={src_name}" / f"date={day}"
            manifest = wav_out / "wyze_webm_wav_manifest.parquet"
            if skip_conversion:
                if not manifest.exists():
                    print(f"[skip] expected wyze manifest missing with --skip-wyze-conversion: {manifest}", flush=True)
                    continue
                out.append(SourceDay(site=site, audio_source=src_name, camera=camera, day=day, wav_root=wav_out))
            else:
                pending_jobs.append((src_name, camera, day, day_dir, wav_out))

    if pending_jobs:
        workers = max(1, int(convert_workers))
        if workers == 1:
            for src_name, camera, day, day_dir, wav_out in pending_jobs:
                _convert_wyze_day(
                    repo_root=repo_root,
                    day_root=day_dir,
                    out_dir=wav_out,
                    site=site,
                    camera=camera,
                    sample_rate=sample_rate,
                    min_size_bytes=min_size_bytes,
                    skip_existing=skip_existing,
                    dry_run=dry_run,
                )
                out.append(SourceDay(site=site, audio_source=src_name, camera=camera, day=day, wav_root=wav_out))
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                fut_map = {
                    ex.submit(
                        _convert_wyze_day,
                        repo_root=repo_root,
                        day_root=day_dir,
                        out_dir=wav_out,
                        site=site,
                        camera=camera,
                        sample_rate=sample_rate,
                        min_size_bytes=min_size_bytes,
                        skip_existing=skip_existing,
                        dry_run=dry_run,
                    ): (src_name, camera, day, wav_out)
                    for (src_name, camera, day, day_dir, wav_out) in pending_jobs
                }
                for fut in as_completed(fut_map):
                    src_name, camera, day, wav_out = fut_map[fut]
                    fut.result()
                    out.append(SourceDay(site=site, audio_source=src_name, camera=camera, day=day, wav_root=wav_out))
    return sorted(out, key=lambda x: (x.audio_source, x.day))

def _segment_source_day(
    *,
    repo_root: Path,
    sd: SourceDay,
    out_root: Path,
    site: str,
    window_seconds: float,
    stride_seconds: float,
    skip_existing: bool,
    dry_run: bool,
) -> Path:
    seg_out = out_root / "intermediate" / "segments" / f"site={site}" / f"source={sd.audio_source}" / f"date={sd.day}"
    cmd = [
        sys.executable,
        str(repo_root / "python" / "analytics" / "audio_segment_local.py"),
        "--local-root",
        str(sd.wav_root),
        "--out-dir",
        str(seg_out),
        "--site",
        site,
        "--segment-seconds",
        str(float(window_seconds)),
        "--stride-seconds",
        str(float(stride_seconds)),
        "--partition-by",
        "none",
        "--min-tail-seconds",
        "0.01",
    ]
    if skip_existing:
        cmd.append("--skip-existing")
    _run(cmd, dry_run=dry_run)
    return seg_out / "audio_segments.parquet"

def _read_plc_day(plc_roots: Sequence[Path], *, site: str, day: str) -> Optional[pd.DataFrame]:
    for root in plc_roots:
        cands = [
            root / f"site={site}" / f"date={day}" / "data.parquet",
            root / site / day / "data.parquet",
        ]
        for p in cands:
            if p.exists():
                return pd.read_parquet(p)
    return None

def _window_features_for_segments(
    *,
    generate_window_features_for_intervals_df,
    plc_roots: Sequence[Path],
    site: str,
    day: str,
    seg_df: pd.DataFrame,
    max_gap_stale_s: float,
) -> Optional[pd.DataFrame]:
    plc_df = _read_plc_day(plc_roots, site=site, day=day)
    if plc_df is None:
        print(f"[skip] missing plc day parquet site={site} day={day}", flush=True)
        return None
    feat, _meta, _report = generate_window_features_for_intervals_df(
        site=site,
        day=day,
        df=plc_df,
        interval_start=seg_df["segment_start_ts_utc"],
        interval_end=seg_df["segment_end_ts_utc"],
        source="local",
        timestamp_col=None,
        max_gap_stale_s=float(max_gap_stale_s),
    )
    return feat

def _ts_ns(series: pd.Series) -> np.ndarray:
    return pd.to_datetime(series, utc=True, errors="coerce").astype("int64", copy=False).to_numpy()

def _step_hold_true_and_known_s(
    *,
    ts_ns: np.ndarray,
    vals: np.ndarray,
    w0_ns: int,
    w1_ns: int,
    true_fn,
) -> Tuple[float, float]:
    if w1_ns <= w0_ns:
        return 0.0, 0.0

    i0 = int(np.searchsorted(ts_ns, w0_ns, side="left"))
    i1 = int(np.searchsorted(ts_ns, w1_ns, side="left"))

    cur_t = w0_ns
    cur_v: Optional[float] = None
    if i0 > 0:
        pv = vals[i0 - 1]
        cur_v = float(pv) if np.isfinite(pv) else None

    true_ns = 0
    known_ns = 0

    for j in range(i0, i1):
        t = int(ts_ns[j])
        if t > w1_ns:
            t = w1_ns
        if t > cur_t:
            dt = t - cur_t
            if cur_v is not None:
                known_ns += dt
                if true_fn(cur_v):
                    true_ns += dt
            cur_t = t
        if cur_t >= w1_ns:
            break
        vj = vals[j]
        cur_v = float(vj) if np.isfinite(vj) else None

    if cur_t < w1_ns:
        dt = w1_ns - cur_t
        if cur_v is not None:
            known_ns += dt
            if true_fn(cur_v):
                true_ns += dt

    return float(true_ns) / 1e9, float(known_ns) / 1e9

def _label_segments_with_plc_overlap(
    *,
    plc_df: pd.DataFrame,
    seg_df: pd.DataFrame,
) -> pd.DataFrame:
    def _compose_prod_deliv_class(*, has_prod: bool, has_del: bool) -> str:
        prod = "producing" if bool(has_prod) else "not_producing"
        dele = "delivering" if bool(has_del) else "not_delivering"
        return f"{prod}|{dele}"

    if plc_df.empty:
        out = seg_df.copy()
        out["overlap_s_producing"] = 0.0
        out["overlap_s_delivering"] = 0.0
        out["overlap_s_flushing"] = 0.0
        out["overlap_s_quiet"] = 0.0
        out["quiet_full"] = False
        out["primary_class"] = "not_producing|not_delivering"
        out["states_seen"] = "unknown"
        out["is_transition_segment"] = False
        out["transition_count"] = 0
        return out

    plc = plc_df.copy()
    plc["plctime"] = pd.to_datetime(plc["plctime"], utc=True, errors="coerce")
    plc = plc[plc["plctime"].notna()].sort_values("plctime")

    ts_ns = plc["plctime"].astype("int64", copy=False).to_numpy()
    ro_vals = pd.to_numeric(plc.get("ropumprun", pd.Series(np.nan, index=plc.index)), errors="coerce").to_numpy(dtype=float)
    de_vals = pd.to_numeric(plc.get("deliveryrun", pd.Series(np.nan, index=plc.index)), errors="coerce").to_numpy(dtype=float)
    st_vals = pd.to_numeric(plc.get("state", pd.Series(np.nan, index=plc.index)), errors="coerce").to_numpy(dtype=float)

    out = seg_df.copy()
    starts_ns = _ts_ns(out["segment_start_ts_utc"])
    ends_ns = _ts_ns(out["segment_end_ts_utc"])

    cls: List[str] = []
    overlap_prod: List[float] = []
    overlap_del: List[float] = []
    overlap_flush: List[float] = []
    overlap_quiet: List[float] = []
    quiet_fulls: List[bool] = []
    states_seen: List[str] = []
    transitions: List[int] = []

    for w0_ns, w1_ns in zip(starts_ns, ends_ns):
        if not np.isfinite(w0_ns) or not np.isfinite(w1_ns) or int(w1_ns) <= int(w0_ns):
            overlap_prod.append(0.0)
            overlap_del.append(0.0)
            overlap_flush.append(0.0)
            overlap_quiet.append(0.0)
            quiet_fulls.append(False)
            cls.append("not_producing|not_delivering")
            states_seen.append("unknown")
            transitions.append(0)
            continue

        w0 = int(w0_ns)
        w1 = int(w1_ns)
        window_s = float(w1 - w0) / 1e9

        ro_on_s, ro_known_s = _step_hold_true_and_known_s(
            ts_ns=ts_ns,
            vals=ro_vals,
            w0_ns=w0,
            w1_ns=w1,
            true_fn=lambda v: v >= 0.5,
        )
        de_on_s, de_known_s = _step_hold_true_and_known_s(
            ts_ns=ts_ns,
            vals=de_vals,
            w0_ns=w0,
            w1_ns=w1,
            true_fn=lambda v: v >= 0.5,
        )
        fl_on_s, _fl_known_s = _step_hold_true_and_known_s(
            ts_ns=ts_ns,
            vals=st_vals,
            w0_ns=w0,
            w1_ns=w1,
            true_fn=lambda v: int(round(v)) in {4, 5},
        )

        quiet_full = (ro_known_s >= window_s and de_known_s >= window_s and ro_on_s <= 0.0 and de_on_s <= 0.0)

        has_prod = ro_on_s > 0.0
        has_del = de_on_s > 0.0
        has_flush = fl_on_s > 0.0

        label_4way = _compose_prod_deliv_class(has_prod=has_prod, has_del=has_del)

        seen = []
        if has_flush:
            seen.append("flushing")
        if has_del:
            seen.append("delivering")
        if has_prod:
            seen.append("producing")
        if quiet_full:
            seen.append("quiet")
        if not seen:
            seen.append("unknown")

        overlap_prod.append(float(ro_on_s))
        overlap_del.append(float(de_on_s))
        overlap_flush.append(float(fl_on_s))
        overlap_quiet.append(float(window_s if quiet_full else 0.0))
        quiet_fulls.append(bool(quiet_full))
        cls.append(label_4way)
        states_seen.append("|".join(seen))
        transitions.append(len(seen) - 1 if len(seen) > 1 else 0)

    out["overlap_s_producing"] = overlap_prod
    out["overlap_s_delivering"] = overlap_del
    out["overlap_s_flushing"] = overlap_flush
    out["overlap_s_quiet"] = overlap_quiet
    out["quiet_full"] = quiet_fulls
    out["primary_class"] = cls
    out["states_seen"] = states_seen
    out["is_transition_segment"] = [v > 0 for v in transitions]
    out["transition_count"] = transitions

    # prefer PLC transition count when available
    plc_state_trans_col = "state__transitions"
    if plc_state_trans_col in out.columns:
        out["transition_count"] = pd.to_numeric(out[plc_state_trans_col], errors="coerce").fillna(out["transition_count"]).astype(int)
        out["is_transition_segment"] = out["transition_count"] > 0

    # Canonical duty columns for downstream training labels.
    ro_duty_src = "ropumprun__duty" if "ropumprun__duty" in out.columns else ("plc_ropumprun__duty" if "plc_ropumprun__duty" in out.columns else "")
    de_duty_src = "deliveryrun__duty" if "deliveryrun__duty" in out.columns else ("plc_deliveryrun__duty" if "plc_deliveryrun__duty" in out.columns else "")
    if ro_duty_src:
        out["ropumprun_duty"] = pd.to_numeric(out[ro_duty_src], errors="coerce")
    if de_duty_src:
        out["deliveryrun_duty"] = pd.to_numeric(out[de_duty_src], errors="coerce")

    # Stable supervision aliases:
    # - all binary duty columns
    # - all flow time-weighted means
    # - all flow derivatives
    # - powermeter derivative
    for c in list(out.columns):
        if not isinstance(c, str):
            continue
        raw = c
        if raw.startswith("plc_"):
            raw = raw[4:]

        if raw.endswith("__duty"):
            base = raw[: -len("__duty")]
            alias = f"sup_{base}_duty"
            if alias not in out.columns:
                out[alias] = pd.to_numeric(out[c], errors="coerce")
            continue

        if raw.endswith("__mean_tw"):
            base = raw[: -len("__mean_tw")]
            base_l = base.lower()
            if ("flow" in base_l) or ("pressure" in base_l):
                alias = f"sup_{base}_mean_tw"
                if alias not in out.columns:
                    out[alias] = pd.to_numeric(out[c], errors="coerce")
            continue

        if raw.endswith("__d1"):
            base = raw[: -len("__d1")]
            base_l = base.lower()
            if ("flow" in base_l) or ("pressure" in base_l):
                alias = f"sup_{base}_d1"
                if alias not in out.columns:
                    out[alias] = pd.to_numeric(out[c], errors="coerce")
                continue
            if base_l == "powermeter":
                alias = "sup_powermeter_d1"
                if alias not in out.columns:
                    out[alias] = pd.to_numeric(out[c], errors="coerce")

    return out

def _attach_event_windows(
    df: pd.DataFrame,
    *,
    max_gap_seconds: float,
    max_window_seconds: float,
) -> pd.DataFrame:
    out = df.copy()
    out["segment_start_ts_utc"] = pd.to_datetime(out["segment_start_ts_utc"], utc=True, errors="coerce")
    out = out.sort_values(["audio_source", "day_utc", "segment_start_ts_utc", "sample_id"]).reset_index(drop=True)

    event_ids: List[str] = []
    last_key: Optional[Tuple[str, str]] = None
    last_class = ""
    last_end: Optional[pd.Timestamp] = None
    window_start: Optional[pd.Timestamp] = None
    idx = -1
    max_window_s = float(max_window_seconds)

    for row in out.itertuples(index=False):
        key = (str(row.audio_source), str(row.day_utc))
        klass = str(row.primary_class)
        start = pd.Timestamp(row.segment_start_ts_utc)
        end = pd.Timestamp(row.segment_end_ts_utc)

        new_window = False
        if key != last_key:
            new_window = True
        elif klass != last_class:
            new_window = True
        elif last_end is None:
            new_window = True
        else:
            gap_s = float((start - last_end).total_seconds())
            if gap_s > float(max_gap_seconds):
                new_window = True
            elif max_window_s > 0 and window_start is not None:
                window_duration_s = float((end - window_start).total_seconds())
                if window_duration_s > max_window_s:
                    new_window = True

        if new_window:
            idx += 1
            window_start = start

        event_ids.append(f"{row.site}/{row.day_utc}/{klass}/{idx:06d}")
        last_key = key
        last_class = klass
        last_end = end

    out["event_window_id"] = event_ids
    return out

def _stable_group_sort_key(key: str, seed: int) -> str:
    return hashlib.sha1(f"{seed}|{key}".encode("utf-8")).hexdigest()

def _split_assign_source_day_event(
    df: pd.DataFrame,
    *,
    seed: int,
    train_ratio: float,
    test_ratio: float,
    val_ratio: float,
) -> pd.DataFrame:
    if df.empty:
        out = df.copy()
        out["split"] = pd.Series([], dtype="string")
        return out

    out = df.copy()
    # Split by event periods (event_window_id), intentionally ignoring source.
    out["split_group_id"] = out["event_window_id"].astype(str)

    grp = (
        out.groupby(["split_group_id"], as_index=False)
        .agg(
            n_rows=("split_group_id", "size"),
            primary_class=("primary_class", "first"),
        )
    )

    # Greedy by large groups first, deterministic tie-break by hash
    grp["_hash"] = grp["split_group_id"].map(lambda s: _stable_group_sort_key(str(s), seed))
    grp = grp.sort_values(["n_rows", "_hash"], ascending=[False, True]).reset_index(drop=True)

    total = int(grp["n_rows"].sum())
    target = {
        "train": max(0, int(round(train_ratio * total))),
        "test": max(0, int(round(test_ratio * total))),
        "val": max(0, int(round(val_ratio * total))),
    }

    current = {"train": 0, "test": 0, "val": 0}
    group_to_split: Dict[str, str] = {}
    class_levels = sorted(grp["primary_class"].astype(str).unique().tolist())
    class_current_rows: Dict[str, Dict[str, int]] = {k: {"train": 0, "test": 0, "val": 0} for k in class_levels}
    class_current_windows: Dict[str, Dict[str, int]] = {k: {"train": 0, "test": 0, "val": 0} for k in class_levels}
    class_target_rows: Dict[str, Dict[str, int]] = {}
    class_target_windows: Dict[str, Dict[str, int]] = {}
    for klass in class_levels:
        c_rows_total = int(grp.loc[grp["primary_class"].astype(str) == klass, "n_rows"].sum())
        c_win_total = int((grp["primary_class"].astype(str) == klass).sum())
        class_target_rows[klass] = {
            "train": max(0, int(round(train_ratio * c_rows_total))),
            "test": max(0, int(round(test_ratio * c_rows_total))),
            "val": max(0, int(round(val_ratio * c_rows_total))),
        }
        class_target_windows[klass] = {
            "train": max(0, int(round(train_ratio * c_win_total))),
            "test": max(0, int(round(test_ratio * c_win_total))),
            "val": max(0, int(round(val_ratio * c_win_total))),
        }

    def _cost_for(
        *,
        klass: str,
        n: int,
        split: str,
        class_window_weight: float = 14.0,
        class_row_weight: float = 2.0,
        global_weight: float = 1.0,
    ) -> float:
        def _delta_error(cur_v: int, proj_v: int, target_v: int) -> float:
            cur_over = max(0, cur_v - target_v)
            proj_over = max(0, proj_v - target_v)
            cur_err = abs(cur_v - target_v) + (cur_over * 2)
            proj_err = abs(proj_v - target_v) + (proj_over * 2)
            return float(proj_err - cur_err)

        cw_cur = class_current_windows[klass][split]
        cw_proj = class_current_windows[klass][split] + 1
        cw_target = class_target_windows[klass][split]
        cw_cost = _delta_error(cw_cur, cw_proj, cw_target)

        cr_cur = class_current_rows[klass][split]
        cr_proj = class_current_rows[klass][split] + int(n)
        cr_target = class_target_rows[klass][split]
        cr_cost = _delta_error(cr_cur, cr_proj, cr_target)

        g_cur = current[split]
        g_proj = current[split] + int(n)
        g_target = target[split]
        g_cost = _delta_error(g_cur, g_proj, g_target)
        return (class_window_weight * cw_cost) + (class_row_weight * cr_cost) + (global_weight * g_cost)

    def _assign_group(gid: str, klass: str, n: int, allowed: Optional[Sequence[str]] = None) -> None:
        if gid in group_to_split:
            return
        choices = list(allowed) if allowed else ["train", "test", "val"]
        best_split = min(choices, key=lambda sp: _cost_for(klass=klass, n=n, split=sp))
        group_to_split[gid] = best_split
        current[best_split] += int(n)
        class_current_rows[klass][best_split] += int(n)
        class_current_windows[klass][best_split] += 1

    # Per-class assignment for stratified class balance across splits.
    for klass in class_levels:
        class_rows = grp[grp["primary_class"].astype(str) == klass].copy()
        if class_rows.empty:
            continue
        # Window-count balancing should not always prioritize largest windows first.
        class_rows = class_rows.sort_values(["_hash"], ascending=[True]).reset_index(drop=True)

        # Coverage seed pass.
        n_groups = int(len(class_rows))
        if n_groups >= 3:
            seed_splits: List[str] = ["train", "test", "val"]
        elif n_groups == 2:
            seed_splits = ["train", "test"]
        else:
            seed_splits = ["train"]
        for i in range(min(len(seed_splits), len(class_rows))):
            row = class_rows.iloc[i]
            _assign_group(
                gid=str(row["split_group_id"]),
                klass=klass,
                n=int(row["n_rows"]),
                allowed=[seed_splits[i]],
            )

        # Balance remaining rows within class.
        for i in range(len(seed_splits), len(class_rows)):
            row = class_rows.iloc[i]
            _assign_group(
                gid=str(row["split_group_id"]),
                klass=klass,
                n=int(row["n_rows"]),
                allowed=None,
            )

    # Safety pass: assign any leftover groups.
    for row in grp.itertuples(index=False):
        gid = str(row.split_group_id)
        if gid in group_to_split:
            continue
        _assign_group(gid=gid, klass=str(row.primary_class), n=int(row.n_rows), allowed=None)

    out["split"] = out["split_group_id"].map(group_to_split).astype("string")
    out["split_seed"] = int(seed)
    out["split_target_train"] = float(train_ratio)
    out["split_target_test"] = float(test_ratio)
    out["split_target_val"] = float(val_ratio)
    return out
