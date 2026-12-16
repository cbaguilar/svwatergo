"""Core IO, projection, histogram, and loadings helpers for scalable window PCA."""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from python.analytics.site_alias import alias_site_names
from ..model import apply_controls_weight, apply_derivatives_weight, extract_matrix, fit_pca
from ..selection import select_pca_columns

from python.analytics.shared.dates import _daterange, _parse_date


def _discover_sources(
    *,
    local_root: str,
    site: str,
    date_from: str,
    date_to: str,
    window_s: Optional[int],
    stride_s: Optional[int],
    input_list: Optional[str],
) -> List[str]:
    out: List[str] = []
    root = Path(local_root)
    days = [d.isoformat() for d in _daterange(_parse_date(date_from), _parse_date(date_to))]

    for d in days:
        found_for_day = False
        if window_s is not None:
            ws = int(window_s)
            candidates: List[Path] = []
            if stride_s is not None and int(stride_s) != ws:
                candidates.append(
                    root
                    / f"window_s={ws}"
                    / f"stride_s={int(stride_s)}"
                    / f"site={site}"
                    / f"date={d}"
                    / "window_features.parquet"
                )
            candidates.append(
                root
                / f"window_s={ws}"
                / f"site={site}"
                / f"date={d}"
                / "window_features.parquet"
            )
            for c in candidates:
                if c.exists():
                    out.append(str(c))
                    found_for_day = True
                    break
        else:
            c = root / f"site={site}" / f"date={d}" / "window_features.parquet"
            if c.exists():
                out.append(str(c))
                found_for_day = True

        if not found_for_day:
            patterns: List[str] = []
            if window_s is not None:
                ws = int(window_s)
                if stride_s is not None and int(stride_s) != ws:
                    patterns.append(
                        f"**/window_s={ws}/stride_s={int(stride_s)}/site={site}/date={d}/window_features.parquet"
                    )
                patterns.append(f"**/window_s={ws}/site={site}/date={d}/window_features.parquet")
            else:
                patterns.append(f"**/site={site}/date={d}/window_features.parquet")
            for pat in patterns:
                for p in sorted(root.glob(pat)):
                    out.append(str(p))

    if input_list:
        for ln in Path(input_list).read_text(encoding="utf-8").splitlines():
            x = ln.strip()
            if x and not x.startswith("#"):
                out.append(x)

    seen = set()
    uniq = []
    for s in out:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq

def _source_date(src: str) -> str:
    m = re.search(r"/date=(\d{4}-\d{2}-\d{2})/", src)
    if m:
        return m.group(1)
    return "unknown"

def _sample_df(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if n <= 0 or len(df) <= n:
        return df
    idx = rng.choice(len(df), size=int(n), replace=False)
    return df.iloc[np.asarray(idx, dtype=np.int64)].copy()

def _resolve_backend(name: str) -> Tuple[str, object]:
    b = str(name).strip().lower()
    if b == "cpu":
        return "cpu", None
    try:
        import cupy as cp  # type: ignore

        return "gpu", cp
    except Exception as e:
        if b == "gpu":
            raise SystemExit(f"Requested --backend=gpu but cupy is unavailable: {e}") from e
    return "cpu", None

def _project_scores(Xw: np.ndarray, components: np.ndarray, backend: str, cp_mod: object) -> np.ndarray:
    if backend == "gpu":
        cp = cp_mod
        Xg = cp.asarray(Xw, dtype=cp.float32)
        Cg = cp.asarray(components.T, dtype=cp.float32)
        Zg = Xg @ Cg
        return cp.asnumpy(Zg).astype("float64", copy=False)
    return (Xw @ components.T).astype("float64", copy=False)

def _ensure_axis_range(lo: float, hi: float) -> Tuple[float, float]:
    if not np.isfinite(lo) or not np.isfinite(hi):
        return -1.0, 1.0
    if hi <= lo:
        mid = float(lo)
        return mid - 1.0, mid + 1.0
    return float(lo), float(hi)

def _subsample_points(
    sample_points: np.ndarray,
    *,
    max_points: int,
    rng: np.random.Generator,
) -> np.ndarray:
    X = np.asarray(sample_points, dtype=np.float64)
    if max_points <= 0 or len(X) <= int(max_points):
        return X
    idx = rng.choice(len(X), size=int(max_points), replace=False)
    return X[np.asarray(idx, dtype=np.int64)]

def _is_discrete_col(name: str, s: pd.Series) -> bool:
    n = str(name).lower()
    if "sec_since_transition" in n:
        return False
    if ("state" in n) or ("mode" in n):
        return True
    if pd.api.types.is_bool_dtype(s):
        return True
    if pd.api.types.is_integer_dtype(s):
        return s.nunique(dropna=True) <= 24
    return False

def _state_label_for_value(col: str, value: object) -> str:
    col_l = str(col).lower()
    if not (col_l.startswith("state__") or col_l == "state"):
        return alias_site_names(str(value))
    try:
        iv = int(float(value))
    except Exception:
        return alias_site_names(str(value))
    labels = {
        0: "0 RO Off",
        1: "1 EStop Pressed",
        2: "2 RO Running",
        3: "3 Standby",
        4: "4 Feed Flush",
        5: "5 Permeate Flush",
        8: "8 MMF Flush",
    }
    return labels.get(iv, alias_site_names(str(iv)))

def _fit_core_subset(
    df: pd.DataFrame,
    *,
    quantile: float,
    method: str,
) -> pd.DataFrame:
    q = float(quantile)
    if not (0.0 < q < 1.0):
        return df
    if len(df) == 0:
        return df

    work = df.copy()
    for c in ("pca1", "pca2", "pca3"):
        work[c] = pd.to_numeric(work[c], errors="coerce")
    work = work[np.isfinite(work["pca1"]) & np.isfinite(work["pca2"]) & np.isfinite(work["pca3"])].copy()
    if len(work) == 0:
        return work

    if str(method) == "axis":
        lo = (1.0 - q) / 2.0
        hi = 1.0 - lo
        xlo, xhi = work["pca1"].quantile([lo, hi]).to_numpy(dtype=np.float64)
        ylo, yhi = work["pca2"].quantile([lo, hi]).to_numpy(dtype=np.float64)
        zlo, zhi = work["pca3"].quantile([lo, hi]).to_numpy(dtype=np.float64)
        core = work[
            (work["pca1"] >= xlo) & (work["pca1"] <= xhi) &
            (work["pca2"] >= ylo) & (work["pca2"] <= yhi) &
            (work["pca3"] >= zlo) & (work["pca3"] <= zhi)
        ].copy()
        return core if len(core) else work

    X = work[["pca1", "pca2", "pca3"]].to_numpy(dtype=np.float64)
    mu = np.median(X, axis=0)
    C = np.cov((X - mu).T)
    Ci = np.linalg.pinv(C)
    d2 = np.einsum("ij,jk,ik->i", X - mu, Ci, X - mu)
    thr = float(np.quantile(d2, q))
    core = work.loc[d2 <= thr].copy()
    return core if len(core) else work

def _hist3d_sparse_df(hist3d: np.ndarray, ranges: Dict[str, Tuple[float, float]]) -> pd.DataFrame:
    nz = np.nonzero(hist3d)
    if len(nz[0]) == 0:
        return pd.DataFrame(columns=["bin_x", "bin_y", "bin_z", "pc1", "pc2", "pc3", "count"])
    ix = nz[0].astype("int32")
    iy = nz[1].astype("int32")
    iz = nz[2].astype("int32")
    ct = hist3d[nz].astype("int64")
    b = hist3d.shape[0]

    x0, x1 = ranges["pc1"]
    y0, y1 = ranges["pc2"]
    z0, z1 = ranges["pc3"]
    sx = (x1 - x0) / b
    sy = (y1 - y0) / b
    sz = (z1 - z0) / b

    return pd.DataFrame(
        {
            "bin_x": ix,
            "bin_y": iy,
            "bin_z": iz,
            "pc1": x0 + (ix.astype("float64") + 0.5) * sx,
            "pc2": y0 + (iy.astype("float64") + 0.5) * sy,
            "pc3": z0 + (iz.astype("float64") + 0.5) * sz,
            "count": ct,
        }
    )

def _update_reservoir(
    current: np.ndarray,
    incoming: np.ndarray,
    max_points: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if max_points <= 0 or incoming.size == 0:
        return current
    if current.size == 0:
        if len(incoming) <= max_points:
            return incoming.copy()
        idx = rng.choice(len(incoming), size=max_points, replace=False)
        return incoming[idx].copy()

    merged = np.vstack([current, incoming])
    if len(merged) <= max_points:
        return merged
    idx = rng.choice(len(merged), size=max_points, replace=False)
    return merged[idx].copy()

def _update_reservoir_df(
    current: pd.DataFrame,
    incoming: pd.DataFrame,
    max_points: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    if max_points <= 0 or len(incoming) == 0:
        return current
    if len(current) == 0:
        if len(incoming) <= max_points:
            return incoming.copy()
        idx = rng.choice(len(incoming), size=max_points, replace=False)
        return incoming.iloc[np.asarray(idx, dtype=np.int64)].copy()

    merged = pd.concat([current, incoming], ignore_index=True, sort=False)
    if len(merged) <= max_points:
        return merged
    idx = rng.choice(len(merged), size=max_points, replace=False)
    return merged.iloc[np.asarray(idx, dtype=np.int64)].copy()

def _filter_rows(df: pd.DataFrame, drop_unknown: bool) -> pd.DataFrame:
    out = df
    if "n_rows" in out.columns:
        out = out[pd.to_numeric(out["n_rows"], errors="coerce").fillna(0).astype(int) > 0]
    if drop_unknown and "state_unknown" in out.columns:
        out = out[pd.to_numeric(out["state_unknown"], errors="coerce").fillna(0).astype(int) == 0]
    return out

def _parse_csv_cols(s: Optional[str]) -> List[str]:
    if not s:
        return []
    return [x.strip() for x in str(s).split(",") if x.strip()]

def _hist2d_add(
    hist: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    x_rng: Tuple[float, float],
    y_rng: Tuple[float, float],
) -> None:
    h, _, _ = np.histogram2d(x, y, bins=hist.shape[0], range=[list(x_rng), list(y_rng)])
    hist += h.astype(np.uint64)

def _hist3d_add(
    hist: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    x_rng: Tuple[float, float],
    y_rng: Tuple[float, float],
    z_rng: Tuple[float, float],
) -> None:
    b = int(hist.shape[0])
    x0, x1 = x_rng
    y0, y1 = y_rng
    z0, z1 = z_rng
    sx = (x1 - x0) / b
    sy = (y1 - y0) / b
    sz = (z1 - z0) / b
    if sx <= 0 or sy <= 0 or sz <= 0:
        return

    ix = np.floor((x - x0) / sx).astype(np.int64)
    iy = np.floor((y - y0) / sy).astype(np.int64)
    iz = np.floor((z - z0) / sz).astype(np.int64)
    good = (ix >= 0) & (ix < b) & (iy >= 0) & (iy < b) & (iz >= 0) & (iz < b)
    if not np.any(good):
        return
    lin = ix[good] + b * (iy[good] + b * iz[good])
    cnt = np.bincount(lin, minlength=b * b * b)
    hist += cnt.reshape((b, b, b)).astype(np.uint64)

def _save_json(obj: Dict[str, object], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

def _source_schema_cols(path: str) -> List[str]:
    try:
        import pyarrow.parquet as pq  # type: ignore
    except Exception:
        df = pd.read_parquet(path, engine="pyarrow")
        return list(df.columns)
    sch = pq.read_schema(path)
    return list(sch.names)

def _ensure_cols(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    missing = [c for c in cols if c not in df.columns]
    if not missing:
        return df
    out = df.copy()
    for c in missing:
        out[c] = np.nan
    return out

def _projection_out_path(out_dir: Path, site: str, src: str) -> Path:
    d = _source_date(src)
    return out_dir / "projections" / f"site={site}" / f"date={d}" / "pca_projection.parquet"

def _default_color_include_regex() -> List[str]:
    return [
        r"^alarm(__|$)",
        r"^state(__|$)",
        r"pump.*__duty$",
        r"__duty$",
        r"^flushrun__duty$",
        r"^runflush__duty$",
        r"^ropumprun__duty$",
        r"^wellpumprun__duty$",
        r"^feedpumprun__duty$",
        r"sec_since_transition",
        r"flow",
        r"press|pressure",
        r"tank.*level|level.*tank",
        r"daily.*flow",
        r"dailyperm",
        r"dailyfeed",
    ]

def _pick_color_cols(
    schema_cols: Sequence[str],
    *,
    explicit_cols: List[str],
    include_regex: List[str],
    exclude_regex: List[str],
    max_cols: int,
) -> List[str]:
    if explicit_cols:
        return [c for c in explicit_cols if c in schema_cols]
    inc = include_regex[:] if include_regex else _default_color_include_regex()
    inc_regs = [re.compile(p, re.IGNORECASE) for p in inc]
    exc_regs = [re.compile(p, re.IGNORECASE) for p in (exclude_regex or [])]
    picked: List[str] = []
    for c in schema_cols:
        if any(r.search(c) for r in inc_regs) and not any(r.search(c) for r in exc_regs):
            picked.append(c)
    seen = set()
    out: List[str] = []
    for c in picked:
        if c in seen:
            continue
        seen.add(c)
        out.append(c)

    # Guarantee a true state panel appears early when available.
    state_pref = [
        c
        for c in schema_cols
        if c in {"state__mode_tw", "state__mode", "state__last"}
    ]
    if state_pref:
        s = state_pref[0]
        out = [x for x in out if x != s]
        out = [s] + out

    actuator_pref: List[str] = []
    actuator_exact = [
        "ropumprun__duty",
        "feedpumprun__duty",
        "wellpumprun__duty",
        "chlorinepumprun__duty",
        "flushrun__duty",
        "runflush__duty",
    ]
    for c in actuator_exact:
        if c in schema_cols and c not in actuator_pref:
            actuator_pref.append(c)
    for c in schema_cols:
        cl = str(c).lower()
        if c in actuator_pref:
            continue
        if cl.endswith("__duty") and ("pump" in cl or "flush" in cl):
            actuator_pref.append(c)
    if actuator_pref:
        kept = [x for x in out if x not in actuator_pref]
        out = actuator_pref + kept

    # Force an alarm-state panel to appear first when available.
    alarm_pref = [c for c in schema_cols if c in {"alarm__last", "alarm__mode_tw", "alarm__duty"}]
    if alarm_pref:
        a = alarm_pref[0]
        out = [x for x in out if x != a]
        out = [a] + out
    return out[: max(0, int(max_cols))]

def _build_loadings_tables(bundle) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    cols = list(bundle.cols)
    comps = np.asarray(bundle.pca.components_, dtype=np.float64)  # [n_pc, n_feat]
    evr = np.asarray(bundle.pca.explained_variance_ratio_, dtype=np.float64)
    n_pc, n_feat = comps.shape

    wide = pd.DataFrame({"feature": cols, "is_control": bundle.control_mask.astype(bool)})
    for i in range(n_pc):
        w = comps[i, :]
        wide[f"pc{i+1}_loading"] = w
        wide[f"pc{i+1}_abs_loading"] = np.abs(w)
        wide[f"pc{i+1}_contrib_ratio"] = np.square(w)
    wide["abs_loading_sum"] = np.sum(np.abs(comps), axis=0)

    long_rows: List[Dict[str, object]] = []
    top_summary: Dict[str, object] = {}
    for i in range(n_pc):
        pc = i + 1
        w = comps[i, :]
        absw = np.abs(w)
        contrib = np.square(w)
        idx = np.argsort(absw)[::-1]
        topk = idx[: min(30, len(idx))]
        top_summary[f"pc{pc}"] = {
            "explained_variance_ratio": float(evr[i]) if i < len(evr) else None,
            "top_features_by_abs_loading": [
                {
                    "feature": cols[j],
                    "loading": float(w[j]),
                    "abs_loading": float(absw[j]),
                    "contrib_ratio": float(contrib[j]),
                    "is_control": bool(bundle.control_mask[j]),
                }
                for j in topk
            ],
        }
        for j in range(n_feat):
            long_rows.append(
                {
                    "feature": cols[j],
                    "pc": int(pc),
                    "explained_variance_ratio": float(evr[i]) if i < len(evr) else np.nan,
                    "loading": float(w[j]),
                    "abs_loading": float(absw[j]),
                    "contrib_ratio": float(contrib[j]),
                    "is_control": bool(bundle.control_mask[j]),
                }
            )

    long = pd.DataFrame(long_rows)
    return wide, long, top_summary
