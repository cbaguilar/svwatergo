"""Rendering, clustering, and LaTeX helpers for scalable window PCA."""
from __future__ import annotations

import datetime as dt
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from python.units import label_with_unit
from python.analytics.site_alias import alias_site_names

from .core import (
    _is_discrete_col,
    _state_label_for_value,
)

def _render_heatmaps(
    h12: np.ndarray,
    h13: np.ndarray,
    h23: np.ndarray,
    *,
    out_png: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(20, 6), constrained_layout=True)
    mats = [(h12, "PC1 vs PC2"), (h13, "PC1 vs PC3"), (h23, "PC2 vs PC3")]
    for ax, (h, ttl) in zip(axes, mats):
        img = ax.imshow(np.log1p(h.T), origin="lower", aspect="auto", cmap="inferno")
        ax.set_title(alias_site_names(ttl))
        ax.set_xlabel("bin-x")
        ax.set_ylabel("bin-y")
        fig.colorbar(img, ax=ax, fraction=0.046, pad=0.04, label="log(1 + count)")
    fig.suptitle(alias_site_names(title))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=170)
    plt.close(fig)

def _render_points(sample_points: np.ndarray, *, out_png: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if sample_points.size == 0:
        return
    x = sample_points[:, 0]
    y = sample_points[:, 1]
    z = sample_points[:, 2]

    fig = plt.figure(figsize=(10, 9), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(x, y, z, s=1, alpha=0.15, c="black", linewidths=0)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title(alias_site_names(title))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

def _run_hdbscan_labels(
    sample_points: np.ndarray,
    *,
    min_cluster_size: int,
    min_samples: Optional[int],
) -> np.ndarray:
    from sklearn.cluster import HDBSCAN

    X = np.asarray(sample_points, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 3 or len(X) == 0:
        return np.empty((0,), dtype=np.int64)
    clusterer = HDBSCAN(
        min_cluster_size=max(2, int(min_cluster_size)),
        min_samples=None if min_samples is None else max(1, int(min_samples)),
        allow_single_cluster=True,
    )
    return np.asarray(clusterer.fit_predict(X), dtype=np.int64)

def _render_hdbscan_clusters(
    sample_points: np.ndarray,
    labels: np.ndarray,
    *,
    out_png: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if sample_points.size == 0 or labels.size == 0:
        return
    x = sample_points[:, 0]
    y = sample_points[:, 1]
    z = sample_points[:, 2]
    uniq = sorted(np.unique(labels).tolist())

    fig = plt.figure(figsize=(10, 9), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    cmap = plt.get_cmap("tab20", max(len([u for u in uniq if u >= 0]), 1))

    handles = []
    color_i = 0
    for lab in uniq:
        mask = labels == lab
        if not np.any(mask):
            continue
        if int(lab) < 0:
            color = "#9aa0a6"
            label = "noise"
            alpha = 0.07
            size = 0.8
        else:
            color = cmap(color_i)
            label = f"cluster {int(lab)}"
            alpha = 0.22
            size = 1.2
            color_i += 1
        ax.scatter(x[mask], y[mask], z[mask], c=[color], s=size, alpha=alpha, linewidths=0)
        handles.append(
            plt.Line2D([0], [0], marker="o", linestyle="", markersize=6, color=color, label=label)
        )

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title(alias_site_names(title))
    if handles:
        ax.legend(handles=handles, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)

def _run_kmeans_labels(
    sample_points: np.ndarray,
    *,
    n_clusters: int,
    seed: int,
) -> np.ndarray:
    from sklearn.cluster import KMeans

    X = np.asarray(sample_points, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 3 or len(X) == 0:
        return np.empty((0,), dtype=np.int64)
    k = max(2, min(int(n_clusters), len(X)))
    km = KMeans(n_clusters=k, random_state=int(seed), n_init="auto")
    return np.asarray(km.fit_predict(X), dtype=np.int64)

def _render_kmeans_clusters(
    sample_points: np.ndarray,
    labels: np.ndarray,
    *,
    out_png: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if sample_points.size == 0 or labels.size == 0:
        return
    x = sample_points[:, 0]
    y = sample_points[:, 1]
    z = sample_points[:, 2]
    uniq = sorted(np.unique(labels).tolist())

    fig = plt.figure(figsize=(10, 9), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    cmap = plt.get_cmap("tab20", max(len(uniq), 1))
    handles = []
    for i, lab in enumerate(uniq):
        mask = labels == lab
        if not np.any(mask):
            continue
        color = cmap(i)
        ax.scatter(x[mask], y[mask], z[mask], c=[color], s=1.2, alpha=0.22, linewidths=0)
        handles.append(
            plt.Line2D([0], [0], marker="o", linestyle="", markersize=6, color=color, label=f"cluster {int(lab)}")
        )

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title(alias_site_names(title))
    if handles:
        ax.legend(handles=handles, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)

def _render_color_grid_pages(
    df: pd.DataFrame,
    df_core: pd.DataFrame,
    *,
    color_cols: List[str],
    cols_per_page: int,
    out_dir: Path,
    out_prefix: str,
    title_prefix: str,
) -> List[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    if len(df) == 0 or len(color_cols) == 0:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    emitted: List[str] = []
    per_page = max(1, int(cols_per_page))
    n_pages = (len(color_cols) + per_page - 1) // per_page

    for p in range(n_pages):
        sub = color_cols[p * per_page : (p + 1) * per_page]
        n = len(sub)
        ncol = min(3, n)
        nrow = (n + ncol - 1) // ncol
        fig = plt.figure(figsize=(6.0 * ncol, 5.2 * nrow), constrained_layout=True)

        for i, c in enumerate(sub, start=1):
            ax = fig.add_subplot(nrow, ncol, i, projection="3d")
            c_lower = str(c).lower()
            use_df = df if (c_lower.startswith("alarm__") or "sec_since_transition" in c_lower) else df_core
            d_cols = ["pca1", "pca2", "pca3", c]
            if "alarm__duty" in use_df.columns and "alarm__duty" not in d_cols:
                d_cols.append("alarm__duty")
            d = use_df[d_cols].copy()
            for x in ("pca1", "pca2", "pca3"):
                d[x] = pd.to_numeric(d[x], errors="coerce")
            if "sec_since_transition" in c_lower and "alarm__duty" in d.columns:
                alarm_num = pd.to_numeric(d["alarm__duty"], errors="coerce")
                d = d.loc[(alarm_num < 0.5) | alarm_num.isna()].copy()
            good = np.isfinite(d["pca1"]) & np.isfinite(d["pca2"]) & np.isfinite(d["pca3"])
            d = d.loc[good]
            if len(d) == 0:
                ax.set_title(alias_site_names(f"{label_with_unit(c)} (no finite points)"))
                continue

            s = d[c]
            # Alarm emphasis panel: make alarm=true points larger/brighter than false.
            if c_lower.startswith("alarm__"):
                s_num = pd.to_numeric(s, errors="coerce")
                # Prefer binary alarm state; if duty is provided, threshold at 0.5.
                alarm_on = (s_num >= 0.5).fillna(False).to_numpy(dtype=bool)
                x = d["pca1"].to_numpy(dtype=np.float64)
                y = d["pca2"].to_numpy(dtype=np.float64)
                z = d["pca3"].to_numpy(dtype=np.float64)

                off = ~alarm_on
                if np.any(off):
                    ax.scatter(
                        x[off],
                        y[off],
                        z[off],
                        c="#9aa0a6",
                        s=0.8,
                        alpha=0.06,
                        linewidths=0,
                    )
                if np.any(alarm_on):
                    ax.scatter(
                        x[alarm_on],
                        y[alarm_on],
                        z[alarm_on],
                        c="#ff3b30",
                        s=7.0,
                        alpha=0.95,
                        linewidths=0,
                    )
                ax.set_title(alias_site_names(f"{label_with_unit(c)} (alarm emphasis)"))
            elif _is_discrete_col(c, s):
                labels = s.astype(str).fillna("nan")
                uniq = sorted(labels.unique().tolist())
                code_map = {lab: i for i, lab in enumerate(uniq)}
                codes = np.asarray([code_map[x] for x in labels.tolist()], dtype=np.int64)
                ax.scatter(
                    d["pca1"],
                    d["pca2"],
                    d["pca3"],
                    c=codes,
                    cmap="tab20",
                    s=1,
                    alpha=0.18,
                    linewidths=0,
                )
                if len(uniq) <= 12:
                    cmap = plt.get_cmap("tab20", max(len(uniq), 1))
                    handles = []
                    for i_u, lab in enumerate(uniq):
                        handles.append(
                            plt.Line2D(
                                [0],
                                [0],
                                marker="o",
                                linestyle="",
                                markersize=5,
                                color=cmap(i_u),
                                label=_state_label_for_value(c, lab),
                            )
                        )
                    ax.legend(
                        handles=handles,
                        title=alias_site_names(label_with_unit(c)),
                        fontsize=7,
                        loc="upper center",
                        bbox_to_anchor=(0.5, -0.14),
                        ncol=2,
                        frameon=True,
                    )
            else:
                cnum = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
                positive = cnum[np.isfinite(cnum) & (cnum > 0)]
                use_log = ("sec_since_transition" in c_lower) and (positive.size > 0)
                norm = None
                if use_log:
                    norm = LogNorm(vmin=float(np.min(positive)), vmax=float(np.max(positive)))
                sc = ax.scatter(
                    d["pca1"],
                    d["pca2"],
                    d["pca3"],
                    c=cnum,
                    cmap="viridis",
                    norm=norm,
                    s=1,
                    alpha=0.18,
                    linewidths=0,
                )
                cbar_label = label_with_unit(c)
                if use_log:
                    cbar_label = f"log {cbar_label}"
                cbar = fig.colorbar(
                    sc,
                    ax=ax,
                    orientation="horizontal",
                    fraction=0.05,
                    pad=0.08,
                )
                cbar.set_label(cbar_label)

            ax.set_title(alias_site_names(label_with_unit(c)))
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            ax.set_zlabel("PC3")
            ax.zaxis.labelpad = 8

        fig.suptitle(alias_site_names(f"{title_prefix} (page {p+1}/{n_pages})"))
        out = out_dir / f"{out_prefix}_pc123_color_grid_{p+1:02d}.png"
        fig.savefig(out, dpi=180)
        plt.close(fig)
        emitted.append(str(out))

    return emitted

def _render_top_loadings_table(
    load_top: Dict[str, object],
    *,
    out_png: Path,
    out_svg: Optional[Path] = None,
    top_k: int = 5,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pcs = sorted(
        [k for k in load_top.keys() if re.fullmatch(r"pc\d+", str(k))],
        key=lambda x: int(str(x)[2:]),
    )
    if not pcs:
        return

    nrows = len(pcs)
    fig_h = max(2.8 * nrows + 0.8, 3.5)
    fig, axes = plt.subplots(nrows, 1, figsize=(9.0, fig_h), constrained_layout=True)
    if nrows == 1:
        axes = [axes]

    for ax, pc_key in zip(axes, pcs):
        ax.axis("off")
        payload = dict(load_top.get(pc_key) or {})
        evr = payload.get("explained_variance_ratio")
        rows = list(payload.get("top_features_by_abs_loading") or [])[: max(1, int(top_k))]
        cell_text = [
            [
                str(r.get("feature", "")),
                f"{float(r.get('loading', 0.0)):.4f}",
                f"{float(r.get('abs_loading', 0.0)):.4f}",
                f"{float(r.get('contrib_ratio', 0.0)):.4f}",
            ]
            for r in rows
        ]
        table = ax.table(
            cellText=cell_text,
            colLabels=["Feature", "Loading", "|Loading|", "Contrib."],
            cellLoc="left",
            colLoc="left",
            loc="center",
            colWidths=[0.44, 0.18, 0.18, 0.14],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(0.95, 1.35)
        pc_num = int(pc_key[2:])
        evr_txt = f" ({float(evr) * 100.0:.2f}% var)" if evr is not None else ""
        ax.set_title(f"Top {min(len(rows), int(top_k))} contributors for PC{pc_num}{evr_txt}", fontsize=12, pad=10)

    fig.suptitle(alias_site_names(title), fontsize=14)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    if out_svg is not None:
        out_svg.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)

def _latex_escape(text: object) -> str:
    s = str(text)
    repl = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
        "$": r"\$",
        "{": r"\{",
        "}": r"\}",
    }
    for src, dst in repl.items():
        s = s.replace(src, dst)
    return s

def _write_top_loadings_latex(
    load_top: Dict[str, object],
    *,
    out_tex: Path,
    top_k: int = 5,
) -> None:
    pcs = sorted(
        [k for k in load_top.keys() if re.fullmatch(r"pc\d+", str(k))],
        key=lambda x: int(str(x)[2:]),
    )
    lines: List[str] = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Top PCA contributors for the first principal components. "
        r"Loadings are signed PCA coefficients; contribution ratio is the squared-loading share within each component.}"
    )
    lines.append(r"\label{tab:pca_top_contributors}")
    lines.append(r"\begin{tabular}{llrrr}")
    lines.append(r"\hline")
    lines.append(r"PC & Feature & Loading & $|\mathrm{loading}|$ & Contrib. ratio \\")
    lines.append(r"\hline")
    for pc_key in pcs:
        payload = dict(load_top.get(pc_key) or {})
        evr = payload.get("explained_variance_ratio")
        rows = list(payload.get("top_features_by_abs_loading") or [])[: max(1, int(top_k))]
        pc_num = int(str(pc_key)[2:])
        evr_txt = f"{float(evr) * 100.0:.2f}\\%" if evr is not None else "?"
        pc_label = f"PC{pc_num} (${evr_txt}$)"
        for r in rows:
            lines.append(
                f"{pc_label} & {_latex_escape(r.get('feature', ''))} & "
                f"{float(r.get('loading', 0.0)):.4f} & "
                f"{float(r.get('abs_loading', 0.0)):.4f} & "
                f"{float(r.get('contrib_ratio', 0.0)):.4f} \\\\"
            )
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")

def _render_contribution_bars(
    load_top: Dict[str, object],
    *,
    out_png: Path,
    out_svg: Optional[Path] = None,
    top_k: int = 10,
    n_features: int,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pcs = sorted(
        [k for k in load_top.keys() if re.fullmatch(r"pc\d+", str(k))],
        key=lambda x: int(str(x)[2:]),
    )
    if not pcs:
        return

    nrows = len(pcs)
    fig_h = max(3.4 * nrows + 0.8, 4.0)
    fig, axes = plt.subplots(nrows, 1, figsize=(10.0, fig_h), constrained_layout=True)
    if nrows == 1:
        axes = [axes]

    avg_contrib = 100.0 / max(int(n_features), 1)
    for ax, pc_key in zip(axes, pcs):
        payload = dict(load_top.get(pc_key) or {})
        evr = payload.get("explained_variance_ratio")
        rows = list(payload.get("top_features_by_abs_loading") or [])[: max(1, int(top_k))]
        feats = [str(r.get("feature", "")) for r in rows]
        vals = [100.0 * float(r.get("contrib_ratio", 0.0)) for r in rows]
        ax.bar(range(len(vals)), vals, color="#4c78a8", edgecolor="#ffffff", linewidth=0.6)
        ax.axhline(avg_contrib, color="red", linestyle=(0, (4, 4)), linewidth=1.2, alpha=0.85)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(feats, rotation=40, ha="right")
        ax.set_ylabel("Contribution (%)")
        pc_num = int(pc_key[2:])
        evr_txt = f" ({float(evr) * 100.0:.2f}% var)" if evr is not None else ""
        ax.set_title(f"Contribution of variables to PC{pc_num}{evr_txt}", fontsize=12)
        ax.grid(True, axis="y", alpha=0.22)

    fig.suptitle(alias_site_names(title), fontsize=14)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    if out_svg is not None:
        out_svg.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)
