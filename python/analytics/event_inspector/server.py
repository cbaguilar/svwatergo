"""HTTP handler and CLI for the event window inspector server."""
from __future__ import annotations

import argparse
import cgi
import glob
import hashlib
import json
import mimetypes
import sys
import tempfile
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, quote, unquote, urlparse

from .html import PARQUET_QUERY_HTML, UI_HTML, UPLOAD_HTML
from .media import (
    _convert_to_wav_ffmpeg,
    _load_wav_for_spec,
    _plot_matrix_png,
    _plot_wav_spec_png,
    _plot_waveform_and_spectrogram_png,
    _sanitize_upload_name,
    _summarize_classic_prediction,
    _write_wav_pcm16,
)
from .state import (
    AppState,
    DEFAULT_MODELS_DIR,
    DEFAULT_SAMPLES,
    DEFAULT_SAMPLES_GLOB,
    DEFAULT_UPLOAD_MODEL_CANDIDATES,
    DEFAULT_UPLOAD_ROOT,
    _build_root_aliases,
    _dataset_super_root,
    _default_allowed_roots,
    _infer_site_from_samples_path,
    _q1,
    _render_dir_listing_html,
    _render_root_index_html,
    _safe_under_root,
)

def _arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Basic web inspector for event windows and raw dataset files.")
    p.add_argument(
        "--samples-parquet",
        action="append",
        default=[],
        help="Samples parquet path (repeatable). If omitted, defaults to bluerock sample.",
    )
    p.add_argument(
        "--samples-glob",
        default="",
        help="Optional glob for samples parquet files (e.g. dataset=audio_event_dataset/site=*/window_s=10/samples.parquet)",
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument(
        "--allow-root",
        action="append",
        default=[],
        help="Allowed root for /api/file and /api/files (repeatable). Defaults to parent of samples parquet.",
    )
    p.add_argument(
        "--models-dir",
        default=DEFAULT_MODELS_DIR,
        help="Directory to recursively scan for .pt model checkpoints.",
    )
    return p

def make_handler(state: AppState):
    class Handler(BaseHTTPRequestHandler):
        def _write_json(self, obj: Dict[str, Any], code: int = 200) -> None:
            data = json.dumps(obj, indent=2, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _write_html(self, html: str, code: int = 200) -> None:
            data = html.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _write_bytes(self, data: bytes, *, content_type: str, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            try:
                parsed = urlparse(self.path)
                path = parsed.path
                q = parse_qs(parsed.query, keep_blank_values=False)
                if path == "/":
                    self._write_html(UI_HTML)
                    return
                if path == "/parquet":
                    self._write_html(PARQUET_QUERY_HTML)
                    return
                if path == "/upload":
                    self._write_html(UPLOAD_HTML)
                    return
                if path.startswith("/raw"):
                    raw_rel = unquote(path[len("/raw") :]).lstrip("/")
                    if not raw_rel:
                        self._write_html(_render_root_index_html(root_aliases=state.allowed_root_aliases))
                        return
                    parts = Path(raw_rel).parts
                    root_alias = str(parts[0])
                    root = state.allowed_root_aliases.get(root_alias)
                    if root is None:
                        self._write_json({"error": f"unknown raw root alias: {root_alias}"}, code=404)
                        return
                    req_rel = str(Path(*parts[1:]).as_posix()) if len(parts) > 1 else ""
                    target = _safe_under_root(root, req_rel)
                    if not target.exists():
                        self._write_json({"error": f"not found: {target}"}, code=404)
                        return
                    if target.is_dir():
                        self._write_html(
                            _render_dir_listing_html(
                                root_alias=root_alias,
                                root=root,
                                req_rel=req_rel,
                                target=target,
                            )
                        )
                        return
                    mime, _enc = mimetypes.guess_type(str(target))
                    self._write_bytes(target.read_bytes(), content_type=(mime or "application/octet-stream"))
                    return
                if path == "/api/summary":
                    self._write_json(state.summary())
                    return
                if path == "/api/windows":
                    out = state.windows(
                        site=_q1(q, "site", ""),
                        split=_q1(q, "split", ""),
                        primary_class=_q1(q, "primary_class", ""),
                        audio_source=_q1(q, "audio_source", ""),
                        day_utc=_q1(q, "day_utc", ""),
                        min_segments=int(_q1(q, "min_segments", "1")),
                        limit=int(_q1(q, "limit", "200")),
                        offset=int(_q1(q, "offset", "0")),
                    )
                    self._write_json(out)
                    return
                if path == "/api/window":
                    event_window_id = _q1(q, "event_window_id", "")
                    if not event_window_id:
                        self._write_json({"error": "event_window_id is required"}, code=400)
                        return
                    self._write_json(state.one_window(event_window_id, limit=int(_q1(q, "limit", "2000"))))
                    return
                if path == "/api/models":
                    self._write_json(state.list_models(limit=int(_q1(q, "limit", "1000"))))
                    return
                if path == "/api/files":
                    p = _q1(q, "path", str(state.samples_paths[0].parent))
                    self._write_json(state.list_dir(p))
                    return
                if path == "/api/file":
                    p = _q1(q, "path", "")
                    if not p:
                        self._write_json({"error": "path is required"}, code=400)
                        return
                    self._write_json(state.preview_file(p, rows=int(_q1(q, "rows", "20"))))
                    return
                if path == "/api/parquet_query":
                    p = _q1(q, "path", "")
                    if not p:
                        self._write_json({"error": "path is required"}, code=400)
                        return
                    self._write_json(
                        state.query_parquet(
                            path=p,
                            rows=int(_q1(q, "rows", "25")),
                            filter_col=_q1(q, "filter_col", ""),
                            filter_val=_q1(q, "filter_val", ""),
                            pca1=_q1(q, "pca1", ""),
                            pca2=_q1(q, "pca2", ""),
                            pca3=_q1(q, "pca3", ""),
                            display_cols=_q1(q, "display_cols", ""),
                        )
                    )
                    return
                if path == "/audio":
                    p = _q1(q, "path", "")
                    if not p:
                        self._write_json({"error": "path is required"}, code=400)
                        return
                    self._write_bytes(state.read_audio_bytes(p), content_type="audio/wav", code=200)
                    return
                if path == "/image":
                    p = _q1(q, "path", "")
                    if not p:
                        self._write_json({"error": "path is required"}, code=400)
                        return
                    img_p = state._check_allowed(p)
                    if not img_p.exists():
                        self._write_json({"error": f"not found: {img_p}"}, code=404)
                        return
                    mime, _enc = mimetypes.guess_type(str(img_p))
                    self._write_bytes(img_p.read_bytes(), content_type=(mime or "application/octet-stream"), code=200)
                    return
                if path == "/spectrogram":
                    png = state.render_spectrogram_png(
                        path=_q1(q, "path", ""),
                        mel_shard_path=_q1(q, "mel_shard_path", ""),
                        mel_index=int(_q1(q, "mel_index", "0")),
                    )
                    self._write_bytes(png, content_type="image/png", code=200)
                    return
                if path == "/api/infer":
                    wav = _q1(q, "path", "")
                    model = _q1(q, "model", "")
                    if not wav or not model:
                        self._write_json({"error": "path and model are required"}, code=400)
                        return
                    out = state.infer_audio(
                        path=wav,
                        model=model,
                        model_kind=_q1(q, "model_kind", "auto"),
                    )
                    self._write_json(out)
                    return
                self._write_json({"error": f"not found: {path}"}, code=404)
            except FileNotFoundError as exc:
                self._write_json({"error": str(exc)}, code=404)
            except PermissionError as exc:
                self._write_json({"error": str(exc)}, code=403)
            except Exception as exc:
                self._write_json({"error": str(exc)}, code=500)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            try:
                parsed = urlparse(self.path)
                if parsed.path != "/api/upload_infer":
                    self._write_json({"error": f"not found: {parsed.path}"}, code=404)
                    return
                form = cgi.FieldStorage(
                    fp=self.rfile,
                    headers=self.headers,
                    environ={
                        "REQUEST_METHOD": "POST",
                        "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                    },
                )
                file_item = form["audio"] if "audio" in form else None
                if file_item is None or not getattr(file_item, "file", None):
                    self._write_json({"error": "audio file is required"}, code=400)
                    return
                upload_name = str(getattr(file_item, "filename", "") or "upload.bin")
                upload_bytes = file_item.file.read()
                if not upload_bytes:
                    self._write_json({"error": "uploaded file is empty"}, code=400)
                    return
                model = str(form.getfirst("model", "") or "").strip()
                if not model:
                    self._write_json({"error": "model is required"}, code=400)
                    return
                model_kind = str(form.getfirst("model_kind", "auto") or "auto")
                window_seconds = float(str(form.getfirst("window_seconds", "10") or "10"))
                out = state.infer_uploaded_audio(
                    upload_name=upload_name,
                    upload_bytes=upload_bytes,
                    model=model,
                    model_kind=model_kind,
                    window_seconds=window_seconds,
                )
                self._write_json(out)
            except FileNotFoundError as exc:
                self._write_json({"error": str(exc)}, code=404)
            except PermissionError as exc:
                self._write_json({"error": str(exc)}, code=403)
            except Exception as exc:
                self._write_json({"error": str(exc)}, code=500)

    return Handler

def main() -> int:
    args = _arg_parser().parse_args()
    sample_paths: List[Path] = []
    for p in (args.samples_parquet or []):
        if str(p).strip():
            sample_paths.append(Path(str(p)).expanduser().resolve())
    if args.samples_glob:
        for p in sorted(glob.glob(str(args.samples_glob), recursive=True)):
            sample_paths.append(Path(p).expanduser().resolve())
    if not sample_paths:
        sample_paths = [Path(DEFAULT_SAMPLES).expanduser().resolve()]
    # Deduplicate while preserving order.
    dedup: List[Path] = []
    seen = set()
    for p in sample_paths:
        rp = p.resolve()
        if str(rp) not in seen:
            seen.add(str(rp))
            dedup.append(rp)
    sample_paths = dedup
    missing = [p for p in sample_paths if not p.exists()]
    if missing:
        raise SystemExit("samples parquet not found:\n" + "\n".join(str(p) for p in missing))
    roots = [Path(p).expanduser().resolve() for p in args.allow_root]
    if not roots:
        roots = _default_allowed_roots(sample_paths)
    models_dir = Path(args.models_dir).expanduser().resolve()
    state = AppState(sample_paths, roots, models_dir=models_dir, upload_root=DEFAULT_UPLOAD_ROOT)
    handler = make_handler(state)
    server = ThreadingHTTPServer((str(args.host), int(args.port)), handler)
    print(f"[ok] serving http://{args.host}:{args.port}", flush=True)
    print(f"[ok] samples={len(sample_paths)}", flush=True)
    for sp in sample_paths:
        print(f"      - {sp}", flush=True)
    print(f"[ok] allowed_roots={[str(r) for r in roots]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
