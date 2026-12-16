"""Audio inference job execution shared by the worker and HTTP service."""
from __future__ import annotations

import hashlib
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from python.ml.storage.s3 import get_s3_bytes, split_s3_uri
from python.ml.audio.pca_svm import (
    load_audio_pca_svm_bundle,
    predict_audio_pca_svm,
    predict_audio_pca_svm_from_bundle,
)
from python.ml.audio.pann import (
    build_frozen_head_predictor,
    predict_audio_pretrained_frozen_head,
)
from python.ml.audio.multitask import (
    build_multitask_predictor,
    predict_audio_pretrained_embedding_multitask,
)
from python.ml.audio.tiny_cnn import (
    load_audio_tiny_cnn_bundle,
    predict_audio_tiny_cnn,
    predict_audio_tiny_cnn_from_bundle,
)

from .job_utils import artifact_dict, read_json, write_json


_MODEL_KINDS = {
    "pca_svm",
    "tiny_cnn",
    "pretrained_embedding_frozen_head",
    "pretrained_embedding_multitask",
}
_PANN_MODEL_KINDS = {
    "pretrained_embedding_frozen_head",
    "pretrained_embedding_multitask",
}
_PREDICTOR_CACHE: Dict[str, Tuple[threading.Lock, Any]] = {}
_PREDICTOR_CACHE_GUARD = threading.Lock()


def run_audio_inference_job(req: Dict[str, Any], artifacts_dir: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    model = dict(req.get("model") or {})
    model_id = str(model.get("model_id", "")).strip()
    model_version = str(model.get("version", "")).strip()
    resolved = _resolve_audio_model(model)
    model_path = resolved["path"]
    model_kind = resolved["model_kind"]
    model_version = model_version or str(resolved.get("version") or "")
    if not model_path.exists():
        raise ValueError(f"audio_inference model not found: {model_path}")
    if model_kind == "auto":
        model_kind = _detect_model_kind(model_path)
    if model_kind not in _MODEL_KINDS:
        raise ValueError(f"unsupported model_kind: {model_kind}")
    execution = req.get("execution") or {}
    device_hint = str(execution.get("device_hint", "auto")).strip().lower() or "auto"
    predict_one = _build_audio_predictor(
        model_path=model_path,
        model_kind=model_kind,
        device_hint=device_hint,
    )
    normalize_sr = 32000 if model_kind in _PANN_MODEL_KINDS else 16000

    outputs = req.get("outputs") or {}
    want_predictions = bool(outputs.get("predictions", True))
    want_embeddings = bool(outputs.get("embeddings", False))
    want_metadata = bool(outputs.get("metadata", True))

    inputs = list(req.get("inputs") or [])
    if not inputs:
        raise ValueError("audio_inference.inputs is required")

    rows: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    input_cache_dir = artifacts_dir / "input_cache"
    input_cache_dir.mkdir(parents=True, exist_ok=True)
    normalized_audio_dir = artifacts_dir / "normalized_audio"
    normalized_audio_dir.mkdir(parents=True, exist_ok=True)

    for i, item in enumerate(inputs):
        input_id = str(item.get("input_id", "")).strip() or f"input_{i:04d}"
        src_type = str(item.get("type", "")).strip().lower()
        t_item0 = time.time()
        row: Dict[str, Any] = {
            "input_id": input_id,
            "type": src_type,
            "model_id": model_id,
            "model_version": model_version,
            "model_path": str(model_path),
            "model_kind": model_kind,
            "status": "ok",
            "error": "",
        }

        wav_path: Path | None = None
        if src_type == "local_path":
            p = Path(str(item.get("path", "")).strip())
            row["resolved_uri"] = str(p)
            if not str(p):
                row["status"] = "error"
                row["error"] = "missing local path"
            elif not p.exists():
                row["status"] = "error"
                row["error"] = "local path not found"
            elif not p.is_file():
                row["status"] = "error"
                row["error"] = "local path is not a file"
            else:
                wav_path = p
        elif src_type == "staged_ref":
            staged_ref = str(item.get("staged_ref", "")).strip()
            row["resolved_uri"] = staged_ref
            if not staged_ref:
                row["status"] = "error"
                row["error"] = "missing staged_ref"
            else:
                p = Path(staged_ref)
                if not p.is_absolute():
                    p = (artifacts_dir / "staged" / staged_ref).resolve()
                if not p.exists() or not p.is_file():
                    row["status"] = "error"
                    row["error"] = "staged_ref path not found"
                else:
                    wav_path = p
        elif src_type == "s3_uri":
            uri = str(item.get("uri", "")).strip()
            row["resolved_uri"] = uri
            if not uri.startswith("s3://"):
                row["status"] = "error"
                row["error"] = "bad s3 uri"
            else:
                try:
                    b, k = split_s3_uri(uri)
                    ext = Path(k).suffix or ".wav"
                    dig = hashlib.sha1(uri.encode("utf-8")).hexdigest()[:16]
                    lp = input_cache_dir / f"{input_id}_{dig}{ext}"
                    if not lp.exists():
                        lp.write_bytes(get_s3_bytes(b, k))
                    wav_path = lp
                except Exception as e:
                    row["status"] = "error"
                    row["error"] = f"s3 fetch failed: {e}"
        elif src_type == "upload":
            staged_ref = str(item.get("staged_ref", "")).strip()
            row["resolved_uri"] = staged_ref
            if not staged_ref:
                row["status"] = "error"
                row["error"] = "upload requires staged_ref"
            else:
                p = Path(staged_ref)
                if not p.is_absolute():
                    p = (artifacts_dir / "staged" / staged_ref).resolve()
                if not p.exists() or not p.is_file():
                    row["status"] = "error"
                    row["error"] = "upload staged_ref path not found"
                else:
                    wav_path = p
        else:
            row["status"] = "error"
            row["error"] = f"unsupported input type: {src_type}"

        if row["status"] == "ok" and wav_path is not None:
            try:
                wav_path = _normalize_audio_for_inference(
                    wav_path=wav_path,
                    out_dir=normalized_audio_dir,
                    sample_rate=normalize_sr,
                )
                pred = _run_audio_inference_one(
                    model_path=model_path,
                    model_kind=model_kind,
                    wav_path=wav_path,
                    predict_one=predict_one,
                    device_hint=device_hint,
                )
                if want_predictions:
                    row["predictions"] = pred
                if want_embeddings:
                    row["embedding"] = _extract_embedding(pred)
                if want_metadata:
                    st = wav_path.stat()
                    row["metadata"] = {
                        "size_bytes": int(st.st_size),
                        "path": str(wav_path),
                        "mel_shape_used": pred.get("mel_shape_used"),
                    }
            except Exception as e:
                row["status"] = "error"
                row["error"] = f"inference failed: {e}"

        row["timing_ms"] = int(round((time.time() - t_item0) * 1000.0))
        if row["status"] != "ok":
            errors.append({"input_id": input_id, "error": row["error"]})
        rows.append(row)

    out_csv = artifacts_dir / "audio_inference_results.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    out_json = artifacts_dir / "audio_inference_results.json"
    write_json(out_json, {"results": rows, "errors": errors})

    payload = {
        "summary": {
            "model_id": model_id,
            "model_version": model_version,
            "model_path": str(model_path),
            "model_kind": model_kind,
            "n_inputs": int(len(rows)),
            "n_ok": int(sum(1 for r in rows if r.get("status") == "ok")),
            "n_error": int(sum(1 for r in rows if r.get("status") != "ok")),
        },
        "results": rows,
        "errors": errors,
    }
    arts = [
        artifact_dict(out_csv, "text/csv"),
        artifact_dict(out_json, "application/json"),
    ]
    return payload, arts


def _resolve_audio_model_path(model: Dict[str, Any]) -> Path:
    return _resolve_audio_model(model)["path"]


def _resolve_audio_model(model: Dict[str, Any]) -> Dict[str, Any]:
    model = dict(model or {})
    explicit = str(model.get("model_path", "") or model.get("model_uri", "")).strip()
    kind = str(model.get("model_kind", "auto") or "auto").strip().lower()
    version = str(model.get("version", "") or "").strip()
    if explicit:
        return {"path": Path(explicit), "model_kind": kind, "version": version}
    model_id = str(model.get("model_id", "")).strip()
    if not model_id:
        raise ValueError("audio_inference.model.model_id or model_path/model_uri required")
    reg_path = str(os.environ.get("ANALYTICS_AUDIO_MODEL_REGISTRY", "")).strip()
    if not reg_path:
        raise ValueError("model_path/model_uri not provided and ANALYTICS_AUDIO_MODEL_REGISTRY not set")
    reg = read_json(Path(reg_path))
    models = reg.get("models") if isinstance(reg, dict) else None
    if not isinstance(models, dict):
        raise ValueError("invalid model registry format: missing models object")
    item = models.get(model_id)
    if isinstance(item, str):
        return {"path": Path(item), "model_kind": kind, "version": version}
    if isinstance(item, dict):
        p = str(item.get("model_path", "") or item.get("model_uri", "")).strip()
        if not p:
            raise ValueError(f"model_id registry entry has no model_path/model_uri: {model_id}")
        reg_kind = str(item.get("model_kind", "auto") or "auto").strip().lower()
        if kind == "auto" and reg_kind:
            kind = reg_kind
        if not version:
            version = str(item.get("version", "") or "").strip()
        return {"path": Path(p), "model_kind": kind, "version": version}
    raise ValueError(f"model_id not found in registry: {model_id}")


def _detect_model_kind(model_path: Path) -> str:
    suffix = model_path.suffix.lower()
    if suffix in (".joblib", ".pkl"):
        try:
            import joblib  # type: ignore

            obj = joblib.load(model_path)
            if isinstance(obj, dict):
                if "pca" in obj and "svm" in obj:
                    return "pca_svm"
                if "scaler" in obj and "classifier" in obj and str(obj.get("backend", "")).lower() == "panns":
                    return "pretrained_embedding_frozen_head"
        except Exception:
            pass
        return "pca_svm"
    if suffix in (".pt", ".pth"):
        try:
            import torch  # type: ignore

            obj = torch.load(str(model_path), map_location="cpu", weights_only=False)
            if isinstance(obj, dict):
                if str(obj.get("bundle_type", "")) == "audio_tiny_cnn":
                    return "tiny_cnn"
                if "hidden" in obj and "z_dim" in obj and "state_dict" in obj:
                    return "pretrained_embedding_multitask"
                if "state_dict" in obj and "mel_shape" in obj:
                    return "tiny_cnn"
        except Exception:
            pass
        return "tiny_cnn"
    return "pca_svm"


def _backend_device_hint(device_hint: str) -> str:
    key = str(device_hint or "auto").strip().lower()
    if key == "cuda":
        return "cuda"
    if key == "mps":
        return "mps"
    return "cpu"


def _run_audio_inference_one(
    *,
    model_path: Path,
    model_kind: str,
    wav_path: Path,
    predict_one: Any = None,
    device_hint: str = "auto",
) -> Dict[str, Any]:
    if predict_one is not None:
        return predict_one(wav_path)
    kind = str(model_kind).strip().lower()
    if kind == "tiny_cnn":
        return predict_audio_tiny_cnn(model_path=model_path, wav_path=wav_path, device_hint=device_hint)
    if kind == "pca_svm":
        return predict_audio_pca_svm(model_path=model_path, wav_path=wav_path)
    if kind == "pretrained_embedding_frozen_head":
        return predict_audio_pretrained_frozen_head(
            model_path,
            wav_path=wav_path,
            device=_backend_device_hint(device_hint),
        )
    if kind == "pretrained_embedding_multitask":
        return predict_audio_pretrained_embedding_multitask(
            model_path,
            wav_path=wav_path,
            device=_backend_device_hint(device_hint),
        )
    raise ValueError(f"unsupported model_kind: {model_kind}")


def _build_audio_predictor(*, model_path: Path, model_kind: str, device_hint: str = "auto"):
    kind = str(model_kind).strip().lower()
    key = f"{kind}|{str(model_path.resolve())}|{int(model_path.stat().st_mtime_ns)}|{device_hint}"
    with _PREDICTOR_CACHE_GUARD:
        hit = _PREDICTOR_CACHE.get(key)
        if hit is not None:
            lock, fn = hit
            return _locked_predictor(fn, lock)
        if kind == "tiny_cnn":
            bundle = load_audio_tiny_cnn_bundle(model_path)
            fn = lambda wav_path: predict_audio_tiny_cnn_from_bundle(
                bundle=bundle,
                wav_path=wav_path,
                device_hint=device_hint,
            )
        elif kind == "pca_svm":
            bundle = load_audio_pca_svm_bundle(model_path)
            fn = lambda wav_path: predict_audio_pca_svm_from_bundle(bundle=bundle, wav_path=wav_path)
        elif kind == "pretrained_embedding_frozen_head":
            fn = build_frozen_head_predictor(
                model_path=model_path,
                device=_backend_device_hint(device_hint),
            )
        elif kind == "pretrained_embedding_multitask":
            fn = build_multitask_predictor(
                model_path=model_path,
                device=_backend_device_hint(device_hint),
            )
        else:
            raise ValueError(f"unsupported model_kind: {model_kind}")
        lock = threading.Lock()
        _PREDICTOR_CACHE[key] = (lock, fn)
        return _locked_predictor(fn, lock)


def _locked_predictor(fn, lock: threading.Lock):
    def _predict(wav_path: Path) -> Dict[str, Any]:
        with lock:
            return fn(wav_path)

    return _predict


def _extract_embedding(pred: Dict[str, Any]) -> Dict[str, Any]:
    for key in ("pca_projection", "latent", "predicted_embedding"):
        if isinstance(pred.get(key), list):
            vec = [float(v) for v in (pred.get(key) or [])]
            return {"dim": int(len(vec)), "vector": vec}
    return {"dim": 0, "vector": []}


def _normalize_audio_for_inference(*, wav_path: Path, out_dir: Path, sample_rate: int = 16000) -> Path:
    # WAV inputs pass through unchanged; other containers are normalized once
    # to mono PCM WAV at the target sample rate using ffmpeg.
    sfx = wav_path.suffix.lower()
    if sfx in (".wav", ".wave"):
        return wav_path
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(
        f"{str(wav_path)}::{int(wav_path.stat().st_mtime_ns)}::{int(sample_rate)}".encode("utf-8")
    ).hexdigest()[:16]
    out_wav = out_dir / f"{wav_path.stem}_{digest}.wav"
    if out_wav.exists() and out_wav.stat().st_size > 0:
        return out_wav
    _convert_to_wav_ffmpeg(src=wav_path, dst=out_wav, sample_rate=int(sample_rate), channels=1, pcm_codec="pcm_s16le")
    return out_wav


def _convert_to_wav_ffmpeg(
    *,
    src: Path,
    dst: Path,
    sample_rate: int,
    channels: int,
    pcm_codec: str,
) -> None:
    # Mirrors existing conversion logic in analytics/wyze_webm_to_wav.py.
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        str(src),
        "-vn",
        "-ac",
        str(int(channels)),
        "-ar",
        str(int(sample_rate)),
        "-acodec",
        str(pcm_codec),
        str(dst),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        raise RuntimeError("ffmpeg not found. Install ffmpeg.")
    if res.returncode != 0:
        raise RuntimeError((res.stderr or "").strip() or f"ffmpeg exit={res.returncode}")
