"""Media decode, plotting, and upload helpers for the event inspector."""
from __future__ import annotations

import io
import subprocess
import wave
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    import soundfile as sf  # type: ignore
except Exception:
    sf = None

try:
    from scipy.io import wavfile  # type: ignore
except Exception:
    wavfile = None


def _plot_matrix_png(m: np.ndarray, *, title: str) -> bytes:
    fig = plt.figure(figsize=(8, 3))
    ax = fig.add_subplot(1, 1, 1)
    ax.imshow(m, aspect="auto", origin="lower", interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("frame")
    ax.set_ylabel("mel bin")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    return buf.getvalue()

def _plot_wav_spec_png(y: np.ndarray, *, sample_rate: int, title: str) -> bytes:
    fig = plt.figure(figsize=(8, 3))
    ax = fig.add_subplot(1, 1, 1)
    ax.specgram(y, NFFT=512, Fs=float(sample_rate), noverlap=256)
    ax.set_title(f"Spectrogram: {title}")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("freq (Hz)")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    return buf.getvalue()

def _plot_waveform_and_spectrogram_png(y: np.ndarray, *, sample_rate: int, title: str) -> bytes:
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = np.asarray(y, dtype=np.float32)
    t = np.arange(y.shape[0], dtype=np.float64) / max(float(sample_rate), 1.0)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
    axes[0].plot(t, y, linewidth=0.8, color="#005f73")
    axes[0].set_title(f"Waveform: {title}")
    axes[0].set_xlabel("time (s)")
    axes[0].set_ylabel("amplitude")
    axes[0].grid(alpha=0.2)
    axes[1].specgram(y, NFFT=1024, Fs=float(sample_rate), noverlap=512, cmap="magma")
    axes[1].set_title("Spectrogram")
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("freq (Hz)")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    return buf.getvalue()

def _load_wav_for_spec(path: Path) -> tuple[np.ndarray, int]:
    if sf is not None:
        data, sr = sf.read(str(path), always_2d=False)
        y = np.asarray(data, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)
        return y, int(sr)
    if wavfile is not None:
        sr, data = wavfile.read(str(path))
        y = np.asarray(data, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)
        return y, int(sr)
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sampwidth != 2:
        raise ValueError(f"unsupported wav sample width without soundfile/scipy: {sampwidth} bytes")
    y = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if n_channels > 1:
        y = y.reshape(-1, n_channels).mean(axis=1)
    return y, int(rate)

def _sanitize_upload_name(name: str) -> str:
    base = Path(str(name or "upload.bin")).name
    safe = "".join(ch if (ch.isalnum() or ch in {".", "_", "-"}) else "_" for ch in base)
    safe = safe.strip("._") or "upload.bin"
    return safe[:128]

def _convert_to_wav_ffmpeg(
    *,
    src: Path,
    dst: Path,
    sample_rate: int,
    channels: int,
    pcm_codec: str,
) -> None:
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

def _write_wav_pcm16(path: Path, y: np.ndarray, *, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(y, dtype=np.float32)
    arr = np.clip(arr, -1.0, 1.0)
    pcm = np.asarray(np.round(arr * 32767.0), dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())

def _summarize_classic_prediction(pred: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(pred)
    if "prediction_label" in out and "pred_label" not in out:
        out["pred_label"] = out.get("prediction_label")
    if "predicted_label" in out and "pred_label" not in out:
        out["pred_label"] = out.get("predicted_label")
    if "predicted_class" in out and "pred_label" not in out:
        out["pred_label"] = out.get("predicted_class")
    if "predicted_index" in out and "pred_index" not in out:
        out["pred_index"] = out.get("predicted_index")
    probs = out.get("probabilities")
    if isinstance(probs, dict) and probs:
        out["pred_confidence"] = float(max(float(v) for v in probs.values()))
    elif "pred_confidence" not in out:
        for key in ("confidence", "probability", "score"):
            if key in out:
                out["pred_confidence"] = out[key]
                break
    return out
