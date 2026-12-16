"""Mel input preparation and normalization shared by audio inference models."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..features.audio_mel import (
    ensure_mono,
    fix_length,
    make_mel_filterbank,
    read_wav_with_meta,
    resample_if_needed,
    waveform_to_logmel,
)


def resize_mel_nearest(x: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    h, w = x.shape
    th, tw = shape
    if (h, w) == (th, tw):
        return x.astype("float32", copy=False)
    yi = np.linspace(0, h - 1, th).round().astype(int)
    xi = np.linspace(0, w - 1, tw).round().astype(int)
    return x[np.ix_(yi, xi)].astype("float32", copy=False)


def load_mel_from_webp(path: Path, *, expected_shape: Tuple[int, int]) -> np.ndarray:
    try:
        from PIL import Image  # type: ignore
    except Exception as e:
        raise RuntimeError("Pillow is required for WEBP inference input (pip install pillow)") from e
    img = Image.open(path).convert("L")
    img = img.resize((expected_shape[1], expected_shape[0]))
    return np.asarray(img, dtype="float32") / 255.0


def load_mel_from_wav(path: Path, *, mel_config: Dict[str, Any], expected_shape: Tuple[int, int]) -> np.ndarray:
    sample_rate = int(mel_config.get("sample_rate", 16000))
    mono = bool(mel_config.get("mono", True))
    target_seconds = float(mel_config.get("target_seconds", 4.0))
    n_fft = int(mel_config.get("n_fft", 1024))
    win_length = int(mel_config.get("win_length", 1024))
    hop_length = int(mel_config.get("hop_length", 256))
    n_mels = int(mel_config.get("n_mels", expected_shape[0]))
    fmin = float(mel_config.get("fmin", 20.0))
    fmax = float(mel_config.get("fmax", sample_rate / 2.0))
    power = float(mel_config.get("power", 2.0))
    log_eps = float(mel_config.get("log_eps", 1e-10))
    to_db = bool(mel_config.get("to_db", False))
    mel_normalization = str(mel_config.get("mel_normalization", "legacy"))

    y, sr_in, _ = read_wav_with_meta(path, decoder="soundfile", sample_rate=sample_rate, mono=mono)
    y = ensure_mono(y) if mono else np.asarray(y, dtype="float32")
    y = resample_if_needed(y, int(sr_in), sample_rate)
    y, _ = fix_length(y, target_n=int(round(target_seconds * sample_rate)), pad_short=True, truncate_long=True)
    if y is None:
        raise RuntimeError("Failed to pad/truncate wav to target length")
    mel_filter = make_mel_filterbank(sr=sample_rate, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
    mel = waveform_to_logmel(
        y,
        sr=sample_rate,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        mel_filter=mel_filter,
        power=power,
        log_eps=log_eps,
        to_db=to_db,
        mel_normalization=mel_normalization,
    )
    if mel.shape != expected_shape:
        mel = resize_mel_nearest(mel, expected_shape)
    return mel.astype("float32", copy=False)


def load_mel_input(
    *,
    expected_shape: Tuple[int, int],
    mel_config: Optional[Dict[str, Any]] = None,
    wav_path: Optional[Path] = None,
    webp_path: Optional[Path] = None,
    mel_npy_path: Optional[Path] = None,
    mel_npz_path: Optional[Path] = None,
    mel_npz_key: str = "mel",
    mel_npz_index: int = 0,
) -> np.ndarray:
    provided = [wav_path is not None, webp_path is not None, mel_npy_path is not None, mel_npz_path is not None]
    if sum(provided) != 1:
        raise ValueError("Provide exactly one of wav_path/webp_path/mel_npy_path/mel_npz_path")

    if wav_path is not None:
        return load_mel_from_wav(wav_path, mel_config=dict(mel_config or {}), expected_shape=expected_shape)
    if webp_path is not None:
        return load_mel_from_webp(webp_path, expected_shape=expected_shape)
    if mel_npy_path is not None:
        arr = np.load(str(mel_npy_path))
    else:
        with np.load(str(mel_npz_path)) as z:
            key = mel_npz_key if mel_npz_key in z.files else z.files[0]
            arr = z[key]
    arr = np.asarray(arr, dtype="float32")
    if arr.ndim == 3:
        arr = arr[int(mel_npz_index)]
    if arr.ndim != 2:
        raise ValueError(f"Mel input must be 2D after selection, got {arr.shape}")
    if arr.shape == (expected_shape[1], expected_shape[0]):
        arr = arr.T
    if arr.shape != expected_shape:
        arr = resize_mel_nearest(arr, expected_shape)
    return arr.astype("float32", copy=False)


def cmvn_per_clip_per_freq(mel: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """CMVN over time per clip/frequency bin for (N, M, T) input."""
    X = np.asarray(mel, dtype=np.float32)
    if X.ndim != 3:
        raise ValueError(f"CMVN expects 3D mel tensor, got {X.shape}")
    mu = X.mean(axis=2, keepdims=True)
    sigma = X.std(axis=2, keepdims=True)
    return ((X - mu) / (sigma + float(eps))).astype("float32", copy=False)


def global_mel_norm(mel: np.ndarray, *, mean: float, std: float, eps: float = 1e-6) -> np.ndarray:
    X = np.asarray(mel, dtype=np.float32)
    s = float(std)
    if not np.isfinite(s) or s <= 0.0:
        s = 1.0
    return ((X - float(mean)) / (s + float(eps))).astype("float32", copy=False)
