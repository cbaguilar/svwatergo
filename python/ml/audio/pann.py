"""PANNs embedding backend, waveform decoding, and frozen-head inference."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def _load_waveform(path: Path, *, target_sr: int, target_seconds: float) -> np.ndarray:
    from ..storage.audio import read_audio_path_ffmpeg

    try:
        from scipy import signal  # type: ignore
        from scipy.io import wavfile  # type: ignore
    except Exception as e:
        raise RuntimeError("Missing scipy for audio loading. Install: pip install scipy") from e

    y: np.ndarray
    sr: int
    try:
        y_ff, sr_ff, _ = read_audio_path_ffmpeg(path, sample_rate=int(target_sr), mono=True)
        y = np.asarray(y_ff, dtype=np.float32)
        sr = int(sr_ff)
    except Exception:
        sr_raw, y_raw = wavfile.read(str(path))
        sr = int(sr_raw)
        y = np.asarray(y_raw)

    if y.ndim == 2:
        y = y.mean(axis=1)

    if np.issubdtype(y.dtype, np.integer):
        max_val = float(np.iinfo(y.dtype).max)
        if max_val <= 0:
            max_val = 1.0
        y = y.astype(np.float32) / max_val
    else:
        y = y.astype(np.float32)

    if int(sr) != int(target_sr):
        y = signal.resample_poly(y, int(target_sr), int(sr)).astype(np.float32, copy=False)

    n_target = int(round(float(target_seconds) * int(target_sr)))
    if n_target <= 0:
        return y
    if len(y) < n_target:
        out = np.zeros((n_target,), dtype=np.float32)
        out[: len(y)] = y
        y = out
    elif len(y) > n_target:
        y = y[:n_target]
    return y.astype(np.float32, copy=False)


class _PannsBackend:
    """PANNs backend via `panns_inference`."""

    def __init__(self, *, device: str = "cuda") -> None:
        try:
            from panns_inference import AudioTagging  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "PANNs backend requires panns_inference. Install: pip install panns-inference"
            ) from e

        self.sample_rate = 32000
        self._tagger = AudioTagging(checkpoint_path=None, device=device)
        self._model = getattr(self._tagger, "model", None)

    def extract_embedding_np(self, waveform_batch: np.ndarray) -> np.ndarray:
        clipwise, embedding = self._tagger.inference(waveform_batch)
        _ = clipwise
        emb = np.asarray(embedding, dtype=np.float32)
        if emb.ndim > 2:
            emb = emb.reshape(emb.shape[0], -1)
        return emb

    def supports_finetune(self) -> bool:
        return self._model is not None

    def model_for_finetune(self):
        if self._model is None:
            raise RuntimeError("PANNs fine-tune unavailable: missing AudioTagging.model")
        return self._model


class _WaveDataset:
    def __init__(
        self,
        paths: Sequence[str],
        labels: np.ndarray,
        *,
        target_sr: int,
        target_seconds: float,
    ) -> None:
        self.paths = [str(p) for p in paths]
        self.labels = np.asarray(labels)
        self.target_sr = int(target_sr)
        self.target_seconds = float(target_seconds)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        path = Path(self.paths[idx])
        try:
            w = _load_waveform(
                path,
                target_sr=int(self.target_sr),
                target_seconds=float(self.target_seconds),
            )
        except Exception as e:
            n_target = int(round(float(self.target_seconds) * int(self.target_sr)))
            w = np.zeros((max(1, n_target),), dtype=np.float32)
            print(f"[warn] audio decode failed path={path} err={e}", flush=True)
        y = self.labels[idx]
        return w.astype(np.float32, copy=False), np.asarray(y)


def extract_embeddings(
    *,
    backend: _PannsBackend,
    paths: Sequence[str],
    batch_size: int,
    target_seconds: float,
    num_workers: int = 0,
    log_every: int = 0,
) -> np.ndarray:
    out_chunks: List[np.ndarray] = []
    n_total = int(len(paths))
    if n_total <= 0:
        raise ValueError("No paths provided for embedding extraction")
    bsz = max(1, int(batch_size))
    n_batches = int(math.ceil(n_total / float(bsz)))
    nw = max(0, int(num_workers))
    log_n = max(0, int(log_every))

    def _load_one(p: str) -> np.ndarray:
        return _load_waveform(Path(p), target_sr=backend.sample_rate, target_seconds=float(target_seconds))

    if nw <= 1:
        for bi in range(n_batches):
            i0 = bi * bsz
            i1 = min(n_total, i0 + bsz)
            batch_paths = paths[i0:i1]
            waves = [_load_one(p) for p in batch_paths]
            wb = np.stack(waves, axis=0).astype(np.float32, copy=False)
            out_chunks.append(backend.extract_embedding_np(wb))
            done = int(i1)
            if log_n > 0 and (done % log_n == 0 or done == n_total):
                print(f"[embed] extracted {done}/{n_total} clips", flush=True)
    else:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=nw) as ex:
            for bi in range(n_batches):
                i0 = bi * bsz
                i1 = min(n_total, i0 + bsz)
                batch_paths = paths[i0:i1]
                waves = list(ex.map(_load_one, batch_paths))
                wb = np.stack(waves, axis=0).astype(np.float32, copy=False)
                out_chunks.append(backend.extract_embedding_np(wb))
                done = int(i1)
                if log_n > 0 and (done % log_n == 0 or done == n_total):
                    print(f"[embed] extracted {done}/{n_total} clips workers={nw}", flush=True)

    if not out_chunks:
        raise ValueError("No embeddings extracted. Verify audio paths.")
    emb = np.concatenate(out_chunks, axis=0)
    if emb.ndim != 2:
        emb = emb.reshape(emb.shape[0], -1)
    return emb.astype(np.float32, copy=False)


def unfreeze_last_n_modules(model, n_modules: int) -> List[str]:
    names: List[str] = []
    for _, p in model.named_parameters():
        p.requires_grad = False

    children = list(model.named_children())
    if children:
        use = children[-max(1, int(n_modules)) :]
        for name, mod in use:
            names.append(str(name))
            for p in mod.parameters():
                p.requires_grad = True
        return names

    params = list(model.named_parameters())
    use = params[-max(1, int(n_modules)) :]
    for name, p in use:
        names.append(str(name))
        p.requires_grad = True
    return names


def load_frozen_pretrained_embedding_head(model_path: Path) -> Dict[str, Any]:
    try:
        import joblib  # type: ignore
    except Exception as e:
        raise RuntimeError("Missing joblib. Install: pip install joblib") from e
    obj = joblib.load(str(model_path))
    if not isinstance(obj, dict):
        raise ValueError("Invalid frozen embedding bundle format")
    if str(obj.get("backend", "")).strip().lower() != "panns":
        raise ValueError(f"Unsupported frozen embedding backend: {obj.get('backend')!r}")
    if "scaler" not in obj or "classifier" not in obj:
        raise ValueError("Invalid frozen embedding bundle: missing scaler/classifier")
    return obj


def predict_frozen_from_bundle(
    *,
    bundle: Dict[str, Any],
    backend: Any,
    wav_path: Path,
) -> Dict[str, Any]:
    """Predict with an already-loaded frozen PANNs head bundle + backend."""
    sr = int(bundle.get("sample_rate", 32000))
    target_seconds = float(bundle.get("target_seconds", 10.0))
    scaler = bundle["scaler"]
    clf = bundle["classifier"]

    y = _load_waveform(Path(wav_path), target_sr=sr, target_seconds=target_seconds)
    emb = backend.extract_embedding_np(np.expand_dims(y, axis=0))
    x = scaler.transform(np.asarray(emb, dtype=np.float32))
    pred_idx = int(clf.predict(x)[0])

    y_meta = bundle.get("y_meta", {}) or {}
    classes = [str(c) for c in (y_meta.get("classes") or [])]
    if hasattr(clf, "predict_proba"):
        probs = np.asarray(clf.predict_proba(x)[0], dtype=np.float64)
    else:
        n = int(max(len(classes), pred_idx + 1, 1))
        probs = np.zeros((n,), dtype=np.float64)
        probs[pred_idx] = 1.0
    if not classes:
        classes = [str(i) for i in range(int(len(probs)))]

    prob_dict = {classes[i] if i < len(classes) else str(i): float(probs[i]) for i in range(len(probs))}
    pred_label = classes[pred_idx] if pred_idx < len(classes) else str(pred_idx)
    return {
        "bundle_type": "audio_pretrained_frozen_head",
        "backend": "panns",
        "task": bundle.get("task", "multiclass"),
        "target_col": bundle.get("target_col", "primary_class"),
        "sample_rate": int(sr),
        "target_seconds": float(target_seconds),
        "prediction_index": int(pred_idx),
        "prediction_label": str(pred_label),
        "probabilities": prob_dict,
    }


def build_frozen_head_predictor(
    *,
    model_path: Path,
    device: str = "cpu",
):
    """Load a frozen PANNs head + backend once and return a wav-path callable."""
    bundle = load_frozen_pretrained_embedding_head(model_path)
    backend = _PannsBackend(device=str(device))

    def _predict(wav_path: Path) -> Dict[str, Any]:
        return predict_frozen_from_bundle(bundle=bundle, backend=backend, wav_path=wav_path)

    return _predict


def predict_audio_pretrained_frozen_head(
    model_path: Path,
    *,
    wav_path: Path,
    device: str = "cuda",
) -> Dict[str, Any]:
    bundle = load_frozen_pretrained_embedding_head(model_path)
    backend = _PannsBackend(device=str(device))
    return predict_frozen_from_bundle(bundle=bundle, backend=backend, wav_path=wav_path)


# Legacy private aliases preserved for compatibility shims.
_extract_embeddings = extract_embeddings
_unfreeze_last_n_modules = unfreeze_last_n_modules
