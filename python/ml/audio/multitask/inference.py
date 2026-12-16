"""Single-clip inference for multi-task PANNs embedding MLP checkpoints."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from ..pann import _PannsBackend, _load_waveform, extract_embeddings
from .models import AudioPretrainedEmbeddingMultitaskModelFactory


def _require_torch():
    try:
        import torch  # type: ignore
    except Exception as e:
        raise RuntimeError("Torch import failed. Install with `pip install torch`.") from e
    return torch


def _select_device(torch, hint: str = "cpu"):
    key = str(hint or "cpu").strip().lower()
    if key == "cpu":
        return torch.device("cpu")
    if key == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA device but torch.cuda.is_available() is false")
        return torch.device("cuda")
    if key == "mps":
        if not getattr(torch.backends, "mps", None) or not torch.backends.mps.is_available():
            raise RuntimeError("Requested MPS device but Apple MPS is unavailable")
        return torch.device("mps")
    if key in ("auto", ""):
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    raise ValueError(f"unsupported device: {hint}")


def load_audio_pretrained_embedding_multitask_bundle(
    model_path: Path,
    *,
    device: str = "cpu",
) -> Dict[str, Any]:
    torch = _require_torch()
    obj = torch.load(str(model_path), map_location="cpu", weights_only=False)
    if not isinstance(obj, dict) or "state_dict" not in obj:
        raise ValueError(f"Invalid multitask checkpoint bundle: {model_path}")

    hidden = [int(x) for x in (obj.get("hidden") or [])]
    z_dim = int(obj.get("z_dim", 64))
    input_dim = int(obj.get("input_dim", 0))
    n_targets = int(obj.get("n_targets", 0) or 0)
    if input_dim <= 0:
        raise ValueError("Multitask bundle missing positive input_dim")

    model = AudioPretrainedEmbeddingMultitaskModelFactory.build(
        in_dim=input_dim,
        hidden=hidden,
        z_dim=z_dim,
        y_dim=n_targets,
        plc_dim=0,
        drop=0.0,
    )
    model.load_state_dict(obj["state_dict"], strict=False)
    dev = _select_device(torch, device)
    model = model.to(dev)
    model.eval()
    obj["_model"] = model
    obj["_device"] = dev
    return obj


def _backend_device_from_hint(hint: str) -> str:
    key = str(hint or "cpu").strip().lower()
    if key == "cuda":
        return "cuda"
    if key == "mps":
        return "mps"
    if key in ("cpu", "auto", ""):
        return "cpu"
    raise ValueError(f"unsupported device: {hint}")


def predict_audio_pretrained_embedding_multitask_from_bundle(
    *,
    bundle: Dict[str, Any],
    wav_path: Path,
    backend: Any = None,
    device_hint: str = "cpu",
    target_seconds: float = 10.0,
) -> Dict[str, Any]:
    torch = _require_torch()
    model = bundle["_model"]
    device = bundle.get("_device") or torch.device("cpu")
    backend = backend or _PannsBackend(device=_backend_device_from_hint(device_hint))

    y = _load_waveform(Path(wav_path), target_sr=backend.sample_rate, target_seconds=float(target_seconds))
    emb = backend.extract_embedding_np(np.expand_dims(y, axis=0))
    x = torch.from_numpy(np.asarray(emb, dtype=np.float32)).to(device, non_blocking=True)

    mode = str(bundle.get("task_mode", "multiclass")).strip().lower()
    target_col = str(bundle.get("target_col") or "").strip() or None
    target_cols = [str(x) for x in (bundle.get("target_cols") or []) if str(x).strip()]
    class_names = [str(x) for x in (bundle.get("class_names") or []) if str(x).strip()]
    reg_mean = np.asarray(bundle.get("regression_target_mean") or [], dtype=np.float64)
    reg_std = np.asarray(bundle.get("regression_target_std") or [], dtype=np.float64)

    with torch.no_grad():
        logits, z_latent, _ = model(x)

    latent = [float(v) for v in z_latent[0].detach().cpu().numpy().tolist()]
    out: Dict[str, Any] = {
        "bundle_type": "audio_pretrained_embedding_multitask",
        "task": mode,
        "task_mode": mode,
        "target_col": target_col,
        "target_cols": target_cols,
        "latent": latent,
        "input_dim": int(emb.shape[1]),
    }

    if mode == "multiclass":
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy().astype(np.float64)
        pred_idx = int(np.argmax(probs))
        out.update(
            {
                "predicted_index": pred_idx,
                "predicted_label": (
                    class_names[pred_idx] if class_names and 0 <= pred_idx < len(class_names) else str(pred_idx)
                ),
                "probabilities": [float(v) for v in probs.tolist()],
                "classes": class_names or [f"class_{i}" for i in range(len(probs))],
                "confidence": float(probs[pred_idx]),
            }
        )
    elif mode == "multilabel":
        probs = torch.sigmoid(logits)[0].detach().cpu().numpy().astype(np.float64)
        names = target_cols or [f"target_{i}" for i in range(len(probs))]
        preds = (probs >= 0.5).astype(np.int64)
        out.update(
            {
                "predicted_multi_hot": [int(v) for v in preds.tolist()],
                "probabilities": [float(v) for v in probs.tolist()],
                "classes": names,
                "scores_by_class": {str(names[i]): float(probs[i]) for i in range(len(names))},
                "predicted_labels": [str(names[i]) for i in range(len(names)) if int(preds[i]) == 1],
            }
        )
    elif mode == "multiregression":
        pred = logits[0].detach().cpu().numpy().astype(np.float64)
        if reg_mean.size and reg_std.size and reg_mean.shape[0] == pred.shape[0] and reg_std.shape[0] == pred.shape[0]:
            pred = pred * reg_std + reg_mean
        names = target_cols or [f"target_{i}" for i in range(pred.shape[0])]
        out.update(
            {
                "predicted_values": [float(v) for v in pred.tolist()],
                "predictions_by_target": {str(names[i]): float(pred[i]) for i in range(len(names))},
                "targets": names,
            }
        )
    else:
        # Latent encoder mode (e.g. plc_pca_encoder): return latent representation.
        out["predicted_embedding"] = latent
    return out


def build_multitask_predictor(
    *,
    model_path: Path,
    device: str = "cpu",
    target_seconds: float = 10.0,
):
    """Load a multitask checkpoint + PANNs backend once and return a wav-path callable."""
    bundle = load_audio_pretrained_embedding_multitask_bundle(model_path, device=device)
    backend = _PannsBackend(device=_backend_device_from_hint(device))
    dev_hint = str(device or "cpu")

    def _predict(wav_path: Path) -> Dict[str, Any]:
        return predict_audio_pretrained_embedding_multitask_from_bundle(
            bundle=bundle,
            wav_path=wav_path,
            backend=backend,
            device_hint=dev_hint,
            target_seconds=float(target_seconds),
        )

    return _predict


def predict_audio_pretrained_embedding_multitask(
    model_path: Path,
    *,
    wav_path: Path,
    device: str = "cpu",
    target_seconds: float = 10.0,
) -> Dict[str, Any]:
    predictor = build_multitask_predictor(model_path=model_path, device=device, target_seconds=target_seconds)
    return predictor(Path(wav_path))
