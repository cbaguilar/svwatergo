"""Tiny-CNN/ResNet bundle loading and prediction."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..preprocessing import cmvn_per_clip_per_freq, global_mel_norm, load_mel_input
from .models import build_model, require_torch, select_device


def load_audio_tiny_cnn_bundle(model_path: Path) -> Dict[str, Any]:
    torch, nn, _, _ = require_torch()
    obj = torch.load(model_path, map_location="cpu")
    if not isinstance(obj, dict):
        raise ValueError("Tiny CNN bundle must be a dict")
    if str(obj.get("bundle_type", "")) != "audio_tiny_cnn":
        raise ValueError("Not an audio_tiny_cnn bundle")
    for key in ("state_dict", "mel_shape", "n_classes"):
        if key not in obj:
            raise ValueError(f"Tiny CNN bundle missing key: {key}")
    n_classes = int(obj["n_classes"])
    out_dim = int(obj.get("output_dim", 1 if str(obj.get("task", "binary")) == "binary" else n_classes))
    state_dict = obj["state_dict"]
    arch_kind = str(((obj.get("arch") or {}).get("kind")) or "").strip()

    # Backward/robust compatibility: infer architecture from key patterns when metadata is missing.
    sd_keys = [str(k) for k in getattr(state_dict, "keys", lambda: [])()]
    looks_resnet = any(k.startswith("stem.") or k.startswith("b1.") or k.startswith("head.") for k in sd_keys)
    looks_tiny = any(k.startswith("0.") or k.startswith("3.") or k.startswith("7.") for k in sd_keys)

    candidates: List[str] = []
    if arch_kind:
        candidates.append(arch_kind)
    if looks_resnet:
        candidates.append("resnet_small_v1")
    if looks_tiny:
        candidates.append("tiny_cnn_v1")
    if not candidates:
        candidates = ["tiny_cnn_v1", "resnet_small_v1"]
    ordered = list(dict.fromkeys(candidates))

    last_err: Optional[Exception] = None
    model = None
    for cand in ordered:
        try:
            m, _ = build_model(nn, out_dim=out_dim, model_arch=cand)
            m.load_state_dict(state_dict)
            model = m
            arch_kind = cand
            break
        except Exception as exc:  # pragma: no cover - fallback path
            last_err = exc
            continue
    if model is None:
        raise ValueError(
            f"Failed to load tiny_cnn bundle architecture. "
            f"candidates={ordered}, first_state_keys={sd_keys[:8]}, error={last_err}"
        ) from last_err

    model.eval()
    obj["_model"] = model
    obj.setdefault("arch", {})
    if isinstance(obj["arch"], dict):
        obj["arch"]["kind"] = str(arch_kind)
    return obj


def predict_audio_tiny_cnn(
    model_path: Path,
    *,
    wav_path: Optional[Path] = None,
    mel_npy_path: Optional[Path] = None,
    mel_npz_path: Optional[Path] = None,
    mel_npz_key: str = "mel",
    mel_npz_index: int = 0,
    device_hint: str = "auto",
) -> Dict[str, Any]:
    bundle = load_audio_tiny_cnn_bundle(model_path)
    return predict_audio_tiny_cnn_from_bundle(
        bundle=bundle,
        wav_path=wav_path,
        mel_npy_path=mel_npy_path,
        mel_npz_path=mel_npz_path,
        mel_npz_key=mel_npz_key,
        mel_npz_index=mel_npz_index,
        device_hint=device_hint,
    )


def predict_audio_tiny_cnn_from_bundle(
    *,
    bundle: Dict[str, Any],
    wav_path: Optional[Path] = None,
    mel_npy_path: Optional[Path] = None,
    mel_npz_path: Optional[Path] = None,
    mel_npz_key: str = "mel",
    mel_npz_index: int = 0,
    device_hint: str = "auto",
) -> Dict[str, Any]:
    torch, _, _, _ = require_torch()
    device = select_device(torch, device_hint)
    expected_shape = (int(bundle["mel_shape"]["n_mels"]), int(bundle["mel_shape"]["n_frames"]))
    mel = load_mel_input(
        expected_shape=expected_shape,
        mel_config=dict(bundle.get("mel_config") or {}),
        wav_path=wav_path,
        mel_npy_path=mel_npy_path,
        mel_npz_path=mel_npz_path,
        mel_npz_key=mel_npz_key,
        mel_npz_index=int(mel_npz_index),
    )
    if bool((bundle.get("mel_config") or {}).get("cmvn", False)):
        mel = cmvn_per_clip_per_freq(mel[None, :, :])[0]
    gnorm = bundle.get("mel_global_norm") or {}
    if bool(gnorm.get("enabled", False)):
        mel = global_mel_norm(
            mel,
            mean=float(gnorm.get("mean", 0.0)),
            std=float(gnorm.get("std", 1.0)),
            eps=float(gnorm.get("eps", 1e-6)),
        )
    x = torch.from_numpy(np.asarray(mel[None, None, :, :], dtype=np.float32)).to(device, non_blocking=True)
    model = bundle["_model"].to(device)
    model.eval()
    with torch.no_grad():
        logits = model(x)
        task = str(bundle.get("task", "binary"))
        default_thr = float(bundle.get("inference_threshold_default", 0.5))
        bundle_thresholds = bundle.get("inference_thresholds")
        thr_list: List[float] = []
        if isinstance(bundle_thresholds, (list, tuple)):
            thr_list = [float(v) for v in bundle_thresholds]
        if task == "binary":
            prob = torch.sigmoid(logits.view(-1))[0].item()
            thr = float(thr_list[0]) if thr_list else float(default_thr)
            pred = 1 if prob >= thr else 0
            out = {
                "bundle_type": "audio_tiny_cnn",
                "task": "binary",
                "predicted_index": int(pred),
                "predicted_label": "positive" if pred == 1 else "negative",
                "score_positive": float(prob),
                "probabilities": [float(1.0 - prob), float(prob)],
                "threshold_used": float(thr),
                "mel_shape_used": [int(mel.shape[0]), int(mel.shape[1])],
            }
        elif task == "multilabel":
            prob = torch.sigmoid(logits)[0].cpu().numpy()
            classes = list((bundle.get("y_meta") or {}).get("classes") or [])
            if not classes:
                classes = [f"class_{i}" for i in range(int(prob.shape[0]))]
            if len(thr_list) != len(classes):
                thr_list = [float(default_thr)] * len(classes)
            pred = (prob >= np.asarray(thr_list, dtype=np.float64)).astype("int64")
            out = {
                "bundle_type": "audio_tiny_cnn",
                "task": "multilabel",
                "predicted_multi_hot": [int(v) for v in pred.tolist()],
                "probabilities": [float(v) for v in prob.tolist()],
                "classes": [str(c) for c in classes],
                "scores_by_class": {str(classes[i]): float(prob[i]) for i in range(len(classes))},
                "thresholds_by_class": {str(classes[i]): float(thr_list[i]) for i in range(len(classes))},
                "predicted_labels": [str(classes[i]) for i in range(len(classes)) if int(pred[i]) == 1],
                "mel_shape_used": [int(mel.shape[0]), int(mel.shape[1])],
            }
        elif task == "multiregression":
            duty = torch.sigmoid(logits)[0].cpu().numpy()
            classes = list((bundle.get("y_meta") or {}).get("classes") or [])
            if not classes:
                classes = [f"class_{i}" for i in range(int(duty.shape[0]))]
            if len(thr_list) != len(classes):
                thr_list = [float(default_thr)] * len(classes)
            pred = (duty >= np.asarray(thr_list, dtype=np.float64)).astype("int64")
            out = {
                "bundle_type": "audio_tiny_cnn",
                "task": "multiregression",
                "classes": [str(c) for c in classes],
                "duties": [float(v) for v in duty.tolist()],
                "duties_by_class": {str(classes[i]): float(duty[i]) for i in range(len(classes))},
                "thresholds_by_class": {str(classes[i]): float(thr_list[i]) for i in range(len(classes))},
                "predicted_multi_hot": [int(v) for v in pred.tolist()],
                "predicted_labels": [str(classes[i]) for i in range(len(classes)) if int(pred[i]) == 1],
                "mel_shape_used": [int(mel.shape[0]), int(mel.shape[1])],
            }
        else:
            prob = torch.softmax(logits, dim=1)[0].cpu().numpy()
            pred = int(np.argmax(prob))
            out = {
                "bundle_type": "audio_tiny_cnn",
                "task": "multiclass",
                "predicted_index": pred,
                "probabilities": [float(v) for v in prob.tolist()],
                "mel_shape_used": [int(mel.shape[0]), int(mel.shape[1])],
            }
            y_meta = bundle.get("y_meta") or {}
            classes = y_meta.get("classes")
            if isinstance(classes, list) and 0 <= pred < len(classes):
                out["predicted_label"] = str(classes[pred])
    return out
