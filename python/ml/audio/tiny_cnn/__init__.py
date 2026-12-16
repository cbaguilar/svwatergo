"""Tiny-CNN/ResNet audio model package."""
from __future__ import annotations

from .inference import (
    load_audio_tiny_cnn_bundle,
    predict_audio_tiny_cnn,
    predict_audio_tiny_cnn_from_bundle,
)
from .models import (
    build_model,
    build_small_resnet_model,
    build_tiny_cnn_model,
    require_torch,
    seed_torch,
    select_device,
)
from .trainer import fit_audio_tiny_cnn
from ..results import AudioTinyCNNResult

__all__ = [
    "AudioTinyCNNResult",
    "build_model",
    "build_small_resnet_model",
    "build_tiny_cnn_model",
    "fit_audio_tiny_cnn",
    "load_audio_tiny_cnn_bundle",
    "predict_audio_tiny_cnn",
    "predict_audio_tiny_cnn_from_bundle",
    "require_torch",
    "seed_torch",
    "select_device",
]
