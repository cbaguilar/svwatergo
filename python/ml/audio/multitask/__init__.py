"""Multi-task PANNs embedding MLP package."""
from __future__ import annotations

from .data import _coerce_binary_targets
from .inference import (
    build_multitask_predictor,
    load_audio_pretrained_embedding_multitask_bundle,
    predict_audio_pretrained_embedding_multitask,
    predict_audio_pretrained_embedding_multitask_from_bundle,
)
from .models import AudioPretrainedEmbeddingMultitaskModelFactory
from .trainer import fit_audio_pretrained_embedding_multitask
from ..results import AudioPretrainedEmbeddingMultitaskResult

__all__ = [
    "AudioPretrainedEmbeddingMultitaskModelFactory",
    "AudioPretrainedEmbeddingMultitaskResult",
    "_coerce_binary_targets",
    "build_multitask_predictor",
    "fit_audio_pretrained_embedding_multitask",
    "load_audio_pretrained_embedding_multitask_bundle",
    "predict_audio_pretrained_embedding_multitask",
    "predict_audio_pretrained_embedding_multitask_from_bundle",
]
