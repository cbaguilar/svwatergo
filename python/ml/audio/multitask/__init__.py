"""Multi-task PANNs embedding MLP package."""
from __future__ import annotations

from .data import _coerce_binary_targets
from .models import AudioPretrainedEmbeddingMultitaskModelFactory
from .trainer import fit_audio_pretrained_embedding_multitask
from ..results import AudioPretrainedEmbeddingMultitaskResult

__all__ = [
    "AudioPretrainedEmbeddingMultitaskModelFactory",
    "AudioPretrainedEmbeddingMultitaskResult",
    "_coerce_binary_targets",
    "fit_audio_pretrained_embedding_multitask",
]
