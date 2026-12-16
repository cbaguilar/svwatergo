"""Compatibility shim for legacy multitask embedding imports.

Implementation lives in `python.ml.audio.multitask`.
"""
from __future__ import annotations

from python.ml.audio.multitask.data import (
    _coerce_binary_targets,
    _coerce_multiregression_targets,
    _combo_label,
    _fit_pca_targets,
    _load_precomputed_embeddings,
    _select_plc_feature_columns,
)
from python.ml.audio.multitask.losses import _paired_contrastive_loss
from python.ml.audio.multitask.metrics import (
    _build_confusion_payload,
    _metrics_multiregression,
    _named_values,
    _plot_confusion_png,
    _r2_payload,
)
from python.ml.audio.multitask.models import AudioPretrainedEmbeddingMultitaskModelFactory
from python.ml.audio.multitask.trainer import fit_audio_pretrained_embedding_multitask
from python.ml.audio.results import AudioPretrainedEmbeddingMultitaskResult
