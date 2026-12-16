"""Compatibility shim for legacy `audio_pretrained_embeddings` imports.

Implementation lives in `python.ml.audio.embeddings` and `python.ml.audio.pann`.
"""
from __future__ import annotations

from python.ml.audio.dataset import (
    attach_split_labels,
    coerce_audio_path_column,
    normalize_split_value,
    resolve_state_unknown_col,
)
from python.ml.audio.embeddings import fit_audio_pretrained_embedding_experiment
from python.ml.audio.metrics import simple_classification_metrics, source_metrics
from python.ml.audio.pann import (
    _PannsBackend,
    _WaveDataset,
    _load_waveform,
    _unfreeze_last_n_modules,
    extract_embeddings,
    load_frozen_pretrained_embedding_head,
    predict_audio_pretrained_frozen_head,
)
from python.ml.audio.results import AudioPretrainedEmbeddingResult
from python.ml.audio.targets import coerce_target

_extract_embeddings = extract_embeddings
_attach_split_labels = attach_split_labels
_coerce_audio_path_column = coerce_audio_path_column
_coerce_target = coerce_target
_metrics_dict = simple_classification_metrics
_metrics_by_source = source_metrics
_normalize_split_value = normalize_split_value
_resolve_state_unknown_col = resolve_state_unknown_col
