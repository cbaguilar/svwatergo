"""Compatibility shim for legacy `audio_pca_svm` imports.

Implementation lives in `python.ml.audio.pca_svm`.
"""
from __future__ import annotations

from python.ml.audio.dataset import (
    attach_split_labels,
    build_stratify_labels,
    coerce_audio_path_column,
    infer_mel_shape,
    load_mels_from_audio_paths,
    load_mels_from_manifest_rows,
    load_training_mels,
    normalize_primary_class_alias,
    normalize_split_value,
    oversample_train_indices,
    resolve_expected_mel_shape,
    resolve_state_unknown_col,
    sample_rows,
)
from python.ml.audio.metrics import classification_metrics
from python.ml.audio.pca_svm import (
    _to_numpy,
    fit_audio_pca_svm,
    load_audio_pca_svm_bundle,
    predict_audio_pca_svm,
    predict_audio_pca_svm_from_bundle,
    resolve_pca_svm_backend,
)
from python.ml.audio.preprocessing import (
    load_mel_from_wav,
    load_mel_from_webp,
    load_mel_input,
    resize_mel_nearest,
)
from python.ml.audio.results import AudioPCASVMResult
from python.ml.audio.targets import coerce_target

# Legacy names used by research scripts, analytics modules, and notebooks.
_attach_split_labels = attach_split_labels
_build_stratify_labels = build_stratify_labels
_coerce_audio_path_column = coerce_audio_path_column
_coerce_target = coerce_target
_infer_mel_shape = infer_mel_shape
_load_mel_from_wav = load_mel_from_wav
_load_mel_from_webp = load_mel_from_webp
_load_mel_input = load_mel_input
_load_mels_from_audio_paths = load_mels_from_audio_paths
_load_mels_from_manifest_rows = load_mels_from_manifest_rows
_metrics_dict = classification_metrics
_normalize_primary_class_alias = normalize_primary_class_alias
_normalize_split_value = normalize_split_value
_oversample_train_indices = oversample_train_indices
_resize_2d_nearest = resize_mel_nearest
_resolve_expected_mel_shape = resolve_expected_mel_shape
_resolve_pca_svm_backend = resolve_pca_svm_backend
_resolve_state_unknown_col = resolve_state_unknown_col
_sample_rows = sample_rows
