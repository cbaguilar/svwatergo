"""Compatibility shim for legacy `python.ml.train.common` imports.

New code should import from `python.ml.audio.dataset` / `python.ml.audio.targets`.
"""
from __future__ import annotations

from python.ml.audio.dataset import (
    attach_split_labels,
    build_stratify_labels,
    coerce_audio_path_column,
    load_mels_from_manifest_rows,
    normalize_primary_class_alias,
    normalize_split_value,
    oversample_train_indices,
    resolve_expected_mel_shape,
    resolve_state_unknown_col,
    sample_rows,
)
from python.ml.audio.targets import (
    coerce_multilabel_target,
    coerce_multiregression_target,
    coerce_target,
)

# Legacy private aliases kept for older training/research scripts.
_attach_split_labels = attach_split_labels
_build_stratify_labels = build_stratify_labels
_coerce_audio_path_column = coerce_audio_path_column
_coerce_target = coerce_target
_load_mels_from_manifest_rows = load_mels_from_manifest_rows
_normalize_primary_class_alias = normalize_primary_class_alias
_normalize_split_value = normalize_split_value
_oversample_train_indices = oversample_train_indices
_resolve_state_unknown_col = resolve_state_unknown_col
_sample_rows = sample_rows
