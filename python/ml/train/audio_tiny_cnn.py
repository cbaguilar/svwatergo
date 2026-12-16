"""Compatibility shim for legacy `audio_tiny_cnn` imports.

Implementation lives in `python.ml.audio.tiny_cnn`.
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
    resolve_state_unknown_col,
    sample_rows,
)
from python.ml.audio.features import select_aux_window_feature_columns
from python.ml.audio.metrics import (
    apply_binary_threshold,
    binary_prf,
    build_confusion_by_source,
    classification_metrics,
    confusion_counts,
    exact_match_acc,
    metrics_by_source,
    metrics_multilabel,
    metrics_multiregression,
    per_class_metrics_from_confusion,
    plot_confusion_grid,
    predict_from_scores,
    tune_binary_threshold,
)
from python.ml.audio.preprocessing import (
    cmvn_per_clip_per_freq,
    global_mel_norm,
    load_mel_from_wav,
)
from python.ml.audio.results import AudioTinyCNNResult
from python.ml.audio.targets import (
    coerce_multilabel_target,
    coerce_multiregression_target,
    coerce_target,
)
from python.ml.audio.tiny_cnn import (
    fit_audio_tiny_cnn,
    load_audio_tiny_cnn_bundle,
    predict_audio_tiny_cnn,
    predict_audio_tiny_cnn_from_bundle,
)
from python.ml.audio.tiny_cnn.models import (
    balanced_loss_kwargs,
    build_model,
    forward_logits_and_embedding,
    move_loss_kwargs_to_device,
    require_torch,
    seed_torch,
    select_device,
)

_attach_split_labels = attach_split_labels
_apply_binary_threshold = apply_binary_threshold
_balanced_loss_kwargs = balanced_loss_kwargs
_binary_prf = binary_prf
_build_confusion_by_source = build_confusion_by_source
_build_model = build_model
_build_stratify_labels = build_stratify_labels
_cmvn_per_clip_per_freq = cmvn_per_clip_per_freq
_coerce_audio_path_column = coerce_audio_path_column
_coerce_multilabel_target = coerce_multilabel_target
_coerce_multiregression_target = coerce_multiregression_target
_coerce_target = coerce_target
_confusion_counts = confusion_counts
_exact_match_acc = exact_match_acc
_forward_logits_and_embedding = forward_logits_and_embedding
_global_mel_norm = global_mel_norm
_load_mel_from_wav = load_mel_from_wav
_load_mels_from_manifest_rows = load_mels_from_manifest_rows
_metrics_by_source = metrics_by_source
_metrics_dict = classification_metrics
_metrics_multilabel = metrics_multilabel
_metrics_multiregression = metrics_multiregression
_move_loss_kwargs_to_device = move_loss_kwargs_to_device
_normalize_primary_class_alias = normalize_primary_class_alias
_normalize_split_value = normalize_split_value
_oversample_train_indices = oversample_train_indices
_per_class_metrics_from_confusion = per_class_metrics_from_confusion
_plot_confusion_grid = plot_confusion_grid
_predict_from_scores = predict_from_scores
_require_torch = require_torch
_resolve_state_unknown_col = resolve_state_unknown_col
_sample_rows = sample_rows
_seed_torch = seed_torch
_select_aux_window_feature_columns = select_aux_window_feature_columns
_select_device = select_device
_tune_binary_threshold = tune_binary_threshold
