"""Result dataclasses for audio model training runs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class AudioPCASVMResult:
    model_path: Path
    metrics_path: Path
    projection_path: Path


@dataclass(frozen=True)
class AudioTinyCNNResult:
    model_path: Path
    metrics_path: Path
    projection_path: Optional[Path]


@dataclass(frozen=True)
class AudioPretrainedEmbeddingResult:
    out_dir: Path
    metrics_path: Path
    frozen_head_path: Path
    finetuned_head_path: Optional[Path]


@dataclass(frozen=True)
class AudioPretrainedEmbeddingMultitaskResult:
    out_dir: Path
    metrics_path: Path
    model_path: Path
