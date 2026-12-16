"""Compatibility shim for the small-ResNet architecture builder."""
from __future__ import annotations

from python.ml.audio.tiny_cnn.models import _res_block, build_small_resnet_model

__all__ = ["_res_block", "build_small_resnet_model"]
