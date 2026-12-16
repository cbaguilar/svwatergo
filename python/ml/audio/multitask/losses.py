"""Multitask contrastive loss helpers."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def _paired_contrastive_loss(
    audio_plc: "torch.Tensor",
    target_plc: "torch.Tensor",
    *,
    temperature: float,
) -> "torch.Tensor":
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    if audio_plc.ndim != 2 or target_plc.ndim != 2:
        raise ValueError("contrastive inputs must be 2D tensors")
    if audio_plc.shape != target_plc.shape:
        raise ValueError("contrastive inputs must have same shape")
    n = int(audio_plc.shape[0])
    if n <= 1:
        return torch.tensor(0.0, device=audio_plc.device, dtype=audio_plc.dtype)

    a = F.normalize(audio_plc, p=2, dim=1)
    b = F.normalize(target_plc, p=2, dim=1)
    logits = torch.matmul(a, b.T) / float(max(1e-6, temperature))
    labels = torch.arange(n, device=audio_plc.device, dtype=torch.long)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
