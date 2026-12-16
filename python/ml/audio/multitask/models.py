"""Multitask embedding MLP model factory."""
from __future__ import annotations

from typing import List, Sequence


class AudioPretrainedEmbeddingMultitaskModelFactory:
    @staticmethod
    def build(*, in_dim: int, hidden: Sequence[int], z_dim: int, y_dim: int, plc_dim: int, drop: float):
        import torch.nn as nn  # type: ignore

        class _Model(nn.Module):
            def __init__(self, in_dim: int, hidden: List[int], z_dim: int, y_dim: int, plc_dim: int, drop: float):
                super().__init__()
                layers: List[nn.Module] = []
                d = int(in_dim)
                for h in hidden:
                    layers.extend([nn.Linear(d, int(h)), nn.ReLU(), nn.Dropout(float(drop))])
                    d = int(h)
                self.encoder = nn.Sequential(*layers) if layers else nn.Identity()
                self.z = nn.Linear(d, int(z_dim))
                self.cls = nn.Linear(int(z_dim), int(y_dim)) if int(y_dim) > 0 else None
                self.plc = nn.Linear(int(z_dim), int(plc_dim)) if int(plc_dim) > 0 else None

            def forward(self, x):
                h = self.encoder(x)
                z = self.z(h)
                y = self.cls(z) if self.cls is not None else None
                p = self.plc(z) if self.plc is not None else None
                return y, z, p

        return _Model(int(in_dim), [int(x) for x in hidden], int(z_dim), int(y_dim), int(plc_dim), float(drop))
