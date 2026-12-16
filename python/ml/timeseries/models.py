"""Torch bootstrap, window datasets, and transformer architectures."""
from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd


def _require_torch():
    try:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
        from torch.utils.data import DataLoader, Dataset  # type: ignore
    except Exception as e:
        raise RuntimeError(f"Torch import failed: {e}. Install with `pip install torch`.") from e
    return torch, nn, DataLoader, Dataset

class _WindowDataset:
    def __init__(
        self,
        features: np.ndarray,
        end_idx: np.ndarray,
        lookback: int,
        horizon_steps: int,
        target_mode: str,
    ) -> None:
        self.features = np.asarray(features, dtype=np.float32)
        self.end_idx = np.asarray(end_idx, dtype=np.int64)
        self.lookback = int(lookback)
        self.horizon_steps = int(horizon_steps)
        self.target_mode = str(target_mode)

    def __len__(self) -> int:
        return int(self.end_idx.shape[0])

    def __getitem__(self, i: int) -> Tuple[np.ndarray, np.ndarray]:
        end = int(self.end_idx[i])
        x = self.features[end - self.lookback + 1 : end + 1]
        if self.target_mode == "last":
            y = self.features[end + self.horizon_steps]
        else:
            y = self.features[end + 1 : end + self.horizon_steps + 1].mean(axis=0)
        return x.astype(np.float32, copy=False), y.astype(np.float32, copy=False)

class _TransformerRegressor:
    def __init__(
        self,
        nn,
        *,
        input_dim: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dropout: float,
        ff_dim: int,
        max_lookback: int,
    ):
        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.in_proj = nn.Linear(input_dim, d_model)
                self.pos_emb = nn.Embedding(max_lookback, d_model)
                enc_layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=ff_dim,
                    dropout=dropout,
                    batch_first=True,
                    activation="gelu",
                )
                self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
                self.head = nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Linear(d_model, d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model, input_dim),
                )

            def forward(self, x):
                import torch  # type: ignore

                b, t, _ = x.shape
                pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, t)
                h = self.in_proj(x) + self.pos_emb(pos)
                h = self.encoder(h)
                out = self.head(h[:, -1, :])
                return out

        self.model = _Model()

class _MultiHorizonWindowDataset:
    def __init__(
        self,
        features: np.ndarray,
        end_idx: np.ndarray,
        lookback: int,
        horizon_steps: Sequence[int],
        target_mode: str,
    ) -> None:
        self.features = np.asarray(features, dtype=np.float32)
        self.end_idx = np.asarray(end_idx, dtype=np.int64)
        self.lookback = int(lookback)
        self.horizon_steps = [int(x) for x in horizon_steps]
        self.target_mode = str(target_mode)

    def __len__(self) -> int:
        return int(self.end_idx.shape[0])

    def __getitem__(self, i: int) -> Tuple[np.ndarray, np.ndarray]:
        end = int(self.end_idx[i])
        x = self.features[end - self.lookback + 1 : end + 1]
        ys = []
        for hs in self.horizon_steps:
            if self.target_mode == "last":
                y = self.features[end + hs]
            else:
                y = self.features[end + 1 : end + hs + 1].mean(axis=0)
            ys.append(y.astype(np.float32, copy=False))
        y_stack = np.stack(ys, axis=0)
        return x.astype(np.float32, copy=False), y_stack

class _MultiTaskWindowDataset:
    def __init__(
        self,
        x_input: np.ndarray,
        y_reg: np.ndarray,
        y_bin: np.ndarray,
        y_state: np.ndarray,
        end_idx: np.ndarray,
        lookback: int,
        horizon_steps: Sequence[int],
        target_mode: str,
    ) -> None:
        self.x_input = np.asarray(x_input, dtype=np.float32)
        self.y_reg = np.asarray(y_reg, dtype=np.float32)
        self.y_bin = np.asarray(y_bin, dtype=np.float32)
        self.y_state = np.asarray(y_state, dtype=np.int64)
        self.end_idx = np.asarray(end_idx, dtype=np.int64)
        self.lookback = int(lookback)
        self.horizon_steps = [int(x) for x in horizon_steps]
        self.target_mode = str(target_mode)

    def __len__(self) -> int:
        return int(self.end_idx.shape[0])

    def __getitem__(self, i: int):
        end = int(self.end_idx[i])
        x = self.x_input[end - self.lookback + 1 : end + 1]

        reg_list: List[np.ndarray] = []
        if self.y_reg.shape[1] > 0:
            for hs in self.horizon_steps:
                if self.target_mode == "last":
                    yr = self.y_reg[end + hs]
                else:
                    yr = self.y_reg[end + 1 : end + hs + 1].mean(axis=0)
                reg_list.append(np.asarray(yr, dtype=np.float32))
            y_reg = np.stack(reg_list, axis=0)
        else:
            y_reg = np.zeros((len(self.horizon_steps), 0), dtype=np.float32)

        if self.y_bin.shape[1] > 0:
            y_bin = np.stack([self.y_bin[end + hs] for hs in self.horizon_steps], axis=0).astype(np.float32)
        else:
            y_bin = np.zeros((len(self.horizon_steps), 0), dtype=np.float32)

        if self.y_state.size > 0:
            y_state = np.asarray([self.y_state[end + hs] for hs in self.horizon_steps], dtype=np.int64)
        else:
            y_state = np.zeros((len(self.horizon_steps),), dtype=np.int64)
        return x.astype(np.float32, copy=False), y_reg, y_bin, y_state

class _MultiHorizonTransformerRegressor:
    def __init__(
        self,
        nn,
        *,
        input_dim: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dropout: float,
        ff_dim: int,
        max_lookback: int,
        num_horizons: int,
    ):
        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.input_dim = int(input_dim)
                self.num_horizons = int(num_horizons)
                self.in_proj = nn.Linear(input_dim, d_model)
                self.pos_emb = nn.Embedding(max_lookback, d_model)
                enc_layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=ff_dim,
                    dropout=dropout,
                    batch_first=True,
                    activation="gelu",
                )
                self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
                self.head = nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Linear(d_model, d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model, input_dim * num_horizons),
                )

            def encode(self, x):
                import torch  # type: ignore

                b, t, _ = x.shape
                pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, t)
                h = self.in_proj(x) + self.pos_emb(pos)
                h = self.encoder(h)
                return h[:, -1, :]

            def forward(self, x):
                z = self.encode(x)
                out = self.head(z)
                return out.view(x.shape[0], self.num_horizons, self.input_dim)

        self.model = _Model()

class _MultiTaskTransformer:
    def __init__(
        self,
        nn,
        *,
        input_dim: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dropout: float,
        ff_dim: int,
        max_lookback: int,
        num_horizons: int,
        reg_dim: int,
        bin_dim: int,
        state_classes: int,
    ):
        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.reg_dim = int(reg_dim)
                self.bin_dim = int(bin_dim)
                self.state_classes = int(state_classes)
                self.num_horizons = int(num_horizons)
                self.in_proj = nn.Linear(input_dim, d_model)
                self.pos_emb = nn.Embedding(max_lookback, d_model)
                enc_layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=ff_dim,
                    dropout=dropout,
                    batch_first=True,
                    activation="gelu",
                )
                self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
                self.trunk = nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Linear(d_model, d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                self.reg_head = nn.Linear(d_model, reg_dim * num_horizons) if reg_dim > 0 else None
                self.bin_head = nn.Linear(d_model, bin_dim * num_horizons) if bin_dim > 0 else None
                self.state_head = nn.Linear(d_model, state_classes * num_horizons) if state_classes > 0 else None

            def encode(self, x):
                import torch  # type: ignore

                b, t, _ = x.shape
                pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, t)
                h = self.in_proj(x) + self.pos_emb(pos)
                h = self.encoder(h)
                return self.trunk(h[:, -1, :])

            def forward(self, x):
                z = self.encode(x)
                b = x.shape[0]
                reg_out = None
                if self.reg_head is not None:
                    reg_out = self.reg_head(z).view(b, self.num_horizons, self.reg_dim)
                bin_out = None
                if self.bin_head is not None:
                    bin_out = self.bin_head(z).view(b, self.num_horizons, self.bin_dim)
                state_out = None
                if self.state_head is not None:
                    state_out = self.state_head(z).view(b, self.num_horizons, self.state_classes)
                return reg_out, bin_out, state_out

        self.model = _Model()
